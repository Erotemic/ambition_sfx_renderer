"""Offline authoring: initialize modal Foley with positive time/frequency matching.
References are analysis inputs only; no recorded samples enter any recipe.
"""
from __future__ import annotations
import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from fit_modal_foley import (SR, analyze, fit, model, pack, quadrature,
                             refine_rendered_gains, refine_rendered_envelope)

# Measured contact regions: filename prefix, start seconds, fit milliseconds.
SOURCES = {
    'neutral02': ('547037__', .035, 300),
    'neutral03': ('547041__', .027, 300),
    'neutral04': ('782966__', .155, 300),
    'neutral05': ('daviddumaisaudio-', .565, 300),
    'light01': ('215014__', .133, 300),
    'light02': ('334238__', .780, 300),
    'light03': ('873151__', .880, 260),
    'light04': ('873151__', 19.180, 260),
    'light05': ('593326__', 20.542, 270),
    'deep01': ('420674__', .066, 300),
    'deep02': ('864778__', 1.247, 300),
    'deep03': ('864778__', 4.269, 300),
    'deep04': ('864778__', 7.769, 300),
    'deep05': ('816366__', 9.169, 300),
    'armor': ('420675__', .052, 250),
    'mechanical01': ('218270__', .070, 270),
    'mechanical02': ('218270__', .330, 270),
    'mechanical03': ('218270__', .745, 270),
    'mechanical04': ('218270__', 1.270, 270),
    'mechanical05': ('218270__', 1.465, 270),
    # Additional sharp contact excerpts for the revised optional pools.
    # Append keys to preserve the seeds of all previously authored cues.
    'sharp_neutral04': ('864778__', 13.875, 300),
    'sharp_neutral05': ('816366__', .235, 300),
    'sharp_light03': ('816366__', 2.515, 250),
    'sharp_light05': ('816366__', 4.865, 240),
}


def load_crop(root, source):
    prefix, start, duration = source
    paths = [p for p in Path(root).iterdir() if p.name.startswith(prefix)
             and p.suffix.lower() in {'.wav', '.flac', '.mp3', '.m4a', '.ogg'}]
    if len(paths) != 1:
        raise ValueError(f'Expected one reference matching {prefix}, found {paths}')
    raw = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-i', str(paths[0]), '-ss', str(start),
        '-t', str(duration / 1000), '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-',
    ])
    audio = np.frombuffer(raw, dtype='<f4').astype(np.float64)
    audio = np.pad(audio, (0, max(0, round(duration * SR / 1000) - len(audio))))
    fade = min(len(audio) // 2, round(.003 * SR))
    audio[:fade] *= np.linspace(0, 1, fade)
    audio[-fade:] *= np.linspace(1, 0, fade)
    return audio, paths[0].name


def auto_prior(datasets, count=20):
    """Greedy separable positive power atoms; fit continuous trajectories later."""
    banks = []
    for ts, fs, target, sigma, df, win in datasets:
        time_params = [(on, at, de) for on in range(0, 121, 10)
                       for at in (3., 9., 22.) for de in (14., 30., 65., 135., 260.)]
        on, at, de = np.asarray(time_params).T[:, :, None]
        T = np.zeros((len(time_params), len(ts)))
        for off, weight in quadrature(win):
            u = np.maximum(ts[None, :] + off * win - on, 0)
            T += weight * (-np.expm1(-u / at)) ** 2 * np.exp(-2 * u / de)
        widths = ([5., 12., 30., 70.] if fs[-1] < 400 else
                  [25., 60., 140., 300.] if fs[-1] < 2000 else
                  [45., 100., 220., 500., 1100., 2300.])
        freq_params = [(f, w) for f in fs[::1 if len(fs) < 90 else 2] for w in widths]
        centers, bw = np.asarray(freq_params).T[:, :, None]
        s2 = bw * bw + sigma * sigma
        F = np.exp(-.5 * (fs[None, :] - centers) ** 2 / s2) / np.sqrt(2*np.pi*s2)
        tn = np.linalg.norm(T, axis=1).clip(1e-12)
        fn = np.linalg.norm(F, axis=1).clip(1e-12)
        banks.append(dict(T=T, F=F, Tn=T/tn[:,None], Fn=F/fn[:,None],
                          times=time_params, freqs=freq_params, residual=target.copy(), df=df,
                          ts=ts, fs=fs, sigma=sigma, win=win))
    rows = []
    for _ in range(count):
        candidates=[]
        for b in banks:
            res = b['residual']
            energy = np.sum(np.maximum(res,0))*b['df']
            score = b['Tn'] @ res @ b['Fn'].T
            i,j = np.unravel_index(score.argmax(), score.shape)
            candidates.append((float(score[i,j])*np.sqrt(b['df'])*max(energy,1e-8)**.30,i,j))
        k = max(range(len(banks)), key=lambda q:candidates[q][0])
        b=banks[k]; _,i,j=candidates[k]
        on,at,de=b['times'][i]; f,bw=b['freqs'][j]
        atom=b['T'][i,:,None]*b['F'][j,None,:]
        amplitude=float(np.sum(b['residual']*atom)/max(np.sum(atom*atom),1e-15))
        amplitude=float(np.clip(amplitude,.002,12.))
        row=(float(on),float(at),float(de),float(f),float(f),65.,float(bw),amplitude)
        rows.append(row)
        p=pack(row)[None,:]
        for bank in banks:
            pred=sum(w*model(p,bank['ts']+off*bank['win'],bank['fs'],bank['sigma'])
                     for off,w in quadrature(bank['win']))
            bank['residual']-=pred
    return rows


def fit_source(args):
    name, source, root, output, count, maxiter, resume = args
    path = Path(output) / (name + '.json')
    if path.exists():
        cached = json.loads(path.read_text())
        if resume and (cached['start_seconds'], cached['fit_ms'], len(cached['modes']),
                       cached.get('maxiter')) == (source[1], source[2], count, maxiter):
            return name, cached['fit']
        raise FileExistsError(f'Existing fit {path}; use a fresh output directory')
    audio, filename = load_crop(root, source)
    duration = source[2]
    render_ms = duration + 55
    seed = 821300 + list(SOURCES).index(name) * 137
    prior = auto_prior(analyze(audio, SR, duration), count)
    modes, report = fit(audio, SR, rows=prior, maxiter=maxiter, duration_ms=duration)
    modes, refinement = refine_rendered_gains(audio, SR, modes, duration, seed, render_ms, maxiter=45)
    points, envelope = refine_rendered_envelope(audio, SR, modes, duration, seed, render_ms, maxiter=45)
    result = dict(source=filename, start_seconds=source[1], fit_ms=duration,
                  render_ms=render_ms, seed=seed, maxiter=maxiter, modes=modes, amplitude_curve=points,
                  fit=report, refinement=refinement, envelope_refinement=envelope)
    path.write_text(json.dumps(result,indent=2)+'\n')
    return name, report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('references',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--maxiter',type=int,default=65)
    parser.add_argument('--modes',type=int,default=20)
    parser.add_argument('--only',nargs='+',choices=list(SOURCES))
    parser.add_argument('--resume',action='store_true',help='Reuse matching fit settings in the output directory')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    jobs=[(name,SOURCES[name],args.references,args.output,args.modes,args.maxiter,args.resume)
          for name in (args.only or SOURCES)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name,report in pool.map(fit_source,jobs):
            print('COMPLETE',name,report,flush=True)


if __name__=='__main__':
    main()
