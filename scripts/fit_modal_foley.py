"""Fit a stochastic modal bank to the leading section of a Foley recording.

Only the fitted modal parameters are used by the renderer. No PCM, Fourier
phase, sample excerpt, or dense spectrogram is written to the recipe.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal, ndimage, optimize
import soundfile as sf

SR = 48000
DURATION_MS = 300
ANALYSIS_BANDS = [(4096,8192,25,350,11), (1024,2048,350,1600,32),
                  (512,1024,1600,14500,65)]


def analyze(x, sr, duration_ms=DURATION_MS):
    """Disjoint frequency ranges with appropriate analysis resolutions."""
    divisor = np.gcd(sr, SR)
    if sr != SR:
        x = signal.resample_poly(x, SR // divisor, sr // divisor)
    x = x[:round(SR * duration_ms / 1000)]
    if not np.any(x):
        raise ValueError('Reference must be non-silent')
    x = x / np.sqrt(np.mean(x*x))
    datasets = []
    for length, fft, lo, hi, sigma in ANALYSIS_BANDS:
        f, t, z = signal.stft(x, SR, nperseg=length, noverlap=length-240,
                              nfft=fft, boundary='zeros', padded=True)
        win = signal.get_window('hann', length)
        p = 2*abs(z)**2*win.sum()**2/(SR*(win**2).sum())
        p = ndimage.gaussian_filter(p, (0.8, 0.8))
        sel = (f >= lo) & (f < hi)
        ts = t <= duration_ms/1000
        datasets.append((t[ts]*1000, f[sel], p[sel][:,ts].T,
                         sigma, SR/fft, length/SR*1000))
    return datasets


# onset ms, attack ms, decay ms, start Hz, end Hz, sweep time ms,
# bandwidth (standard deviation of power, Hz), unnormalized modal power.
# Broad initial guesses from reading the reference's spectral ridges.
SWORD_IMPACT_PRIOR = [
    (0,9,31,4980,4380,63,90,.75),
    (1,9,35,4400,3970,52,100,.43),
    (9,12,40,6100,6090,100,60,.25),
    (1,6,41,2450,2400,70,100,.10),
    (1,6,28,2870,2750,60,75,.10),
    (15,11,35,10150,10110,75,80,.04),
    (0,9,24,3750,3500,70,300,.10),
    (18,15,43,5300,4850,70,380,.10),
    (10,17,37,8300,7200,80,1800,.17),
    (45,15,115,3800,3750,100,180,.27),
    (43,18,102,2420,2360,100,180,.34),
    (45,15,90,1950,1920,100,230,.28),
    (47,13,120,3100,3100,100,200,.20),
    (56,25,140,5600,5600,100,160,.08),
    (42,16,95,4700,4100,100,650,.18),
    (45,15,82,6400,6000,100,2000,.26),
    (41,15,78,520,550,100,95,.20),
    (46,14,110,850,820,100,100,.06),
    (45,12,95,1350,1120,100,280,.09),
    (65,12,220,75,61,50,8,.65),
    (64,14,160,140,105,90,16,.13),
    (70,12,90,230,210,90,40,.05),
]


def pack(row):
    return np.array([row[0]/100, *np.log(row[1:])])


def unpack(row):
    return [row[0]*100, *np.exp(row[1:])]


def model(p, ts, fs, sigma, grad=False):
    """Expected power density, with a Gaussian approximation of STFT blur."""
    on = p[:,0,None]*100
    at,de,f0,f1,tau,bw,amp = (np.exp(p[:,i,None]) for i in range(1,8))
    u = np.maximum(ts[None,:]-on, 0)
    active = u > 0
    a = np.exp(-u/at)
    g = 1-a
    d = np.exp(-2*u/de)
    A = amp*g*g*d
    e = np.exp(-u/tau)
    fc = f1+(f0-f1)*e
    s2 = bw*bw+sigma*sigma
    delta = fs[None,None,:]-fc[:,:,None]
    G = np.exp(-.5*delta*delta/s2[:,:,None])/np.sqrt(2*np.pi*s2[:,:,None])
    Y = A[:,:,None]*G
    if not grad:
        return Y.sum(axis=0)
    return Y,G,delta,s2,A,u,active,a,g,d,e,at,de,f0,f1,tau,bw,amp


def quadrature(win):
    if win > 30:
        return [(-.23,.2), (0,.6), (.23,.2)]
    else:
        return [(0,1.)]


def loss_and_grad(pflat, datasets, prior, reg=.0005):
    p = pflat.reshape(-1,8)
    cost = 0.
    grad = np.zeros_like(p)
    for ts,fs,target,sigma,df,win in datasets:
        # Hellinger-like power distance, integrated in Hz, with a mild
        # preference for the leading attack. The floor limits emphasis on silence.
        weight = (1+.6*np.exp(-ts/60))[:,None]*df/len(ts)
        floor = 2e-7
        pieces = quadrature(win)
        pred = sum(w*model(p,ts+off*win,fs,sigma) for off,w in pieces)
        err = np.sqrt(pred+floor)-np.sqrt(target+floor)
        cost += np.sum(weight*err**2)
        dp = weight*err/np.sqrt(pred+floor)
        for off,w in pieces:
            Y,G,delta,s2,A,u,active,a,g,d,e,at,de,f0,f1,tau,bw,amp = model(p,ts+off*win,fs,sigma,True)
            V = dp[None,:,:]*w
            E = np.sum(V*G,axis=2)
            C = np.sum(V*Y*delta/s2[:,:,None],axis=2)
            W = np.sum(V*Y*(delta**2/s2[:,:,None]-1),axis=(1,2))
            dAdu = amp*d*(2*g*a/at-2*g*g/de)*active
            grad[:,0] += 100*np.sum(-E*dAdu+C*(f0-f1)*e/tau*active,axis=1)
            grad[:,1] += np.sum(E*(-2*amp*d*g*a*u/at),axis=1)
            grad[:,2] += np.sum(E*A*2*u/de,axis=1)
            grad[:,3] += np.sum(C*f0*e,axis=1)
            grad[:,4] += np.sum(C*f1*(1-e),axis=1)
            grad[:,5] += np.sum(C*(f0-f1)*e*u/tau,axis=1)
            grad[:,6] += W*(bw[:,0]**2/s2[:,0])
            grad[:,7] += np.sum(E*A,axis=1)
    diff = p-prior
    cost += reg*np.sum(diff**2)
    grad += 2*reg*diff
    return cost,grad.ravel()


def bounds_for(row):
    onset,at,de,f0,f1,tau,bw,amp = row
    lo = [max(-10,onset-28)/100,*np.log([max(1,at/5),max(8,de/4),f0*.72,f1*.68,8,max(2,bw/4),.001])]
    hi = [min(125,onset+35)/100,*np.log([min(90,at*4),min(650,de*4),f0*1.28,f1*1.38,350,bw*4,15])]
    return list(zip(lo,hi))


PARAMETER_NAMES = ['onset_ms','attack_ms','decay_ms','start_hz','end_hz','sweep_ms','bandwidth_hz','power']


def fit(reference, sr, rows=SWORD_IMPACT_PRIOR, maxiter=180, duration_ms=DURATION_MS, checkpoint=None):
    datasets = analyze(reference, sr, duration_ms)
    p = np.array([pack(row) for row in rows])
    bounds = [b for row in rows for b in bounds_for(row)]
    # Verify the analytic gradient at the initial point (a directional check).
    g = loss_and_grad(p.ravel(),datasets,p)[1]
    v = np.random.default_rng(3).normal(size=g.size)
    v /= np.linalg.norm(v)
    eps = 1e-6
    a = loss_and_grad(p.ravel()+v*eps,datasets,p)[0]
    b = loss_and_grad(p.ravel()-v*eps,datasets,p)[0]
    print('gradient check:',v@g,(a-b)/(2*eps),flush=True)
    initial = loss_and_grad(p.ravel(),datasets,p)[0]
    print('initial objective:',initial,flush=True)
    count = 0
    def callback(q):
        nonlocal count
        count += 1
        if count % 20 == 0:
            print('iteration',count,'objective',loss_and_grad(q,datasets,p)[0],flush=True)
            if checkpoint is not None:
                checkpoint(q.reshape(-1,8))
    result = optimize.minimize(loss_and_grad,p.ravel(),args=(datasets,p),jac=True,
        method='L-BFGS-B',bounds=bounds,callback=callback,
        options={'maxiter':maxiter,'ftol':1e-9,'gtol':1e-5,'maxcor':16})
    print(result.message, 'final objective:',result.fun,flush=True)
    params = [dict(zip(PARAMETER_NAMES, [round(float(x),5) for x in unpack(row)]))
              for row in result.x.reshape(-1,8)]
    return params, dict(initial=float(initial),final=float(result.fun),iterations=int(result.nit),success=bool(result.success),message=str(result.message))


def _fit_linear_gains(reference, sr, components, duration_ms, maxiter, reg, bound):
    target = analyze(reference, sr, duration_ms)
    cutoff = round(SR*duration_ms/1000)
    components = components[:, :cutoff]
    components /= np.sqrt(np.mean(components.sum(axis=0)**2))
    bases = []
    for (length,fft,lo,hi,sigma), (ts,fs,y,_,df,win) in zip(ANALYSIS_BANDS,target):
        f,t,z = signal.stft(components, SR, nperseg=length, noverlap=length-240,
                             nfft=fft, boundary='zeros', padded=True, axis=-1)
        # Apply the same spectral smoothing as analyze *before* selecting
        # bins; keep two extra bins on each edge so smoothing is accurate.
        window = signal.get_window('hann',length)
        z *= np.sqrt(2*window.sum()**2/(SR*(window**2).sum()))
        ids = np.flatnonzero((f>=lo)&(f<hi))
        first=max(0,ids[0]-4); last=min(len(f),ids[-1]+5)
        sel=slice(ids[0]-first,ids[-1]-first+1)
        zz=z[:,first:last,:len(ts)].transpose(0,2,1).copy()
        bases.append((zz,sel,y,(1+.6*np.exp(-ts/60))[:,None]*df/len(ts)))
    def objective(log_gains):
        gains=np.exp(log_gains)
        cost=0.; gradient=np.zeros_like(gains)
        for zz,sel,y,w in bases:
            z=np.einsum('m,mtf->tf',gains,zz)
            smooth=ndimage.gaussian_filter(abs(z)**2,(.8,.8))
            pred=smooth[:,sel]
            err=np.sqrt(pred+2e-7)-np.sqrt(y+2e-7)
            cost+=np.sum(w*err**2)
            d=np.zeros_like(smooth)
            d[:,sel]=w*err/np.sqrt(pred+2e-7)
            d=ndimage.gaussian_filter(d,(.8,.8))
            gradient+=2*gains*np.einsum('tf,mtf->m',d,(z.conj()[None,:,:]*zz).real)
        # Mild regularization toward the seed-independent fit: do not let the
        # second stage undo the structure merely to exploit stochastic phase.
        cost+=reg*np.dot(log_gains,log_gains)
        gradient+=2*reg*log_gains
        return cost,gradient
    q=np.zeros(len(components))
    initial=objective(q)[0]
    result=optimize.minimize(objective,q,jac=True,method='L-BFGS-B',
                            bounds=[(-bound,bound)]*len(q),options={'maxiter':maxiter,'ftol':1e-10})
    report = dict(initial=float(initial),final=float(result.fun),iterations=int(result.nit),
                  success=bool(result.success),message=str(result.message))
    return np.exp(result.x), report


def _analysis_filters(components):
    # This matches the linear part of the modal cue postprocessing.
    for kind, hz in [('highpass', 32), ('highpass', 28), ('lowpass', 13500)]:
        sos = signal.butter(2, hz, fs=SR, btype=kind, output='sos')
        components = signal.sosfilt(sos, components, axis=-1)
    return components


def refine_rendered_gains(reference, sr, modes, duration_ms=DURATION_MS, seed=831517,
                          render_ms=390, maxiter=80):
    """Refine gains against the actual generated waveform's STFT magnitudes.

    The stochastic excitation and its phase are fixed, independently seeded.
    Only the positive gains of the modal components are optimized. Multiple
    spectral resolutions use the same objective as the analytic first stage.
    """
    from ambition_sfx_renderer.backends.modal_foley import render_modal_components

    n = round(SR*render_ms/1000)
    components = render_modal_components(n, SR, np.random.default_rng(seed), dict(modes=modes))
    components = _analysis_filters(components)
    gains,report = _fit_linear_gains(reference, sr, components, duration_ms, maxiter, .001, .8)
    refined=[dict(mode,power=round(mode['power']*float(g*g),5))
             for mode,g in zip(modes,gains)]
    report['seed'] = seed
    print('render gain refinement:',report,flush=True)
    return refined,report


def refine_rendered_envelope(reference, sr, modes, duration_ms=DURATION_MS, seed=831517,
                             render_ms=390, maxiter=80):
    """Fit a sparse piecewise-linear amplitude curve, not the sample envelope."""
    from ambition_sfx_renderer.backends.modal_foley import render_modal_components

    n = round(SR*render_ms/1000)
    source = render_modal_components(n, SR, np.random.default_rng(seed), dict(modes=modes)).sum(axis=0)
    # Ten controls over the fitted region; interpolate in between. The last
    # control holds through the unfitted tail, which uses the source taper.
    times = np.array([0,.05,.12,.20,.30,.40,.53,.67,.83,1.0])*duration_ms
    t = np.arange(n)*1000/SR
    basis = np.stack([source*np.interp(t,times,unit) for unit in np.eye(len(times))])
    basis = _analysis_filters(basis)
    gains,report = _fit_linear_gains(reference,sr,basis,duration_ms,maxiter,.003,.6)
    points = [[round(float(t),3),round(float(g),5)] for t,g in zip(times,gains)]
    report['seed'] = seed
    print('render envelope refinement:',report,flush=True)
    return points,report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--maxiter', type=int, default=180)
    parser.add_argument('--duration-ms', type=float, default=DURATION_MS)
    parser.add_argument('--prior',type=Path,help='JSON list of initial modal rows in PARAMETER_NAMES order')
    parser.add_argument('--refine',action='store_true',help='Refine gains using a seeded actual render')
    parser.add_argument('--seed',type=int,default=831517)
    parser.add_argument('--render-ms',type=float,default=390)
    parser.add_argument('--prune-tail', type=int, default=0,
                        help='Drop this many trailing modes after fitting/refinement, preserving the retained seeded prefix')
    args = parser.parse_args()
    audio,sr = sf.read(args.reference, always_2d=True)
    rows=SWORD_IMPACT_PRIOR if args.prior is None else json.loads(args.prior.read_text())
    params,report = fit(audio.mean(axis=1),sr,rows=rows,maxiter=args.maxiter,duration_ms=args.duration_ms)
    result=dict(modes=params,fit=report)
    if args.refine:
        params,refinement=refine_rendered_gains(audio.mean(axis=1),sr,params,args.duration_ms,args.seed,args.render_ms)
        points,envelope_report=refine_rendered_envelope(audio.mean(axis=1),sr,params,args.duration_ms,args.seed,args.render_ms)
        result.update(modes=params,refinement=refinement,amplitude_curve=points,envelope_refinement=envelope_report)
    if not 0 <= args.prune_tail < len(result['modes']):
        parser.error('--prune-tail must leave at least one mode')
    if args.prune_tail:
        result['pruning'] = {'original_modes': len(result['modes']),
                             'trailing_modes_removed': args.prune_tail}
        result['modes'] = result['modes'][:-args.prune_tail]
    args.output.write_text(json.dumps(result,indent=2)+'\n')

if __name__ == '__main__':
    main()
