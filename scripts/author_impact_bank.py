"""Assemble the optional sword contact banks from fit_impact_bank.py outputs.

All cues are complete alternatives to a single contact, not additional layers
for the existing contact cue. Layering of material response is authored here;
runtime routing/randomization is intentionally not implemented.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CUE_ROOT = 'weapon.sword.impact'
ACCEPTED = CUE_ROOT + '.modal'
GROUPS = ('neutral', 'flesh.light', 'flesh.deep', 'metal.chink', 'metal.gong', 'robot')

# Audition intent, not a claim that a spectral fit perceptually matches it.
DESCRIPTIONS = {
    'neutral': (
        'Bright descending blade edge with a delayed pressure response.',
        'Weighty all-purpose contact with a trailing cutting texture.',
        'Shorter, lighter all-purpose contact with a bright tail.',
        'Sharp decisive slash with a compact body.',
        'Bright penetrating contact with a separate low response.',
    ),
    'flesh.light': (
        'Fine katana-like cut with a little soft body.',
        'Dry, bright slicing rasp with very little bass.',
        'Quick, bright shallow incision with minimal ringing.',
        'Short soft contact with a compact low pulse.',
        'Quick, slightly rougher slicing contact without a metallic tail.',
    ),
    'flesh.deep': (
        'Extended ripping slash with strong cutting texture.',
        'Heavy cutting strike with a substantial low response.',
        'Weighty cut with a lower-midrange tearing body.',
        'Compact heavy strike with a defined cutting accent.',
        'Penetrating strike with a low-midrange body and later edge.',
    ),
    'metal.chink': (
        'Direct armor-cut contact with a short bright clang.',
        'High, thin metal tick and short ring.',
        'Lower, thicker plate chink.',
        'Very high, quick glancing metallic tick.',
        'Mid-pitched metal chink with several brief resonances.',
    ),
    'metal.gong': (
        'Low, rounded gong with an inharmonic melodic tail.',
        'Brighter medium-pitched ringing metal body.',
        'Deepest, longest low gong.',
        'Higher, shorter and more pointed metal ring.',
        'Layered low and middle ringing tones.',
    ),
    'robot': (
        'Hard shell strike with a short mechanical response.',
        'Brighter shell hit with a compact moving-mechanism accent.',
        'Lower shell contact with a restrained mechanical response.',
        'Sharper, higher shell edge with prominent machinery texture.',
        'Mid-low shell hit with a longer mechanical response.',
    ),
}
REVISED_FITS = {
    'neutral04': 'sharp_neutral04',
    'neutral05': 'sharp_neutral05',
    'light03': 'sharp_light03',
    'light05': 'sharp_light05',
}

BLUNT_EXTRAS = (
    ('neutral04', 'weapon.impact.blunt.compact',
     'Compact bass-dominated thump; candidate for blunt weapons or solid-body collisions, not a sword cut.'),
    ('neutral05', 'weapon.impact.blunt.heavy',
     'Deep designed pressure hit; candidate for heavy blunt weapons or knockback, not a sword cut.'),
)


def fit_layer(fit, name, *, pitch=1., speed=1., gain_db=0., start_ms=0.,
              duration_ms=None, seed=None):
    """Transform a modal recipe, including its amplitude controls, together."""
    modes = copy.deepcopy(fit['modes'])
    for m in modes:
        for k in ('onset_ms', 'attack_ms', 'decay_ms', 'sweep_ms'):
            m[k] = round(m[k] / speed, 5)
        for k in ('start_hz', 'end_hz', 'bandwidth_hz'):
            m[k] = round(m[k] * pitch, 5)
    return dict(name=name, kind='noise_burst', mode='modal_foley', modes=modes,
                amplitude_curve=[[round(t / speed, 5), g] for t, g in fit['amplitude_curve']],
                seed=fit['seed'] if seed is None else seed,
                start_ms=start_ms, gain_db=gain_db,
                duration_ms=duration_ms or round(fit['render_ms'] / speed))


def resonant_layer(name, bank, *, seed, duration_ms, start_ms=0., gain_db=0.):
    # Each row: frequency, decay, power, bandwidth. Metal is deliberately
    # inharmonic. Small stochastic linewidth avoids a bank of pure sinusoids.
    modes = [dict(onset_ms=0., attack_ms=2., decay_ms=decay,
                  start_hz=freq * 1.015, end_hz=freq, sweep_ms=15.,
                  bandwidth_hz=width, power=power)
             for freq, decay, power, width in bank]
    return dict(name=name, kind='noise_burst', mode='modal_foley', modes=modes,
                seed=seed, duration_ms=duration_ms, start_ms=start_ms, gain_db=gain_db)


def cue(cue_id, seed, layers, notes):
    length = max(layer.get('start_ms',0) + layer['duration_ms'] for layer in layers)
    return dict(schema='ambition.sfxir.v1', id=cue_id, duration_ms=int(length),
                render=dict(sample_rate=48000, channels=2, seed=seed, buffer_size=128,
                            safety_lowpass_hz=13500, final_peak_db=-4.,
                            deharsh_amount=0., safety_clip_mix=0.),
                layers=layers, postprocess=[dict(effect='highpass', cutoff_hz=32),
                                            dict(effect='fade_edges', fade_in_ms=.25, fade_out_ms=8),
                                            dict(effect='normalize_peak', target_db=-4.)],
                notes=notes)


def source_note(fit):
    return f"{fit['source']} from {fit['start_seconds']:.3f}s for {fit['fit_ms']}ms"


def revised_contact_layer(fit, key):
    """Keep sharp transients in the foreground of two new neutral strikes."""
    if key == 'neutral04':
        layer = fit_layer(fit, 'fitted_contact', speed=1.24)
        for mode in layer['modes']:
            center = (mode['start_hz'] + mode['end_hz']) / 2
            # Compact strike: emphasize the edge, not the pressure pulse.
            if center > 2100:
                mode['power'] *= 1.7
            elif center < 200:
                mode['power'] *= .65
    elif key == 'neutral05':
        layer = fit_layer(fit, 'fitted_contact')
        for mode in layer['modes']:
            if max(mode['start_hz'], mode['end_hz']) < 200:
                mode['power'] *= .35
                mode['onset_ms'] += 8.
    else:
        layer = fit_layer(fit, 'fitted_contact')
    return layer


def generate(fits):
    """Yield group, index, recipe, local-source provenance, generation method."""
    for group, prefix, indices in [('neutral', 'neutral', range(2, 6)),
                                   ('flesh.light','light',range(1,6)),
                                   ('flesh.deep','deep',range(1,6))]:
        for i in indices:
            key = f'{prefix}{i:02d}'
            fit = fits[REVISED_FITS.get(key, key)]
            cue_id = f'{CUE_ROOT}.{group}.{i:02d}'
            note = source_note(fit)
            layer = revised_contact_layer(fit, key)
            method = 'shaped_reference_fit' if key in ('neutral04', 'neutral05') else 'reference_fit'
            shape_note = ('; authored timing and edge/body balance' if method == 'shaped_reference_fit' else '')
            yield group, i, cue(cue_id,fit['seed'],[layer],
                                f'Optional procedural contact; modal fit to {note}{shape_note}. No samples.'), [note], method

    armor = fits['armor']
    # Five light metal colors: direct armor cut, then four different pitched
    # edges and short ring bodies. Do not claim five independent armor recordings.
    chinks = [None,
              (1.10, 1.45, 120, -7., [(2600,62,1.,4.),(4090,46,.55,7.),(6820,32,.18,15.)]),
              (.87, 1.20, 160, -5., [(1830,95,1.,3.),(2960,64,.55,6.),(4880,43,.25,10.)]),
              (1.22, 1.65, 105, -4., [(3450,45,1.,6.),(5510,35,.65,9.),(8390,22,.18,18.)]),
              (.98, 1.30, 145, -6., [(2120,54,.8,5.),(3210,80,1.,4.),(5140,40,.36,10.),(7330,28,.1,20.)])]
    for i, design in enumerate(chinks, 1):
        cid=f'{CUE_ROOT}.metal.chink.{i:02d}'
        seed=852100+i*101
        if design is None:
            layers=[fit_layer(armor,'fitted_armor_contact')]
            method='reference_fit'
        else:
            pitch,speed,length,gain,ring=design
            layers=[fit_layer(armor,'armor_edge',pitch=pitch,speed=speed,duration_ms=length,
                              seed=seed),
                    resonant_layer('thin_metal_response',ring,seed=seed+1,
                                   duration_ms=length+20,start_ms=3,gain_db=gain)]
            method='designed_from_armor'
        note=source_note(armor)
        yield 'metal.chink',i,cue(cid,seed,layers,
            f'Optional metal contact {i}; {method}; edge based on {note}. No samples.'),[note],method

    # Larger/thicker objects: short defined blade edge and five independently
    # authored, longer resonant bodies. No full second impact is stacked on top.
    gongs=[(.80,1.5,100, -1.,[(162,220,1.,3.),(251,180,.65,3.),(391,125,.35,5.),(635,90,.18,7.)]),
           (.92,1.65,90,-3.,[(218,180,1.,4.),(346,145,.6,4.),(520,110,.38,6.),(848,75,.17,11.)]),
           (.72,1.4,115,1.,[(114,250,1.,2.5),(188,205,.75,3.),(307,160,.45,4.),(490,100,.24,7.)]),
           (1.03,1.85,80,-2.,[(289,130,1.,5.),(453,110,.65,5.),(708,80,.42,8.),(1120,55,.15,12.)]),
           (.85,1.55,105,0.,[(145,220,.8,3.),(230,200,1.,3.),(367,145,.5,4.),(583,100,.28,6.),(960,65,.10,12.)])]
    for i,(pitch,speed,length,body_gain,ring) in enumerate(gongs,1):
        cid=f'{CUE_ROOT}.metal.gong.{i:02d}'; seed=853100+i*103
        layers=[fit_layer(armor,'armor_edge',pitch=pitch,speed=speed,duration_ms=length,
                          seed=seed,gain_db=-1.),
                resonant_layer('heavy_metal_response',ring,seed=seed+1,
                               duration_ms=420 if i!=3 else 520,start_ms=5,gain_db=body_gain)]
        note=source_note(armor)
        yield 'metal.gong',i,cue(cid,seed,layers,
            f'Optional large metal impact {i}; fitted armor edge based on {note}; designed body. No samples.'),[note],'designed_from_armor'

    # Transformer is moving machinery, NOT a recording of blade contact. Use
    # independently fitted snippets only as subordinate mechanical responses.
    # The hard edge remains distinct and timing is compressed to contact scale.
    robot_designs=[(.94,1.7,100,1.65, -6.),(1.08,1.8,90,1.9,-5.),
                   (.84,1.55,105,1.45,-7.),(1.15,1.85,85,1.7,-4.),(.90,1.65,105,1.55,-6.)]
    for i,(pitch,speed,length,mech_speed,mech_gain) in enumerate(robot_designs,1):
        cid=f'{CUE_ROOT}.robot.{i:02d}'; seed=854100+i*107
        mech=fits[f'mechanical{i:02d}']
        layers=[fit_layer(armor,'hard_shell_contact',pitch=pitch,speed=speed,
                          duration_ms=length,seed=seed),
                fit_layer(mech,'mechanical_response',speed=mech_speed,
                          start_ms=5,gain_db=mech_gain)]
        notes=[source_note(armor), source_note(mech)]
        yield 'robot',i,cue(cid,seed,layers,
            f'Optional robot contact {i}; armor edge and mechanical texture from {notes[0]}; {notes[1]}. No samples.'),notes,'layered_mechanical_fit'


def standalone(fits):
    """Keep the two bass-heavy rejected sword hits outside the sword pools."""
    for key, cid, description in BLUNT_EXTRAS:
        fit = fits[key]
        note = source_note(fit)
        # Preserve the original synthesis and seed; only the identifier and
        # authoring notes change. These are not eligible sword bank entries.
        yield cue(cid, fit['seed'], [fit_layer(fit, 'fitted_contact')],
                  f'{description} Modal fit to {note}. No samples.'), [note], description


def write_new(path, data):
    if path.exists() and path.read_text() != data:
        raise FileExistsError(f'Refusing to replace differing existing file: {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fits',type=Path)
    p.add_argument('--output',type=Path,default=ROOT/'sounds/examples')
    p.add_argument('--manifest',type=Path,default=ROOT/'docs/optional_sword_impact_bank.json')
    args=p.parse_args()
    fits={p.stem:json.loads(p.read_text()) for p in args.fits.glob('*.json')}
    groups={group:[] for group in GROUPS}
    groups['neutral'].append(dict(id=ACCEPTED, method='accepted_pruned_fit',
                                  description=DESCRIPTIONS['neutral'][0],
                                  references=['547035__cogfirestudios__hit-impact-sword.wav from 0.000s for 300ms']))
    for group,i,recipe,refs,method in generate(fits):
        write_new(args.output/(recipe['id']+'.sfx.yaml'),
                  yaml.safe_dump(recipe,sort_keys=False,width=110))
        groups[group].append(dict(id=recipe['id'],method=method,references=refs,
                                  description=DESCRIPTIONS[group][i-1]))
    assert all(len(v)==5 for v in groups.values())
    extras=[]
    for recipe, refs, description in standalone(fits):
        write_new(args.output/(recipe['id']+'.sfx.yaml'),
                  yaml.safe_dump(recipe,sort_keys=False,width=110))
        extras.append(dict(id=recipe['id'],method='reference_fit',
                           references=refs,description=description))
    manifest=dict(schema='optional-authoring-bank-v1',
                  notes='Authoring inventory only; not loaded by the audio engine.',
                  groups=groups,standalone=extras)
    write_new(args.manifest,json.dumps(manifest,indent=2)+'\n')
    print('29 sword cue recipes plus two standalone blunt cues; 30 in sword banks including the accepted modal impact.')


if __name__=='__main__':
    main()
