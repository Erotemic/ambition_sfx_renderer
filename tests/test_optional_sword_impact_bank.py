"""Material contact pools are optional, complete, and independently renderable."""
from pathlib import Path
import json

import numpy as np
import pytest

from ambition_sfx_renderer.render import render_cue
from ambition_sfx_renderer.schema import find_cue, iter_cue_files, load_cue

ROOT = Path(__file__).resolve().parents[1]
SOUNDS = ROOT / 'sounds'
MANIFEST = json.loads((ROOT / 'docs/optional_sword_impact_bank.json').read_text())
GROUPS = MANIFEST['groups']
IDS = [v['id'] for pool in GROUPS.values() for v in pool]
EXTRAS = [v['id'] for v in MANIFEST['standalone']]


def test_bank_inventory():
    assert set(GROUPS) == {'neutral', 'flesh.light', 'flesh.deep', 'metal.chink', 'metal.gong', 'robot'}
    assert all(len(pool) == 5 for pool in GROUPS.values())
    assert len(set(IDS)) == len(IDS) == 30
    assert GROUPS['neutral'][0]['id'] == 'weapon.sword.impact.modal'
    active = {p.name for p in iter_cue_files(SOUNDS, group='active')}
    optional = {p.name for p in iter_cue_files(SOUNDS, group='examples')}
    assert set(EXTRAS) == {'weapon.impact.blunt.compact', 'weapon.impact.blunt.heavy'}
    assert set(EXTRAS).isdisjoint(IDS)
    assert all(row['description'] for pool in GROUPS.values() for row in pool)
    assert all(row['description'] for row in MANIFEST['standalone'])
    for cid in IDS + EXTRAS:
        assert cid + '.sfx.yaml' in optional
        assert cid + '.sfx.yaml' not in active
        assert find_cue(cid, root=SOUNDS).parent == (SOUNDS/'examples').resolve()


@pytest.mark.parametrize('cue_id', IDS + EXTRAS)
def test_bank_contact_render(cue_id):
    spec = load_cue(find_cue(cue_id, root=SOUNDS))
    assert all(layer['kind'] == 'noise_burst' and layer['mode'] == 'modal_foley'
               for layer in spec.layers)
    assert sum(len(layer['modes']) for layer in spec.layers) <= 40
    audio, report = render_cue(spec)
    assert audio.shape == (2, round(spec.duration_seconds * spec.sample_rate))
    assert np.isfinite(audio).all()
    # Final safety filtering can reduce peak after recipe normalization.
    assert 10**(-6/20) <= np.max(np.abs(audio)) <= 10**(-4/20) * 1.01
    assert np.sqrt(np.mean(audio**2)) > .01
    # At least five percent of contact energy arrives within 30 ms.
    energy = np.sum(audio**2, axis=0)
    assert np.sum(energy[:round(.030 * spec.sample_rate)]) >= .05 * np.sum(energy)
    assert np.max(np.abs(audio[:, -1])) < .01
    assert np.array_equal(audio, render_cue(spec)[0])
    assert report['id'] == cue_id


def test_pool_variants_not_identical():
    for group, pool in GROUPS.items():
        renders = [render_cue(load_cue(find_cue(row['id'], root=SOUNDS)))[0] for row in pool]
        for i, x in enumerate(renders):
            for y in renders[:i]:
                n=min(x.shape[-1], y.shape[-1])
                a, b = x[0,:n], y[0,:n]
                similarity = abs(np.dot(a,b)) / (np.linalg.norm(a)*np.linalg.norm(b))
                assert similarity < .98, group


@pytest.mark.parametrize('suffix', ['neutral.04', 'neutral.05',
                                    'flesh.light.03', 'flesh.light.05'])
def test_revised_contacts_retain_cutting_edge(suffix):
    """Guard against returning to bass-dominated neutral impacts."""
    from scipy.signal import welch

    spec = load_cue(find_cue('weapon.sword.impact.' + suffix, root=SOUNDS))
    audio = render_cue(spec)[0].mean(axis=0)
    frequency, power = welch(audio[:round(.3 * spec.sample_rate)],
                             spec.sample_rate, nperseg=1024)
    assert power[frequency < 200].sum() / power.sum() < .45
    assert power[frequency > 2500].sum() / power.sum() > .25
