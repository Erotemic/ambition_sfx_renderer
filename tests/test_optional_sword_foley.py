"""Opt-in blade cues remain deterministic and outside the default collection."""
from pathlib import Path

import numpy as np
import pytest

from ambition_sfx_renderer.backends.modal_foley import render_modal_foley
from ambition_sfx_renderer.schema import find_cue, iter_cue_files, load_cue
from ambition_sfx_renderer.render import render_cue

ROOT = Path(__file__).resolve().parents[1] / 'sounds'
IMPACT = 'weapon.sword.impact.modal'
SWINGS = [f'weapon.sword.swing.foley.{kind}' for kind in ('aerial', 'fall', 'rise', 'thrust')]


def test_optional_cue_discovery():
    active = {path.name for path in iter_cue_files(ROOT, group='active')}
    optional = {path.name for path in iter_cue_files(ROOT, group='examples')}
    for cue_id in [IMPACT, *SWINGS]:
        name = cue_id + '.sfx.yaml'
        assert name in optional
        assert name not in active
        assert find_cue(cue_id, root=ROOT) == (ROOT / 'examples' / name).resolve()


@pytest.mark.parametrize('cue_id', [IMPACT, *SWINGS])
def test_optional_cue_render(cue_id):
    spec = load_cue(find_cue(cue_id, root=ROOT))
    audio, report = render_cue(spec)
    assert audio.shape == (2, round(spec.sample_rate * spec.duration_seconds))
    assert np.isfinite(audio).all()
    assert np.max(np.abs(audio)) > 0.1
    assert np.array_equal(audio, render_cue(spec)[0])
    assert report['id'] == cue_id


@pytest.mark.parametrize('sample_rate', [24000, 48000])
def test_pruned_modal_source(sample_rate):
    layer = load_cue(find_cue(IMPACT, root=ROOT)).layers[0]
    assert len(layer['modes']) == 20
    assert len(layer['amplitude_curve']) == 10
    n = round(.39 * sample_rate)
    a = render_modal_foley(n, sample_rate, np.random.default_rng(831517), layer)
    b = render_modal_foley(n, sample_rate, np.random.default_rng(831518), layer)
    assert a.shape == (n,)
    assert np.isfinite(a).all()
    assert not np.array_equal(a, b)
    assert np.max(np.abs(a)) == pytest.approx(1)
    assert a[0] == 0
    assert np.max(np.abs(a[-sample_rate // 100:])) < .15
