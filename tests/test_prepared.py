from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from ambition_sfx_renderer.errors import SchemaError
from ambition_sfx_renderer.layers import render_layer, render_layer_source
from ambition_sfx_renderer.prepared import prepare_cue, prepare_layer
from ambition_sfx_renderer.render import render_cue
from ambition_sfx_renderer.schema import load_cue

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = dict(sample_rate=48000, channels=2, duration_seconds=0.26, seed=3,
               base_dir=ROOT, buffer_size=128)


@pytest.mark.parametrize("kind", ["oscillator", "noise_burst", "dawdreamer_faust"])
def test_local_duration_defines_the_source_control_and_retained_spans(kind):
    layer = prepare_layer(dict(kind=kind, duration_ms=160), CONTEXT)
    assert layer.source_frames == layer.retained_frames == 7680
    assert layer.source_context(CONTEXT)["duration_seconds"] == 0.16
    assert "duration_ms" not in layer.parameters


def test_an_explicit_long_source_keeps_its_control_span_before_the_common_crop():
    parameters = dict(kind="synth_tone", duration_ms=80, source_duration_ms=200,
                      frequency_hz=dict(start=220, end=880), waveform="sine")
    layer = prepare_layer(parameters, CONTEXT)
    whole = render_layer_source(layer, CONTEXT)
    retained = render_layer(layer, CONTEXT)
    assert layer.source_frames == 9600
    assert layer.retained_frames == 3840
    np.testing.assert_array_equal(retained, whole[:, :3840])


@pytest.mark.parametrize("updates", [dict(duration_ms=0), dict(duration_ms=float("nan")),
                                     dict(source_duration_ms=260), dict(duration_ms=20, duration_seconds=0.03)])
def test_invalid_or_ambiguous_intervals_are_rejected(updates):
    with pytest.raises(SchemaError):
        prepare_layer(dict(kind="synth_tone", **updates), CONTEXT)


@pytest.mark.parametrize("cue,spans", [("dialogue.quest.flag_set", [7680, 5760]),
                                     ("enemy.slime.alert", [3360, 7200])])
def test_the_first_customers_prepare_local_spans_and_fixed_safety(cue, spans):
    spec = load_cue(ROOT / "sounds" / "active" / f"{cue}.sfx.yaml")
    program = prepare_cue(spec)
    assert [layer.source_frames for layer in program.layers] == spans
    assert [layer.retained_frames for layer in program.layers] == spans
    assert any(layer.requirements for layer in program.layers)
    assert program.final_safety[0]["target_peak_db"] == -8
    assert program.final_safety[0]["lowpass_hz"] == 7000
    assert program.final_safety[0]["deharsh_amount"] == 0.2


def test_a_fixed_policy_and_seed_keep_the_same_pcm_after_a_cue_rename(tmp_path):
    raw = dict(schema="ambition.sfxir.v1", id="ui.old", duration_ms=100,
               render=dict(sample_rate=8000, channels=1, seed=11, safety_profile="game_sfx_fixed_v1"),
               layers=[dict(kind="noise", duration_ms=100, color="white")])
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(raw))
    first = load_cue(path)
    renamed = deepcopy(raw)
    renamed["id"] = "boss.metal.impact.loop"
    second_path = tmp_path / "renamed.yaml"
    second_path.write_text(yaml.safe_dump(renamed))
    second = load_cue(second_path)
    np.testing.assert_array_equal(render_cue(first)[0], render_cue(second)[0])
    assert prepare_cue(first).final_safety == prepare_cue(second).final_safety


def test_native_faust_pitch_reaches_the_local_end_instead_of_the_parent_span():
    pytest.importorskip("dawdreamer")
    source = dict(kind="faust", duration_ms=160, dsp="patches/faust/tone.dsp",
                  parameters={"/AmbitionTone/freq": dict(start=220, end=880), "/AmbitionTone/gain": -12})
    local = render_layer_source(prepare_layer(source, CONTEXT), CONTEXT)[0]
    cropped = render_layer_source(prepare_layer(dict(source, source_duration_ms=260), CONTEXT), CONTEXT)[0][:7680]
    def late_frequency(audio):
        crossings = np.flatnonzero(np.diff(np.signbit(audio)))
        intervals = np.diff(crossings[crossings > len(audio) - 480])
        return 48000 / (2 * np.median(intervals))
    assert 820 < late_frequency(local) < 900
    assert 580 < late_frequency(cropped) < 650
    assert local.shape == (7680,)
