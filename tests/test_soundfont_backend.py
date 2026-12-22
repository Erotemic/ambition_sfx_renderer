from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from ambition_sfx_renderer.backends.soundfont_backend import fluidsynth_executable, fluidsynth_version, note_number
from ambition_sfx_renderer.errors import SchemaError
from ambition_sfx_renderer.layers import render_layer_source
from ambition_sfx_renderer.prepared import prepare_layer

SOUNDFONT = Path("/usr/share/sounds/sf2/FluidR3_GM.sf2")
needs_fluidsynth = pytest.mark.skipif(
    shutil.which("fluidsynth") is None or not SOUNDFONT.is_file(),
    reason="needs the fluidsynth executable and FluidR3_GM.sf2",
)
CONTEXT = {"sample_rate": 48_000, "channels": 2, "duration_seconds": 0.6, "seed": 1}


def _render(**fields):
    layer = {"kind": "soundfont", "soundfont": str(SOUNDFONT), "midi_program": 79,
             "note": "C5", "note_ms": 300, "duration_ms": 600, **fields}
    return render_layer_source(prepare_layer(layer, CONTEXT), CONTEXT)


def test_note_names_use_c4_as_midi_60() -> None:
    assert [note_number(n) for n in ("C4", "C5", "F#4", "Bb3", 81)] == [60, 72, 66, 58, 81]
    with pytest.raises(SchemaError):
        note_number("H2")


@needs_fluidsynth
def test_soundfont_note_is_deterministic_and_at_pitch() -> None:
    first = _render()
    assert first.shape == (2, 28_800)
    assert np.array_equal(first, _render())
    held = first[0, 4_800:14_400]
    spectrum = np.abs(np.fft.rfft(held * np.hanning(held.size)))
    peak_hz = np.argmax(spectrum) * 48_000 / held.size
    assert abs(peak_hz - 523.25) < 15.0
    # The note-off at 300 ms releases the voice before the layer ends.
    assert np.abs(first[:, -2_400:]).max() < 0.05 * np.abs(first).max()


@needs_fluidsynth
def test_the_cue_hash_holds_the_fluidsynth_version() -> None:
    assert fluidsynth_version(fluidsynth_executable())[0].isdigit()


@needs_fluidsynth
def test_soundfont_layer_refuses_an_ambiguous_program_field() -> None:
    with pytest.raises(SchemaError, match="midi_program"):
        _render(gm_program=80)
