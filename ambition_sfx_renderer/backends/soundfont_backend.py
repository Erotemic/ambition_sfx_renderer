"""SoundFont layer backend: one note through the FluidSynth executable.

The backend writes a one-note Standard MIDI File and renders it with the
``fluidsynth`` command (a subprocess, so no LGPL library is linked). The
render is deterministic: FluidSynth renders a file faster than real time,
with fixed settings, and the same inputs give the same samples.

Layer fields:

- ``soundfont``: path to the ``.sf2`` file.
- ``midi_program``: the 0-based value in the MIDI Program Change message
  (0..127). General MIDI lists programs 1-based, so GM #80 Ocarina is
  ``midi_program: 79``. The names ``program`` and ``gm_program`` are refused
  because they do not say which base they use.
- ``bank``: MIDI bank (CC 0), default 0.
- ``note``: a MIDI note number (60 = C4) or a note name such as ``C5``,
  ``F#4`` or ``Bb3``.
- ``velocity``: 1..127, default 100.
- ``note_ms``: time from note-on to note-off. The layer duration must also
  hold the release after the note-off.
- ``synth_gain``: FluidSynth master gain (``-g``), default 0.8.
- ``fluid_reverb`` / ``fluid_chorus``: FluidSynth's own reverb and chorus,
  default off. The cue's effect chain is the normal place for reverb.
"""

from __future__ import annotations

import functools
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ambition_sfx_renderer.audio import fit_length, stereoize
from ambition_sfx_renderer.errors import SchemaError
from ambition_sfx_renderer.io import read_audio
from ambition_sfx_renderer.paths import resolve_path

FIELDS = frozenset(
    {"soundfont", "midi_program", "bank", "note", "velocity", "note_ms",
     "synth_gain", "fluid_reverb", "fluid_chorus"}
)
AMBIGUOUS_FIELDS = {
    "program": "midi_program (0-based)",
    "gm_program": "midi_program (0-based; GM #80 Ocarina = 79)",
}
_PITCH_CLASS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NOTE_NAME = re.compile(r"^([A-Ga-g])([#b]?)(-?\d+)$")


def note_number(value: Any) -> int:
    """Return the MIDI note for an integer or a name (C4 = 60)."""
    if isinstance(value, bool):
        raise SchemaError(f"note must be a MIDI number or a note name, got {value!r}")
    if isinstance(value, int):
        number = value
    else:
        match = _NOTE_NAME.match(str(value).strip())
        if match is None:
            raise SchemaError(f"note must be a MIDI number or a name like C5 or F#4, got {value!r}")
        letter, accidental, octave = match.groups()
        number = (int(octave) + 1) * 12 + _PITCH_CLASS[letter.upper()]
        number += {"#": 1, "b": -1, "": 0}[accidental]
    if not 0 <= number <= 127:
        raise SchemaError(f"note {value!r} is outside MIDI range 0..127")
    return number


def _int_field(layer: dict[str, Any], key: str, default: int | None, low: int, high: int) -> int:
    value = layer.get(key, default)
    if value is None:
        raise SchemaError(f"soundfont layer requires {key}")
    if isinstance(value, bool) or int(value) != value or not low <= int(value) <= high:
        raise SchemaError(f"{key} must be an integer in {low}..{high}, got {value!r}")
    return int(value)


def _check_fields(layer: dict[str, Any]) -> None:
    for key, replacement in AMBIGUOUS_FIELDS.items():
        if key in layer:
            raise SchemaError(f"soundfont layer: use {replacement}, not {key!r}")
    unknown = set(layer) - FIELDS
    if unknown:
        raise SchemaError(f"soundfont layer has unknown fields {sorted(unknown)}")


def soundfont_path(layer: dict[str, Any], base_dir: Path | None) -> Path:
    if not layer.get("soundfont"):
        raise SchemaError("soundfont layer requires soundfont: <path to .sf2>")
    path = resolve_path(str(layer["soundfont"]), base_dir=base_dir)
    if not path.is_file():
        raise FileNotFoundError(f"SoundFont not found: {path}")
    return path


def fluidsynth_executable() -> str:
    path = shutil.which("fluidsynth")
    if path is None:
        raise FileNotFoundError(
            "soundfont layer needs the fluidsynth executable (apt install fluidsynth)"
        )
    return path


@functools.lru_cache(maxsize=None)
def _sha256(path: str, size: int, mtime_ns: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    """Return the content sha256; the cache key holds size and mtime."""
    stat = Path(path).stat()
    return _sha256(str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns)


@functools.lru_cache(maxsize=None)
def fluidsynth_version(executable: str) -> str:
    result = subprocess.run(
        [executable, "--version"], check=True, capture_output=True, text=True
    )
    match = re.search(r"runtime version (\S+)", result.stdout)
    if match is None:
        raise RuntimeError(f"no version in the output of {executable} --version")
    return match.group(1)


def source_materials(layer: dict[str, Any], base_dir: Path | None) -> dict[str, Any]:
    """Identify the SoundFont file and the FluidSynth executable that a layer uses."""
    path = soundfont_path(layer, base_dir)
    executable = fluidsynth_executable()
    return {
        "soundfont": {"path": str(path), "size": path.stat().st_size, "sha256": file_sha256(path)},
        "fluidsynth": {"path": executable, "version": fluidsynth_version(executable)},
    }


def _vlq(value: int) -> bytes:
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def one_note_midi(*, program: int, bank: int, note: int, velocity: int,
                  note_ms: int, total_ms: int) -> bytes:
    """Return a format-0 MIDI file. One tick is one millisecond."""
    division = 1000
    tempo = 1_000_000  # microseconds per quarter note: 1000 ticks = 1 s
    events = [
        (0, b"\xff\x51\x03" + tempo.to_bytes(3, "big")),
        (0, bytes([0xB0, 0, bank])),
        (0, bytes([0xC0, program])),
        (0, bytes([0x90, note, velocity])),
        (note_ms, bytes([0x80, note, 0])),
        (max(total_ms, note_ms), b"\xff\x2f\x00"),
    ]
    track = bytearray()
    now = 0
    for tick, data in events:
        track += _vlq(tick - now) + data
        now = tick
    header = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big")
    header += (1).to_bytes(2, "big") + division.to_bytes(2, "big")
    return header + b"MTrk" + len(track).to_bytes(4, "big") + bytes(track)


def render_soundfont_layer(layer: dict[str, Any], context: dict[str, Any]) -> np.ndarray:
    _check_fields(layer)
    sample_rate = int(context["sample_rate"])
    frames = context.get("source_frames")
    if frames is None:
        raise SchemaError("soundfont layer needs a duration")
    program = _int_field(layer, "midi_program", None, 0, 127)
    bank = _int_field(layer, "bank", 0, 0, 127)
    velocity = _int_field(layer, "velocity", 100, 1, 127)
    note = note_number(layer.get("note"))
    total_ms = int(np.ceil(frames * 1000 / sample_rate))
    note_ms = int(round(float(layer.get("note_ms", total_ms))))
    if not 1 <= note_ms <= total_ms:
        raise SchemaError(f"note_ms must be in 1..{total_ms} (the layer duration)")
    gain = float(layer.get("synth_gain", 0.8))
    soundfont = soundfont_path(layer, context.get("base_dir"))
    executable = fluidsynth_executable()
    midi = one_note_midi(program=program, bank=bank, note=note, velocity=velocity,
                         note_ms=note_ms, total_ms=total_ms)
    with tempfile.TemporaryDirectory(prefix="ambition_sfx_sf2_") as tmp:
        midi_path = Path(tmp) / "note.mid"
        wav_path = Path(tmp) / "note.wav"
        midi_path.write_bytes(midi)
        command = [
            executable, "-ni", "-q",
            "-R", "1" if layer.get("fluid_reverb", False) else "0",
            "-C", "1" if layer.get("fluid_chorus", False) else "0",
            "-g", repr(gain), "-r", str(sample_rate),
            "-o", "synth.cpu-cores=1",
            "-T", "wav", "-O", "float", "-F", str(wav_path),
            str(soundfont), str(midi_path),
        ]
        # HOME is set to the temp folder so no user FluidSynth config is read.
        env = dict(os.environ, HOME=tmp)
        result = subprocess.run(command, capture_output=True, text=True, env=env)
        if result.returncode != 0 or not wav_path.is_file():
            raise RuntimeError(f"fluidsynth failed ({result.returncode}): {result.stderr.strip()}")
        audio, _ = read_audio(wav_path, target_sample_rate=sample_rate)
    audio = stereoize(audio, channels=int(context["channels"]))
    return fit_length(audio, int(frames)).astype(np.float32)
