"""Rain and thunder: the `drops` and `thunder` noise modes.

Rain is many small separate sounds, and its loudness is how many of them there
are. `drops` lays drops at random places in time and across the stereo field.
Most are far off and quiet, and a few are near. `thunder` is a chain of claps
from one long bolt: the near end is heard first, and each later clap has come
further through the air, which takes its high notes away.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal


def _peak(audio: np.ndarray) -> np.ndarray:
    top = float(np.max(np.abs(audio))) if audio.size else 0.0
    return (audio / top if top > 1e-9 else audio).astype(np.float32)


def _log_between(rng: np.random.Generator, pair: Any) -> float:
    low, high = (float(v) for v in pair)
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def render_drops(n: int, sample_rate: int, rng: np.random.Generator, layer: dict[str, Any]) -> np.ndarray:
    """``per_second`` drops. Each takes its note from ``hz`` and its length from
    ``decay_ms`` (``[low, high]``). ``ring`` is how much of it is a note and not
    a tick: 0 is rain on stone, 1 is a drop in water, whose note goes up by
    ``rise``. ``near`` is how far the near drops stand out: 1 is an even field,
    and more is a quieter field with a few loud drops."""
    ring = float(layer.get("ring", 0.2))
    rise = float(layer.get("rise", 0.35))
    near = float(layer.get("near", 3.0))
    kinds = int(layer.get("kinds", 40))
    count = max(1, int(round(float(layer.get("per_second", 200.0)) * n / sample_rate / kinds)))
    out = np.zeros((2, n), dtype=np.float64)
    for _ in range(kinds):
        hz = _log_between(rng, layer.get("hz", [900.0, 5200.0]))
        decay = _log_between(rng, layer.get("decay_ms", [1.5, 7.0])) / 1000.0
        size = max(16, int(decay * 6.0 * sample_rate))
        t = np.arange(size) / sample_rate
        tick = rng.standard_normal(size)
        band = [max(60.0, hz * 0.6), min(sample_rate * 0.45, hz * 1.6)]
        tick = _peak(signal.sosfilt(signal.butter(2, band, btype="bandpass", fs=sample_rate, output="sos"), tick))
        note = np.sin(2.0 * np.pi * hz * (t + rise * t * t / (decay * 12.0)))
        drop = (tick * (1.0 - ring) + note * ring) * np.exp(-t / decay) * np.minimum(1.0, t / 0.0004)
        at = rng.integers(0, n, size=count)
        loud = 0.05 + 0.95 * rng.random(count) ** near
        side = rng.uniform(0.0, 0.5 * np.pi, size=count)
        train = np.zeros((2, n))
        np.add.at(train[0], at, loud * np.cos(side))
        np.add.at(train[1], at, loud * np.sin(side))
        # What runs over the end comes in at the start.
        for ear in range(2):
            whole = signal.fftconvolve(train[ear], drop)
            out[ear] += whole[:n]
            out[ear][: size - 1] += whole[n:][: size - 1]
    return _peak(out)


def render_thunder(n: int, sample_rate: int, rng: np.random.Generator, layer: dict[str, Any]) -> np.ndarray:
    """``claps`` claps of a bolt that is ``far`` away: 0 is over you, with a
    tear and a blow at the start, and 1 is a low roll with no start."""
    far = float(np.clip(layer.get("far", 0.0), 0.0, 1.0))
    claps = int(layer.get("claps", 16))
    long = n / sample_rate
    out = np.zeros((2, n), dtype=np.float64)

    def add(at: float, length: float, dull: float, loud: float, attack: float) -> None:
        first, size = int(at * sample_rate), int(length * sample_rate)
        size = min(size, n - first)
        if size < 64:
            return
        t = np.arange(size) / sample_rate
        clap = signal.sosfilt(signal.butter(2, [28.0, dull], btype="bandpass", fs=sample_rate, output="sos"), rng.standard_normal(size))
        # Air is rough: a clap is a crowd of small ones.
        crowd = np.interp(t * 38.0, np.arange(int(length * 38.0) + 3), rng.uniform(0.25, 1.0, int(length * 38.0) + 3))
        clap = _peak(clap) * crowd * np.minimum(1.0, t / attack) * np.exp(-t / (length * 0.24))
        clap *= np.minimum(1.0, (size - np.arange(size)) / (0.05 * sample_rate))
        side = rng.uniform(0.15, 0.35) * np.pi
        # One ear hears it a little later than the other.
        late = int(rng.uniform(0.0, 0.0006) * sample_rate)
        out[0][first : first + size] += clap * loud * np.cos(side)
        out[1][first + late : first + size] += clap[: size - late] * loud * np.sin(side)

    if far < 0.5:
        near = 1.0 - 2.0 * far
        # The tear: snaps that come faster and faster into the blow.
        for snap in range(14):
            at = 0.16 * (1.0 - (1.0 - snap / 14.0) ** 0.6)
            add(at, 0.035 + 0.05 * rng.random(), 6500.0, (0.16 + 0.4 * snap / 14.0) * near, 0.0006)
        add(0.16, 0.9, 1500.0, 1.0, 0.002)
        add(0.17, 1.6, 170.0, 1.1, 0.008)
    for clap in range(claps):
        part = (clap + rng.random()) / claps
        at = 0.2 * (1.0 - far) + part**1.25 * long * 0.62
        swell = np.sin(np.pi * min(1.0, 0.12 + part * 0.9)) if far >= 0.5 else (1.0 - part) ** 1.1
        dull = (900.0 - 620.0 * far) * (1.0 - 0.55 * part) + 70.0
        add(at, 0.7 + 1.5 * rng.random(), dull, (0.25 + 0.6 * rng.random()) * (0.15 + swell), 0.02 + 0.22 * far)
    tail = np.minimum(1.0, (n - np.arange(n)) / (0.22 * n))
    return _peak(out * tail * tail)


RENDERERS = {"drops": render_drops, "thunder": render_thunder}
