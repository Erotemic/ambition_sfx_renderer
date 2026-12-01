"""A car and its audience: engines, tyres, crashes and crowds, each from its
structure.

Noise modes `engine`, `tire_squeal`, `crash`, `applause` and
`crowd_voices`. Each was shaped by measuring reference recordings with the
game repo's `scripts/measure/sfx_reference_measure.py` (Jon's set,
`untracked/reference-sounds/new-car-boss`, 2026-12-01; credited in
`docs/references.md`). No data from a recording is in a recipe: what the
measurements taught is the STRUCTURE each mode renders, and a recipe is a
few named numbers. What they measured:

- An engine is a pulse train at its firing rate (rpm / 60 x cylinders / 2):
  60-110 Hz at idle, 150-190 Hz revved, its harmonics carrying 60-90% of
  the energy. At idle nearly all of it is under 400 Hz; under load the
  spectrum opens up to 1.5-2 kHz. Cylinders that do not fire alike give it
  a lope (energy at a fraction of the firing rate).
- A tyre squeal is a CLUSTER of narrow tones, 550-800 Hz and a few tens of
  Hz apart, each wandering on its own (stick-slip), with a second band near
  twice that (1.3-1.5 kHz). It is barely harmonic (a harmonic share of
  0.1-0.4): many voices, not one. A brake squeal is the same with one or two
  voices near 430 Hz, more tonal.
- A car crash holds near its peak for 0.5-0.7 s (a dense crunch, its energy
  spread over 120 Hz-4 kHz, most of it 120-1500 Hz), and then falls 20 dB
  over about half a second of debris. It does not ring: a ring is a tink.
- Applause is many short claps, 1-4 kHz (90% of its energy 400 Hz-4 kHz),
  so dense that it is a texture with a ragged level.
- A crowd's "aww" is many voices on one vowel, falling, 90% of it 400 Hz to
  1.5 kHz, rising over 0.6 s and dying over 1.5 s.

Curves are `[[fraction, value], ...]` over the layer.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal


def _curve(n: int, points, default: float = 1.0) -> np.ndarray:
    if not points:
        return np.full(n, default)
    xs, ys = zip(*sorted((float(a), float(b)) for a, b in points))
    return np.interp(np.linspace(0.0, 1.0, n, endpoint=False), xs, ys)


def _walk(rng: np.random.Generator, n: int, rate_hz: float, sr: int) -> np.ndarray:
    """A smooth random walk, unit RMS, that turns about `rate_hz` times a second."""
    k = max(4, int(n * rate_hz / sr) + 4)
    pts = rng.standard_normal(k)
    x = signal.resample(pts, n) if n > 8 else np.zeros(n)
    rms = float(np.sqrt(np.mean(x * x))) or 1.0
    return x / rms


def _band(audio: np.ndarray, sr: int, lo: float, hi: float, order: int = 2) -> np.ndarray:
    lo = max(20.0, lo)
    hi = min(0.45 * sr, hi)
    if hi <= lo * 1.05:
        hi = lo * 1.05
    sos = signal.butter(order, [lo / (0.5 * sr), hi / (0.5 * sr)], btype="band", output="sos")
    return signal.sosfilt(sos, audio)


def _resonate(audio: np.ndarray, sr: int, hz: float, q: float) -> np.ndarray:
    b, a = signal.iirpeak(min(hz, 0.45 * sr) / (0.5 * sr), q)
    return signal.lfilter(b, a, audio)


def _normal(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    return (audio / peak if peak > 1e-9 else audio).astype(np.float32)


# ── An engine ────────────────────────────────────────────────────────────────
#
#     mode: engine
#     engine:
#       rpm: [[0, 800], [0.4, 4200], [1, 1600]]   # over the layer
#       throttle: [[0, 0.2], [0.4, 1], [1, 0.3]]  # 0 coasting .. 1 full load
#       cylinders: 8
#       lope: 0.35          # how unalike the cylinders fire (a V8 burble)
#       rasp: 0.25          # combustion noise riding each firing
#       pipe_hz: 110        # the exhaust's body resonance
#       growl: 0.6          # drive into the exhaust's saturation
#       bright_hz: 1800     # how far load opens the spectrum


def render_engine(n: int, sr: int, layer: dict[str, Any]) -> np.ndarray:
    e = dict(layer.get("engine") or {})
    rng = np.random.default_rng(int(layer.get("seed", 0)))
    rpm = _curve(n, e.get("rpm"), 900.0)
    throttle = np.clip(_curve(n, e.get("throttle"), 0.5), 0.0, 1.0)
    cylinders = max(1, int(e.get("cylinders", 8)))
    fire_hz = rpm / 60.0 * cylinders / 2.0
    # A little unsteadiness in the firing rate: a real engine never holds.
    fire_hz = fire_hz * (1.0 + 0.012 * _walk(rng, n, 9.0, sr))
    phase = np.cumsum(fire_hz) / sr
    events = np.nonzero(np.diff(np.floor(phase)) > 0)[0] + 1
    lope = float(e.get("lope", 0.3))
    pattern = 1.0 + lope * rng.uniform(-1.0, 1.0, cylinders)
    excite = np.zeros(n)
    for i, at in enumerate(events):
        jitter = 1.0 + 0.15 * rng.standard_normal()
        excite[at] += pattern[i % cylinders] * jitter * (0.35 + 0.65 * throttle[at])
    # Each firing is an exhaust pulse: a sharp push and a short decaying
    # puff, sharper under load.
    pulse_ms = 3.5
    m = max(8, int(pulse_ms * 0.001 * sr))
    t = np.arange(m) / sr
    kernel = np.exp(-t / (pulse_ms * 0.0004)) - 0.55 * np.exp(-t / (pulse_ms * 0.0011))
    pulses = signal.fftconvolve(excite, kernel)[:n]
    # Combustion noise rides each pulse.
    rasp = float(e.get("rasp", 0.25))
    smear = signal.fftconvolve(excite, np.exp(-np.arange(int(0.006 * sr)) / (0.0018 * sr)))[:n]
    noise = _band(rng.standard_normal(n), sr, 300.0, 5000.0) * smear * rasp
    raw = pulses + noise
    # The exhaust: a body resonance, the pipe's next modes and a brightness
    # that load opens.
    pipe = float(e.get("pipe_hz", 110.0))
    body = _resonate(raw, sr, pipe, 1.4) * 1.0 + _resonate(raw, sr, pipe * 2.9, 2.5) * 0.45 + _resonate(raw, sr, pipe * 7.3, 3.0) * 0.18
    bright_hz = float(e.get("bright_hz", 1800.0))
    open_part = _band(raw, sr, 250.0, bright_hz, 2) * throttle * 0.6
    out = body + open_part
    out = out / (np.max(np.abs(out)) + 1e-9)
    growl = float(e.get("growl", 0.6))
    if growl > 0:
        drive = 1.0 + 4.0 * growl * (0.4 + 0.6 * throttle)
        out = np.tanh(out * drive) / np.tanh(drive)
    # Loudness follows load and revs.
    level = (0.45 + 0.55 * throttle) * np.sqrt(np.clip(rpm / max(1.0, float(np.max(rpm))), 0.15, 1.0))
    return _normal(out * level)


# ── A tyre squeal ────────────────────────────────────────────────────────────
#
#     mode: tire_squeal
#     squeal:
#       centre_hz: 680       # the middle of the cluster
#       spread_hz: 160       # how wide the cluster is
#       voices: 5
#       pitch: [[0, 1.0], [1, 0.9]]   # the cluster's pitch over the layer
#       wander_cents: 70     # each voice's slow wander
#       chatter_cents: 25    # its fast stick-slip jitter
#       flutter: 0.6         # each voice's amplitude flutter, 0..1
#       second_db: -8        # the band at twice the pitch
#       grit_db: -16         # rubber noise around the cluster


def render_tire_squeal(n: int, sr: int, layer: dict[str, Any]) -> np.ndarray:
    s = dict(layer.get("squeal") or {})
    rng = np.random.default_rng(int(layer.get("seed", 0)))
    centre = float(s.get("centre_hz", 680.0))
    spread = float(s.get("spread_hz", 160.0))
    voices = max(1, int(s.get("voices", 5)))
    pitch = _curve(n, s.get("pitch"), 1.0)
    wander = float(s.get("wander_cents", 70.0))
    chatter = float(s.get("chatter_cents", 25.0))
    flutter = float(s.get("flutter", 0.6))
    second = 10.0 ** (float(s.get("second_db", -8.0)) / 20.0)
    out = np.zeros(n)
    loud = np.zeros(n)
    for v in range(voices):
        base = centre + (rng.uniform(-0.5, 0.5) * spread if voices > 1 else 0.0)
        cents = wander * _walk(rng, n, 3.0 + 3.0 * rng.random(), sr) + chatter * _walk(rng, n, 35.0 + 20.0 * rng.random(), sr)
        f = base * pitch * np.power(2.0, cents / 1200.0)
        ph = 2.0 * np.pi * np.cumsum(f) / sr + rng.uniform(0, 2 * np.pi)
        amp = np.clip(1.0 + flutter * _walk(rng, n, 12.0 + 10.0 * rng.random(), sr) * 0.6, 0.0, None)
        amp *= 0.6 + 0.4 * rng.random()
        out += amp * (np.sin(ph) + second * np.sin(2.0 * ph + 0.7) + 0.35 * second * np.sin(3.0 * ph + 1.9))
        loud += amp
    grit = 10.0 ** (float(s.get("grit_db", -16.0)) / 20.0)
    rubber = _band(rng.standard_normal(n), sr, centre * 0.6, centre * 3.6, 2)
    rubber = rubber / (np.max(np.abs(rubber)) + 1e-9) * (loud / voices)
    out = out / voices + grit * rubber * 2.0
    return _normal(out)


# ── A crash ──────────────────────────────────────────────────────────────────
#
#     mode: crash
#     crash:
#       crunch_s: 0.55       # the dense part
#       density: 70          # impacts a second at its start
#       body_hz: 70          # the thump of the mass
#       body_db: -2
#       metal_lo_hz: 300     # where the buckling sheet metal sounds
#       metal_hi_hz: 2400
#       ring_ms: 35          # how long a bent panel rings (short: no tink)
#       debris_s: 0.9        # parts falling after
#       debris_density: 18
#       debris_gain: 0.7


def render_crash(n: int, sr: int, layer: dict[str, Any]) -> np.ndarray:
    c = dict(layer.get("crash") or {})
    rng = np.random.default_rng(int(layer.get("seed", 0)))
    crunch_s = float(c.get("crunch_s", 0.55))
    density = float(c.get("density", 70.0))
    lo = float(c.get("metal_lo_hz", 300.0))
    hi = float(c.get("metal_hi_hz", 2400.0))
    ring_ms = float(c.get("ring_ms", 35.0))
    out = np.zeros(n)
    total_s = n / sr

    def impact(at: int, gain: float, length_ms: float, brightness: float) -> None:
        m = int(length_ms * 0.001 * sr)
        if at >= n or m < 8:
            return
        m = min(m, n - at)
        t = np.arange(m) / sr
        burst = rng.standard_normal(m) * np.exp(-t / (length_ms * 0.0004))
        centre = np.exp(rng.uniform(np.log(lo), np.log(hi))) * brightness
        piece = _band(burst, sr, centre / 1.8, centre * 1.8, 2)
        # A bent panel rings, briefly, at two or three inharmonic modes.
        for _ in range(rng.integers(2, 4)):
            f = np.exp(rng.uniform(np.log(lo), np.log(hi * 0.8)))
            piece += 0.25 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3)) * np.exp(-t / (ring_ms * 0.001 * rng.uniform(0.5, 1.2)))
        out[at:at + m] += gain * piece / (np.max(np.abs(piece)) + 1e-9)

    # The crunch: a dense, thinning train of impacts that stays near its peak.
    t = 0.0
    while t < crunch_s:
        rate = density * (1.0 - 0.55 * t / crunch_s)
        t += rng.exponential(1.0 / max(rate, 1.0))
        if t >= crunch_s:
            break
        impact(int(t * sr), rng.uniform(0.5, 1.0) * (1.0 - 0.35 * t / crunch_s), rng.uniform(15, 70), rng.uniform(0.7, 1.3))
    # The mass: a low thump at the start and a second as it settles.
    body_hz = float(c.get("body_hz", 70.0))
    body_gain = 10.0 ** (float(c.get("body_db", -2.0)) / 20.0)
    tt = np.arange(n) / sr
    for at_s, g in ((0.0, 1.0), (crunch_s * 0.45, 0.5)):
        k = tt - at_s
        env = np.where(k >= 0, np.exp(-np.clip(k, 0, None) / 0.16), 0.0)
        out += body_gain * g * env * np.sin(2 * np.pi * body_hz * np.clip(k, 0, None) * (1.0 - 0.25 * np.clip(k, 0, 1)))
        thump = _band(rng.standard_normal(n), sr, 40.0, 400.0, 2) * env
        out += body_gain * g * 0.8 * thump / (np.max(np.abs(thump)) + 1e-9)
    # The debris: sparse, smaller, falling off.
    debris_s = float(c.get("debris_s", 0.9))
    t = crunch_s * 0.8
    d = float(c.get("debris_density", 18.0))
    while t < min(total_s, crunch_s + debris_s):
        frac = min(1.0, (t - crunch_s * 0.8) / max(debris_s, 1e-3))
        t += rng.exponential(1.0 / max(d * (1.0 - 0.7 * frac), 1.0))
        impact(int(t * sr), float(c.get("debris_gain", 0.7)) * (1.0 - frac) ** 1.2 * rng.uniform(0.3, 1.0), rng.uniform(10, 40), rng.uniform(0.9, 1.5))
    return _normal(out)


# ── Applause ─────────────────────────────────────────────────────────────────
#
#     mode: applause
#     applause:
#       claps: [[0, 20], [0.15, 160], [0.8, 140], [1, 10]]   # claps a second
#       clap_lo_hz: 900      # the band a clap's centre is drawn from
#       clap_hi_hz: 2600
#       bed_db: -14          # the room's wash of the many claps


def render_applause(n: int, sr: int, layer: dict[str, Any]) -> np.ndarray:
    a = dict(layer.get("applause") or {})
    rng = np.random.default_rng(int(layer.get("seed", 0)))
    rate = _curve(n, a.get("claps"), 120.0)
    lo = float(a.get("clap_lo_hz", 900.0))
    hi = float(a.get("clap_hi_hz", 2600.0))
    out = np.zeros(n)
    i = 0
    while i < n:
        i += int(rng.exponential(sr / max(float(rate[min(i, n - 1)]), 1.0))) + 1
        if i >= n:
            break
        m = min(int(rng.uniform(6, 16) * 0.001 * sr), n - i)
        if m < 8:
            continue
        t = np.arange(m) / sr
        burst = rng.standard_normal(m) * np.exp(-t / rng.uniform(0.0015, 0.004))
        centre = np.exp(rng.uniform(np.log(lo), np.log(hi)))
        clap = _band(burst, sr, centre / 1.6, centre * 1.6, 2)
        out[i:i + m] += rng.uniform(0.3, 1.0) * clap / (np.max(np.abs(clap)) + 1e-9)
    bed_gain = 10.0 ** (float(a.get("bed_db", -14.0)) / 20.0)
    bed = _band(rng.standard_normal(n), sr, lo * 0.6, hi * 1.5, 2)
    bed = bed / (np.max(np.abs(bed)) + 1e-9) * (rate / max(float(np.max(rate)), 1.0))
    return _normal(out + bed_gain * bed * np.max(np.abs(out)))


# ── Crowd voices ─────────────────────────────────────────────────────────────
#
#     mode: crowd_voices
#     crowd:
#       voices: 24
#       f0_lo_hz: 105        # the lowest voice ...
#       f0_hi_hz: 290        # ... and the highest
#       contour: [[0, 0], [0.3, 1.0], [1, -4]]   # semitones over the layer
#       vowel: [[650, 90], [1080, 110], [2650, 160]]   # formant, bandwidth
#       vowel_end: [[560, 90], [900, 110], [2500, 160]]  # optional: it closes
#       spread_s: 0.18       # how unalike the voices start
#       vibrato_cents: 18
#       breath: 0.12


def render_crowd_voices(n: int, sr: int, layer: dict[str, Any]) -> np.ndarray:
    c = dict(layer.get("crowd") or {})
    rng = np.random.default_rng(int(layer.get("seed", 0)))
    voices = max(1, int(c.get("voices", 24)))
    lo = float(c.get("f0_lo_hz", 105.0))
    hi = float(c.get("f0_hi_hz", 290.0))
    contour = _curve(n, c.get("contour"), 0.0)
    vowel = [tuple(map(float, v)) for v in c.get("vowel", [[650, 90], [1080, 110], [2650, 160]])]
    vowel_end = [tuple(map(float, v)) for v in c.get("vowel_end", vowel)]
    spread = float(c.get("spread_s", 0.18))
    vib = float(c.get("vibrato_cents", 18.0))
    breath = float(c.get("breath", 0.12))
    close = np.linspace(0.0, 1.0, n)
    out = np.zeros(n)
    for _ in range(voices):
        f0 = np.exp(rng.uniform(np.log(lo), np.log(hi)))
        delay = int(abs(rng.normal(0, spread)) * sr)
        stretch = rng.uniform(0.85, 1.1)
        idx = np.clip(((np.arange(n) - delay) / stretch).astype(int), 0, n - 1)
        cents = contour[idx] * 100.0 + vib * _walk(rng, n, rng.uniform(4.5, 6.5), sr) * 0.7 + 6.0 * _walk(rng, n, 25.0, sr)
        f = f0 * np.power(2.0, cents / 1200.0)
        ph = 2.0 * np.pi * np.cumsum(f) / sr
        voice = np.zeros(n)
        for k in range(1, int(4000 / f0) + 1):
            fk = k * f
            shape = 0.02
            for (fa, ba), (fb, bb) in zip(vowel, vowel_end):
                centre = fa + (fb - fa) * close
                bw = ba + (bb - ba) * close
                shape = shape + 1.0 / (1.0 + np.square((fk - centre) / (0.5 * bw)))
            voice += shape * 10.0 ** (-12.0 * np.log2(k) / 20.0) * np.sin(k * ph + rng.uniform(0, 6.3))
        on = np.clip((np.arange(n) - delay) / (0.06 * sr), 0.0, 1.0)
        voice *= on * rng.uniform(0.5, 1.0)
        out += voice / (np.max(np.abs(voice)) + 1e-9)
    air = _band(rng.standard_normal(n), sr, 500.0, 3000.0, 2)
    out = out / voices + breath * air / (np.max(np.abs(air)) + 1e-9)
    return _normal(out)


RENDERERS = {
    "engine": render_engine,
    "tire_squeal": render_tire_squeal,
    "crash": render_crash,
    "applause": render_applause,
    "crowd_voices": render_crowd_voices,
}
