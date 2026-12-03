"""Seeded stochastic modal synthesis for short Foley cues.

Each mode has an attack/decay envelope, exponential frequency trajectory,
and Gaussian spectral linewidth. The excitation is newly generated noise;
recipes contain no sample data or phase measurements. A sufficiently narrow
linewidth produces nearly coherent ringing, while a wide one produces rasp.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal


def _gaussian_baseband(
    n: int, sample_rate: int, bandwidth_hz: float, rng: np.random.Generator,
) -> np.ndarray:
    """Complex Gaussian noise of unit variance with a Gaussian power spectrum.

    Use a finite, energy-normalized FIR impulse response, with prehistory to
    avoid filter startup transients. The standard deviation in time follows
    from the desired *power* spectrum (not amplitude spectrum).
    """
    sigma = sample_rate / (np.sqrt(8.0) * np.pi * bandwidth_hz)
    radius = max(1, int(np.ceil(4.5 * sigma)))
    t = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (t / sigma) ** 2)
    kernel /= np.linalg.norm(kernel)
    excitation = rng.standard_normal(n + 2 * radius) + 1j * rng.standard_normal(n + 2 * radius)
    # Both real and imaginary quadratures have unit variance, so the real
    # part after modulation also has unit variance.
    return signal.fftconvolve(excitation, kernel, mode="valid")


def render_modal_components(
    n: int, sample_rate: int, rng: np.random.Generator, layer: dict[str, Any],
) -> np.ndarray:
    """Return each independent mode before the final mix normalization."""
    t = np.arange(n, dtype=np.float64) * (1000.0 / sample_rate)
    speed = float(layer.get("speed", 1.0))
    pitch = float(layer.get("pitch_scale", 1.0))
    if not np.isfinite([speed, pitch]).all() or speed <= 0 or pitch <= 0:
        raise ValueError("modal Foley speed and pitch_scale must be finite and positive")
    modes = layer.get("modes")
    if not isinstance(modes, list) or not modes:
        raise ValueError("modal Foley needs a nonempty list of modes")
    components = np.zeros((len(modes), n), dtype=np.float64)
    for i, mode in enumerate(modes):
        onset, attack, decay, start, end, sweep, width, power = (
            float(mode[k]) for k in (
                "onset_ms", "attack_ms", "decay_ms", "start_hz", "end_hz",
                "sweep_ms", "bandwidth_hz", "power",
            )
        )
        if (not np.isfinite([onset, attack, decay, start, end, sweep, width, power]).all()
                or min(attack, decay, start, end, sweep, width) <= 0 or power < 0):
            raise ValueError("modal Foley modes need finite values, positive times/frequencies, and nonnegative power")
        if power == 0:
            continue
        u = np.maximum(t * speed - onset, 0.0)
        env = -np.expm1(-u / attack) * np.exp(-u / decay)
        center = pitch * (end + (start - end) * np.exp(-u / sweep))
        # Avoid aliasing even on lower-rate game previews. Smoothly suppress
        # modes as the center approaches the usable Nyquist band.
        alias_guard = np.clip((sample_rate * 0.49 - center) / (sample_rate * 0.08), 0.0, 1.0)
        if not np.any(alias_guard * env):
            continue
        center = np.clip(center, 1.0, sample_rate * 0.49)
        bandwidth = np.clip(
            width * pitch, 2.0,
            max(2.0, min(sample_rate * 0.18, (sample_rate * 0.49 - center.max()) / 4.0)),
        )
        baseband = _gaussian_baseband(n, sample_rate, bandwidth, rng)
        phase = np.cumsum(center) * (2.0 * np.pi / sample_rate)
        carrier = (baseband * np.exp(1j * phase)).real
        # Normalize *only* the energy over the active envelope. This keeps
        # short noisy events from accidentally changing the fitted balance.
        weighted = carrier * env
        target_energy = np.dot(env, env)
        actual_energy = np.dot(weighted, weighted)
        if actual_energy > 1e-12:
            weighted *= np.sqrt(power * target_energy / actual_energy)
            components[i] = weighted * alias_guard
    # Band-limiting the sum also removes the broadest stochastic sidebands
    # that could otherwise fold on lower-rate renders. A short end taper is
    # applied here so the source is safe even without recipe postprocessing.
    if n:
        sos = signal.butter(6, 0.88, btype="lowpass", output="sos")
        components = signal.sosfilt(sos, components, axis=-1)
        components *= np.clip(t / 0.4, 0.0, 1.0)
        components *= np.clip((n * 1000.0 / sample_rate - t) / 24.0, 0.0, 1.0)
    return components


def render_modal_foley(
    n: int, sample_rate: int, rng: np.random.Generator, layer: dict[str, Any],
) -> np.ndarray:
    """Render and peak-normalize the procedural modal bank."""
    audio = render_modal_components(n, sample_rate, rng, layer).sum(axis=0)
    if n:
        points = layer.get("amplitude_curve")
        if points is not None:
            points = np.asarray(points, dtype=np.float64)
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
                    or not np.isfinite(points).all() or np.any(np.diff(points[:, 0]) <= 0)
                    or np.any(points[:, 1] < 0)):
                raise ValueError("amplitude_curve needs increasing millisecond times and nonnegative gains")
            t = np.arange(n, dtype=np.float64) * (1000.0 / sample_rate)
            audio *= np.interp(t, points[:, 0], points[:, 1])
        peak = np.max(np.abs(audio))
        if peak > 1e-12:
            audio /= peak
    return audio.astype(np.float32)
