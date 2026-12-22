"""Layer dispatch and common layer processing."""

from __future__ import annotations

from typing import Any

import numpy as np

from ambition_sfx_renderer.audio import apply_envelope, apply_gain, apply_pan, fit_length, stereoize
from ambition_sfx_renderer.effects import apply_effects
from ambition_sfx_renderer.prepared import PreparedLayer


def render_layer_source(prepared: PreparedLayer, context: dict[str, Any]) -> np.ndarray:
    kind = prepared.kind
    layer = prepared.parameters
    context = prepared.source_context(context)
    if kind == "sample":
        from ambition_sfx_renderer.backends.sample_backend import render_sample_layer

        return render_sample_layer(layer, context)
    if kind == "pyfxr":
        from ambition_sfx_renderer.backends.pyfxr_backend import render_pyfxr_layer

        return render_pyfxr_layer(layer, context)
    if kind == "synth_tone":
        from ambition_sfx_renderer.backends.synth_backend import render_synth_layer

        return render_synth_layer(layer, context)
    if kind == "noise":
        from ambition_sfx_renderer.backends.noise_backend import render_noise_layer

        return render_noise_layer(layer, context)
    if kind == "soundfont":
        from ambition_sfx_renderer.backends.soundfont_backend import render_soundfont_layer

        return render_soundfont_layer(layer, context)
    if kind == "faust":
        from ambition_sfx_renderer_gpl.dawdreamer_backend import render_faust_layer

        return render_faust_layer(layer, context)
    if kind == "plugin":
        from ambition_sfx_renderer_gpl.dawdreamer_backend import render_plugin_layer

        return render_plugin_layer(layer, context)
    if kind == "pyo":
        from ambition_sfx_renderer_gpl.pyo_backend import render_pyo_patch_layer

        return render_pyo_patch_layer(layer, context)
    raise NotImplementedError(
        f"Layer kind {kind!r} is not implemented. TODO: add a backend module and dispatch here."
    )


def render_layer(layer: PreparedLayer, context: dict[str, Any]) -> np.ndarray:
    audio = render_layer_source(layer, context)
    if layer.retained_frames is not None:
        audio = fit_length(audio, layer.retained_frames)
    audio = stereoize(audio, channels=layer.channels)
    audio = apply_envelope(audio, layer.sample_rate, layer.envelope)
    audio = apply_gain(audio, gain_db=layer.gain_db, gain=layer.gain)
    audio = apply_pan(audio, pan=layer.pan, channels=layer.channels)
    if layer.effects:
        audio = apply_effects(audio, layer.sample_rate, list(layer.effects), context)
    return audio.astype(np.float32)
