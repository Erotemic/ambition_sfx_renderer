"""Prepare common layer intervals and controls without native synthesis."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from typing import Any

from ambition_sfx_renderer.errors import SchemaError
from ambition_sfx_renderer.effects import is_core_effect
from ambition_sfx_renderer.schema import CueSpec
from ambition_sfx_renderer.safety import default_tone_safety_effects, resolved_final_peak_db

ALIASES = {
    "sample": "sample", "pyfxr": "pyfxr",
    **dict.fromkeys(("synth_tone", "procedural_tone", "oscillator"), "synth_tone"),
    **dict.fromkeys(("noise", "noise_burst", "foley_noise", "grain_noise"), "noise"),
    **dict.fromkeys(("dawdreamer_faust", "faust"), "faust"),
    **dict.fromkeys(("dawdreamer_plugin", "plugin", "vst", "vst3", "audio_unit", "au"), "plugin"),
    **dict.fromkeys(("pyo", "pyo_patch"), "pyo"),
    "soundfont": "soundfont",
}
REQUIREMENTS = {
    "faust": ("DawDreamer and Faust DSP compilation and control metadata",),
    "plugin": ("DawDreamer and plugin binary and control metadata",),
    "pyfxr": ("PyFXR",), "sample": ("sample decode and resampling",),
    "pyo": ("pyo offline patch implementation is unavailable",),
    "soundfont": ("FluidSynth executable and SoundFont file",),
}


def _finite(value: Any, field: str) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise SchemaError(f"{field} must be a number") from error
    if not math.isfinite(value):
        raise SchemaError(f"{field} must be finite")
    return value


def _frames(seconds: Any, rate: int, field: str) -> int:
    seconds = _finite(seconds, field)
    frames = round(seconds * rate)
    if frames < 1:
        raise SchemaError(f"{field} must span at least one sample")
    return frames


@dataclass(frozen=True)
class PreparedLayer:
    name: str
    kind: str
    start_frame: int
    source_frames: int | None
    retained_frames: int | None
    sample_rate: int
    channels: int
    seed: int | None
    envelope: dict[str, Any] | None
    gain_db: float | None
    gain: float | None
    pan: float | None
    effects: tuple[dict[str, Any], ...]
    parameters: dict[str, Any]
    requirements: tuple[str, ...]

    def source_context(self, context: dict[str, Any]) -> dict[str, Any]:
        return dict(
            context, sample_rate=self.sample_rate, channels=self.channels, seed=self.seed,
            source_frames=self.source_frames,
            duration_seconds=(None if self.source_frames is None
                              else self.source_frames / self.sample_rate),
        )


def prepare_layer(layer: dict[str, Any], context: dict[str, Any]) -> PreparedLayer:
    params = deepcopy(layer)
    name = str(params.pop("name", "layer"))
    kind = ALIASES.get(str(params.pop("kind", "")).lower())
    if kind is None:
        raise SchemaError(f"{name}: unknown source kind")
    rate = int(context["sample_rate"])
    channels = int(context["channels"])
    if rate < 1 or channels not in (1, 2):
        raise SchemaError(f"{name}: sample rate must be positive and channels must be 1 or 2")
    start = round(_finite(params.pop("start_ms", 0.0), f"{name}.start_ms") * rate / 1000)
    duration_ms = params.pop("duration_ms", None)
    duration_s = params.pop("duration_seconds", None)
    if duration_ms is not None and duration_s is not None:
        raise SchemaError(f"{name}: use one local duration unit")
    local = duration_s if duration_ms is None else _finite(duration_ms, f"{name}.duration_ms") / 1000
    retained = None if local is None else _frames(local, rate, f"{name}.duration")
    source_ms = params.pop("source_duration_ms", None)
    if source_ms is not None and (retained is None or kind in ("sample", "pyfxr", "pyo")):
        raise SchemaError(f"{name}: source_duration_ms requires a generated source and an output duration")
    source = None
    if kind not in ("sample", "pyfxr", "pyo"):
        if source_ms is not None:
            seconds = _finite(source_ms, f"{name}.source_duration_ms") / 1000
        else:
            seconds = local if local is not None else context["duration_seconds"]
        source = _frames(seconds, rate, f"{name}.source_duration")
    seed = params.pop("seed", context.get("seed"))
    envelope = params.pop("envelope", None)
    gain_db = params.pop("gain_db", None)
    gain = params.pop("gain", None)
    pan = params.pop("pan", None)
    for field, value in (("gain_db", gain_db), ("gain", gain), ("pan", pan)):
        if value is not None:
            _finite(value, f"{name}.{field}")
    effects = tuple(params.pop("effects", None) or ())
    return PreparedLayer(
        name=name, kind=kind, start_frame=start, source_frames=source,
        retained_frames=retained, sample_rate=rate, channels=channels,
        seed=None if seed is None else int(seed), envelope=envelope,
        gain_db=None if gain_db is None else float(gain_db),
        gain=None if gain is None else float(gain), pan=None if pan is None else float(pan),
        effects=effects, parameters=params, requirements=REQUIREMENTS.get(kind, ()),
    )


@dataclass(frozen=True)
class PreparedCue:
    spec: CueSpec
    render_frames: int
    playable_start_frame: int
    playable_frames: int
    layers: tuple[PreparedLayer, ...]
    final_peak_db: float
    final_safety: tuple[dict[str, Any], ...]
    requirements: tuple[str, ...]

    def inspect(self) -> dict[str, Any]:
        return {
            "id": self.spec.cue_id, "source": str(self.spec.path),
            "sample_rate": self.spec.sample_rate, "channels": self.spec.channels,
            "render_frames": self.render_frames,
            "playable_start_frame": self.playable_start_frame, "playable_frames": self.playable_frames,
            "layers": [dict(asdict(layer), output_operation="natural" if layer.retained_frames is None else "crop_or_pad")
                       for layer in self.layers],
            "postprocess": deepcopy(self.spec.postprocess), "final_safety": self.final_safety,
            "final_peak_db": self.final_peak_db, "loop": self.spec.loop,
            "requirements": self.requirements,
            "realization": "Source preparation does not verify native backends, files, or plugin controls.",
        }


def prepare_cue(spec: CueSpec) -> PreparedCue:
    context = dict(sample_rate=spec.sample_rate, channels=spec.channels,
                   duration_seconds=spec.render_seconds, seed=spec.seed)
    layers = tuple(prepare_layer(layer, context) for layer in spec.layers)
    loop = spec.loop
    safety = tuple(default_tone_safety_effects(spec))
    requirements = {item for layer in layers for item in layer.requirements}
    effects = [effect for layer in layers for effect in layer.effects]
    effects.extend(spec.postprocess)
    effects.extend(safety)
    if any(not is_core_effect(effect) for effect in effects):
        requirements.add("Pedalboard effect realization and plugin controls")
    return PreparedCue(
        spec=spec,
        render_frames=_frames(spec.render_seconds, spec.sample_rate, "cue render duration"),
        playable_start_frame=(0 if loop is None
                              else round(loop["preroll_ms"] * spec.sample_rate / 1000)),
        playable_frames=_frames(spec.duration_seconds, spec.sample_rate, "cue duration"),
        layers=layers, final_peak_db=resolved_final_peak_db(spec), final_safety=safety,
        requirements=tuple(sorted(requirements)),
    )
