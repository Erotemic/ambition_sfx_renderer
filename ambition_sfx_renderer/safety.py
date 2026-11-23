"""Resolve cue safety policy before synthesis."""

from typing import Any

from ambition_sfx_renderer.schema import CueSpec
from ambition_sfx_renderer.errors import SchemaError

DEFAULT_SAFETY_PROFILE = "game_sfx_v2"


def resolved_final_peak_db(spec: CueSpec) -> float:
    render = spec.raw.get("render", {})
    if str(render.get("safety_profile", "")).lower() == "game_sfx_fixed_v1":
        default = -8.0
    else:
        default = default_final_peak_db(spec.cue_id, spec.duration_seconds)
    return float(render.get("final_peak_db", default))


def default_final_peak_db(cue_id: str, duration_seconds: float) -> float:
    """Cue-family peak ceilings used by the default tone-safety pass."""
    cue = cue_id.lower()
    if ".loop" in cue or cue.endswith("_loop") or duration_seconds > 0.75:
        return -10.0
    if cue.startswith("ui."):
        return -10.0
    if "footstep" in cue or cue.endswith(".land") or "wall_slide" in cue:
        return -11.0
    if "death" in cue or "impact" in cue or "hit" in cue or "attack" in cue or "slash" in cue:
        return -6.0
    if "fireball" in cue or "projectile" in cue or "hazard" in cue:
        return -7.0
    if cue.startswith("player."):
        return -8.0
    return -8.0


def default_tone_safety_effects(spec: CueSpec) -> list[dict[str, Any]]:
    """Return automatic anti-harshness processing for a cue.

    Disable per cue with ``render.safety_profile: none``. Tune with
    ``render.final_peak_db``, ``render.safety_lowpass_hz``,
    ``render.deharsh_hz``, or ``render.deharsh_amount``.
    """
    render_spec = dict(spec.raw.get("render", {}) or {})
    profile = str(render_spec.get("safety_profile", DEFAULT_SAFETY_PROFILE)).lower()
    if profile not in {"game_sfx_v2", "game_sfx_fixed_v1", "none", "off", "false", "0"}:
        raise SchemaError(f"{spec.path}: unknown safety profile {profile!r}")
    if profile in {"none", "off", "false", "0"}:
        return []
    cue = "" if profile == "game_sfx_fixed_v1" else spec.cue_id.lower()
    dur = 0.0 if profile == "game_sfx_fixed_v1" else spec.duration_seconds
    if dur > 0.75 or ".loop" in cue or cue.endswith("_loop"):
        lowpass = 6200.0
        deharsh_amount = 0.24
    elif cue.startswith("ui."):
        lowpass = 7800.0
        deharsh_amount = 0.16
    elif "footstep" in cue or "stone" in cue or "metal" in cue:
        lowpass = 5200.0
        deharsh_amount = 0.22
    elif "blink" in cue or "energy" in cue:
        lowpass = 7600.0
        deharsh_amount = 0.25
    else:
        lowpass = 7000.0
        deharsh_amount = 0.20
    return [
        {
            "effect": "tone_safety",
            "profile": profile,
            "highpass_hz": float(render_spec.get("safety_highpass_hz", 28.0)),
            "lowpass_hz": float(render_spec.get("safety_lowpass_hz", lowpass)),
            "deharsh_hz": float(render_spec.get("deharsh_hz", 3200.0)),
            "deharsh_amount": float(render_spec.get("deharsh_amount", deharsh_amount)),
            "deharsh_q": float(render_spec.get("deharsh_q", 0.9)),
            "drive": float(render_spec.get("safety_drive", 1.06)),
            "clip_mix": float(render_spec.get("safety_clip_mix", 0.55)),
            "target_peak_db": resolved_final_peak_db(spec),
            "only_if_louder": bool(render_spec.get("only_if_louder", True)),
            "fade_out_ms": float(render_spec.get("safety_fade_out_ms", 2.0)),
        }
    ]
