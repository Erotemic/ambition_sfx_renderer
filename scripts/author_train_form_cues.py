"""Write the cues of a locomotive that stands up, folds, walks and flies.

The shape of the change is that of a reference (docs/references.md, "A machine
that changes its form"): a rumble under all of it, one fall of pitch as the locks
open, then a buzzing metal tone that jumps to a new pitch each tenth of a second,
and an end that is cut. The beats are those of the drawing: `BEATS` are the times,
in the 3.2 s of the change, of what is seen to land.

    uv run python scripts/author_train_form_cues.py
"""
from __future__ import annotations

from pathlib import Path

import yaml

ACTIVE = Path(__file__).resolve().parents[1] / "sounds" / "active"
#: The pitches of the reference's tone, one for each step (Hz).
STEPS = (760, 860, 860, 660, 1010, 830, 800, 1010, 930, 1080, 1040, 1040)
STEP_MS = 100
#: The second partial of the tone, over its first.
OVER = 2.46


def envelope(attack, hold, release):
    return {"attack_ms": attack, "hold_ms": hold, "release_ms": release}


def noise(name, start, long, gain, seed, colour, env, *effects, mode="burst", **more):
    return {"name": name, "kind": "noise_burst", "mode": mode, "seed": seed, "color": colour, "gain_db": gain,
            "start_ms": start, "duration_ms": long, "envelope": envelope(*env), "effects": list(effects), **more}


def tone(name, start, long, gain, hz, env, waveform="sine", effects=(), **more):
    a, b = hz if isinstance(hz, tuple) else (hz, hz)
    return {"name": name, "kind": "synth_tone", "waveform": waveform, "frequency_hz": {"start": a, "end": b, "curve": "exp"},
            "gain_db": gain, "start_ms": start, "duration_ms": long, "envelope": envelope(*env),
            **({"effects": list(effects)} if effects else {}), **more}


def band(hz, q):
    return {"effect": "bandpass", "center_hz": hz, "q": q}


def step(n, start, hz, gain, seed):
    """One step of the ratchet: a buzz on two partials, and a rasp of plate."""
    buzz = {"rate_hz": 105, "depth": 0.55}
    return [
        tone(f"tone_{n}", start, 92, gain, (hz * 1.02, hz * .985), (3, 66, 23), "square", [band(hz, 1.6)], tremolo=buzz, stereo_spread_cents=9.0),
        tone(f"over_{n}", start + 3, 86, gain - 7, (hz * OVER, hz * OVER * .98), (4, 58, 24), "triangle", tremolo=buzz, stereo_spread_cents=12.0),
        noise(f"rasp_{n}", start - 4, 104, gain - 1, seed + n, "white", (1, 22, 80), band(3300 + 260 * (n % 4), .7)),
    ]


def clank(name, at, seed, gain=0., ring=(212., 545., 1130., 1840.)):
    """Iron comes down on iron: a low blow, a click, and a short ring that is not a bell."""
    return [
        tone(f"{name}_blow", at, 210, gain - 11, (96, 44), (2, 12, 190)),
        noise(f"{name}_click", at - 2, 46, gain - 7, seed, "white", (1, 5, 40), band(2300, .5)),
        *(tone(f"{name}_ring_{n}", at + 1, 190 - 30 * n, gain - 20 - 3 * n, (hz, hz * .992), (1, 6, 175 - 30 * n)) for n, hz in enumerate(ring)),
    ]


def bed(long, seed, gain=-2):
    return [
        noise("rumble", 0, long, gain, seed, "brown", (50, long - 170, 110), band(118, .5), {"effect": "lowpass", "cutoff_hz": 320}),
        noise("works", 60, long - 120, gain - 15, seed + 1, "pink", (300, long - 720, 280), band(1900, .35)),
    ]


def swoop(at, down, gain, seed):
    """The locks let go: the pitch falls. Closing, it goes up."""
    fall = (2050, 520) if down else (540, 1900)
    return [
        tone("swoop", at, 210, gain, fall, (8, 120, 82), "sawtooth", [{"effect": "lowpass", "cutoff_hz": 4200}],
             tremolo={"rate_hz": 118, "depth": 0.45}, stereo_spread_cents=10.0),
        noise("swoop_air", at - 6, 230, gain - 5, seed, "white", (6, 70, 150), band(1500, .5)),
    ]


def steam(name, at, long, gain, seed):
    return noise(name, at, long, gain, seed, "white", (24, long * .25, long * .72), band(3400, .4), {"effect": "highpass", "cutoff_hz": 900})


def cue(name, long, seed, layers, peak, notes, *, low=9000, room=.05, out=60):
    return {
        "schema": "ambition.sfxir.v1", "id": f"world.train.{name}", "duration_ms": long,
        "render": {"sample_rate": 48000, "channels": 2, "seed": seed, "buffer_size": 128, "safety_profile": "none"},
        "layers": layers,
        "postprocess": [
            {"effect": "highpass", "cutoff_hz": 34}, {"effect": "lowpass", "cutoff_hz": low},
            *([{"effect": "reverb", "room_size": .28, "damping": .6, "wet_level": room, "dry_level": .95, "width": .8}] if room else []),
            {"effect": "soft_clip", "drive": .25},
            {"effect": "fade_edges", "in_ms": .5, "out_ms": out}, {"effect": "normalize_peak", "target_db": peak}],
        "notes": notes,
    }


def stand():
    # Its feet take the weight at 1.50 s, the arms lock at 1.92, the brim opens at
    # 2.55, the crown goes up at 2.72 and 2.90, and the hat drops at 3.08.
    layers = bed(3200, 7510) + swoop(60, True, -11, 7512)
    for n, hz in enumerate(STEPS):
        layers += step(n, 300 + n * STEP_MS, hz, -14 + min(n, 6) * .5, 7520)
    layers += clank("feet", 1500, 7540, 1.)
    for n, hz in enumerate((720, 1040, 880)):
        layers += step(20 + n, 1620 + n * STEP_MS, hz, -13, 7520)
    layers += clank("arms", 1925, 7541, -5., (318., 860., 1710., 2600.)) + [steam("sigh", 1980, 460, -21, 7543)]
    # The hat: a quick catch, two pitches up, and it drops on.
    for n, hz in enumerate((1180, 1180, 1330)):
        layers += [part for part in step(30 + n, 2460 + n * 62, hz, -17, 7520)]
    for n, hz in enumerate((1290, 1640)):
        layers += step(40 + n, 2715 + n * 170, hz, -14, 7520)
    layers += clank("hat", 3075, 7544, -6., (420., 1010., 2150., 3300.))
    return cue("stand", 3420, 7500, layers, -7,
               "A locomotive stands up. After a reference: a rumble, one falling swoop, then a buzzing metal tone "
               "that jumps to a new pitch each tenth of a second. The heavy blows are its feet, its arms and its hat.")


def fold():
    # The other way round: the hat first, the feet leave at 1.70 s, the wheels are
    # on the rail at 2.90, and the locks close at 3.08.
    layers = bed(3200, 7610)
    for n, hz in enumerate((1640, 1290, 1180)):
        layers += step(40 + n, 130 + n * 150, hz, -15, 7620)
    layers += clank("hat", 640, 7644, -9., (420., 1010., 2150., 3300.))
    for n, hz in enumerate(reversed(STEPS)):
        layers += step(n, 1040 + n * STEP_MS, hz * (1. - .014 * n), -13 - max(0, n - 7) * .4, 7620)
    layers += clank("arms", 1700, 7641, -6., (318., 860., 1710., 2600.)) + swoop(2420, False, -13, 7612)
    layers += clank("wheels", 2900, 7640, 1.) + clank("locks", 3085, 7645, -4., (262., 705., 1480., 2350.)) + [steam("sigh", 3110, 520, -17, 7643)]
    return cue("fold", 3700, 7600, layers, -7,
               "A locomotive folds again: the steps of world.train.stand from the last to the first, a swoop up, two "
               "blows of iron on the rail, and steam.")


def footstep():
    layers = clank("foot", 6, 7701, 6., (168., 402., 905., 1520.)) + [
        tone("ground", 4, 300, -4, (62, 34), (4, 30, 260)),
        noise("grit", 14, 150, -17, 7702, "pink", (3, 20, 125), band(900, .5)), steam("knee", 120, 200, -27, 7703)]
    return cue("step", 420, 7700, layers, -10, "One step of a locomotive on its feet: ninety tons on a wooden viaduct.", low=5200, room=.07, out=80)


def jets():
    # The game plays one each 0.4 s at the feet. Each comes in as the last one goes,
    # so there is no beat in the roar.
    env = (400, 1, 399)
    layers = [noise("roar", 0, 800, -4, 7801, "brown", env, band(230, .4)),
              noise("tear", 0, 800, -13, 7802, "pink", env, band(1150, .45)),
              noise("hiss", 0, 800, -22, 7803, "white", env, band(4200, .5))]
    return cue("jets", 800, 7800, layers, -11, "The jets in a locomotive's shoes, one grain. It is played over the last one, so it is a steady roar.",
               low=7000, room=0., out=5)


if __name__ == "__main__":
    for made in (stand(), fold(), footstep(), jets()):
        path = ACTIVE / f"{made['id']}.sfx.yaml"
        path.write_text(yaml.safe_dump(made, sort_keys=False, width=120))
        print(path.name, len(made["layers"]), "layers")
