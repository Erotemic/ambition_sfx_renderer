# Ambition SFX Renderer

Standalone, data-driven offline sound-effect renderer for short game cues such as
player.jump, player.dash, projectile.fireball.impact, ui.menu.accept, and other namespaced game cues.

This repository is meant to live as its own repo or as a git submodule at:

```text
tools/ambition_sfx_renderer/
```

It intentionally does **not** hook into the Rust game runtime. It renders YAML
recipes into local `output/<cue>/` folders.

## Design goals

- No `src/` layout; package directories live at the repo root.
- YAML recipes define sound cues.
- Heavyweight/high-quality offline Python backends are allowed.
- Runtime-game integration is out of scope for this repo.
- No custom low-quality fallback synth unless it is genuinely useful later.
- Missing/nonessential backends should fail loudly with helpful TODO errors.

## Package split

```text
ambition_sfx_renderer/       # core orchestration, schema, mixing, CLI
ambition_sfx_renderer_gpl/   # GPL/LGPL-heavy backend integrations
sounds/                      # YAML cue recipes
patches/                     # Faust / plugin patch source files
output/                      # generated files, ignored by git
```

The split is deliberately simple: the command-line interface feels like one
tool, but the heavyweight backend integrations are isolated in a clearly named
module.

## Install

Using `uv`:

```bash
cd tools/ambition_sfx_renderer
uv python install 3.11
uv venv --python 3.11
uv pip install -e .
```

The default development interpreter is Python 3.11 (`.python-version` and `setup.sh`).
DawDreamer currently supports Python 3.8+ with published classifiers through 3.12,
so avoiding whatever newest system Python you have installed is intentional.
Override with `PYTHON_VERSION=3.12 ./setup.sh` if you want to try 3.12.


Then render one cue:

```bash
uv run python -m ambition_sfx_renderer render player.dash
```

Render everything under `sounds/active/` in parallel. This is the main batch command:

```bash
uv run python -m ambition_sfx_renderer render-all --jobs auto
```

`render-all` skips cues whose manifest hash is current. Use `--force` after editing DSP patches, samples, Python backend code, or when you simply want to regenerate every file:

```bash
uv run python -m ambition_sfx_renderer render-all --jobs auto --force
```

Use `--jobs 1` to debug one cue at a time or `--fail-fast` to stop after the first failure.

Or use the console script after installing:

```bash
ambition-sfx-renderer render player.dash
ambition-sfx-renderer render-all --jobs auto --force
ambition-sfx-renderer audit output
```

## Source preparation

Inspect a cue without native synthesis:

```bash
uv run python -m ambition_sfx_renderer inspect dialogue.quest.flag_set
```

The JSON result reports the render timeline, playable loop window, layer
placement, source/control frames, retained output frames, ordered effects,
and backend requirements. Source preparation does not verify native plugin
controls or decoded files. Rendering uses the same prepared layer values.

A layer's `duration_ms` or `duration_seconds` sets its local source/control
span and output length. Use one duration unit. To crop a longer generated
source, set `source_duration_ms` and the retained `duration_ms` explicitly.
The common crop precedes the envelope, gain, pan, and ordered effects.
Sample and PyFXR sources retain their natural source length unless an output
length is specified. Loop `start_ms` remains relative to the whole render,
including preroll.

`render.safety_profile: game_sfx_fixed_v1` uses fixed numeric defaults and
existing numeric overrides. A cue rename does not change this policy.
`dialogue.quest.flag_set` and `enemy.slime.alert` use this profile with their
previous safety values. Other recipes retain `game_sfx_v2` or `none`.
Faust automation now reaches its endpoint at the local layer end. This is
a sound correction; it does not preserve the old parent-span crop.

## Public samples

Every cue is synthesized from its recipe: the game's sounds, like its art,
are made by a program from a description (Jon, 2026-10-21). A recording is
a REFERENCE that a recipe is matched to by ear and by measurement, not a
sound the game plays (`docs/references.md`). The exception is a joke whose
point is the famous recording itself, such as the Wilhelm scream. Those
recordings are not in git.

`sounds/public_samples.yaml` is the one list. Each entry has the URL, the
sha256 of the file, the license, and the page that states the license. A
`sample` layer names an entry with `public_sample: <id>`.

The renderer downloads an absent file into `public_samples/` when a cue needs
it, and refuses a file with a different sha256. To download all of them before
a render:

```bash
uv run python -m ambition_sfx_renderer fetch-samples
```

Add an entry only when the license permits free use and redistribution.

## Outputs

Each cue renders into:

```text
output/<cue>/
  <cue>.wav
  <cue>.ogg
  <cue>.render.json
  regen.sh
```

The WAV is useful for waveform inspection. The OGG is the likely future game
asset. The JSON manifest records the source YAML, renderer version, duration,
peak/RMS, and generated file paths.

## YAML quick example

```yaml
schema: ambition.sfxir.v1
id: player.dash
duration_ms: 170

render:
  sample_rate: 48000
  channels: 2
  seed: 1301

layers:
  - name: tonal_body
    kind: dawdreamer_faust
    dsp: patches/faust/tone.dsp
    gain_db: -13
    parameters:
      /AmbitionTone/freq:
        start: 360
        end: 95
        curve: exp
      /AmbitionTone/gain: -10
    envelope:
      attack_ms: 1
      hold_ms: 22
      release_ms: 120

  - name: game_seed
    kind: pyfxr
    preset: laser
    seed: 1302
    gain_db: -22

postprocess:
  - effect: highpass
    cutoff_hz: 55
  - effect: compressor
    threshold_db: -18
    ratio: 2.5
    attack_ms: 3
    release_ms: 70
  - effect: reverb
    room_size: 0.07
    damping: 0.65
    wet_level: 0.035
    dry_level: 1.0
  - effect: limiter
    threshold_db: -2.0
  - effect: normalize_peak
    target_db: -3.0
```

## Looping cues

A cue with a `loop:` block renders a seamless loop (`world.wormhole.hum`):

```yaml
duration_ms: 5000          # the loop's length: what plays and repeats
loop:
  preroll_ms: 500          # rendered before the loop; layers settle in
  crossfade_ms: 500        # rendered after it, folded into its head
  postroll_ms: 100         # after that; layer releases, never heard
  normalize_peak_db: -18   # optional, applied after the fold
```

Layers are laid out on the whole render (`start_ms` counts from its start).
The loop is the `duration_ms` after the preroll, with the crossfade that
follows it laid over its head at equal power, so its last sample runs on into
its first. Give every slow motion a whole number of cycles in `duration_ms`.
The manifest records the block, and `ambition_sfx_pack` flags the entry LOOPING.

## Implemented layer kinds

- `sample` — load a WAV/OGG/FLAC layer from disk with `soundfile`. Give it
  `path:` for a local file, or `public_sample: <id>` for a public sample.
- `synth_tone` — deterministic NumPy oscillator with pitch automation, harmonic stacks, vibrato, tremolo, and stereo detune for layered musical cues.
- `noise_burst` with `mode: drops` — many small drops at random places in time and
  across the stereo field (`per_second`, `hz`, `decay_ms`, `ring`, `rise`, `near`),
  and `mode: thunder` — the claps of one bolt (`far`, `claps`).
- `pyfxr` — render a game-SFX seed with `pyfxr` presets or explicit SFX params.
- `dawdreamer_faust` — render a Faust DSP patch through DawDreamer.
- `soundfont` — play one note from a SoundFont through the `fluidsynth`
  executable. Fields: `soundfont` (`.sf2` path), `midi_program` (0-based
  Program Change value; GM #80 Ocarina is 79), `bank` (default 0), `note`
  (MIDI number or name, C4 = 60), `velocity` (default 100), `note_ms`
  (note-on to note-off), `synth_gain` (default 0.8), `fluid_reverb` and
  `fluid_chorus` (default off). Give the layer a duration that holds the
  release. The cue hash and the render record hold the SoundFont sha256 and
  the FluidSynth version. A SoundFont holds recorded samples: use it only
  when the user asks for a real instrument (the Ocarina, 2026-12-22).
- `pyo_patch` — intentionally TODO / `NotImplementedError` for now.

## Effects

Postprocess and per-layer effects use Pedalboard when available:

- `highpass`
- `lowpass`
- `compressor`
- `gain`
- `reverb`
- `chorus`
- `phaser`
- `distortion`
- `delay`
- `limiter`
- `bitcrush`
- `pitch_shift`
- `vst3` / `audio_unit` via `pedalboard.load_plugin`
- `normalize_peak` is handled in core code after plugin/effect processing.

## Path resolution

Paths in YAML are resolved in this order:

1. absolute path as written;
2. relative to the YAML file's directory;
3. relative to the tool repository root.

That means `dsp: patches/faust/tone.dsp` works from any cue file in this repo.

## Licensing note

This repository contains mixed-license FOSS tooling.

- The renderer implementation is separate from files processed by the renderer.
- `ambition_sfx_renderer_gpl/` contains integrations with GPL/LGPL audio libraries.
- `sounds/*.sfx.yaml` are sound recipe data files and are Apache-2.0 unless a nearer license file says otherwise.
- Files written to `output/` are generated artifacts and are not automatically relicensed by the renderer.

Generated audio may also be subject to the licenses of any source samples,
soundfonts, plugins, presets, or other source materials used during rendering.

## Namespacing convention

Cue ids are namespaced by the actor or system that emits them:

```text
player.jump
player.wall_jump
player.footstep.stone.01
projectile.fireball.shoot
projectile.fireball.impact
enemy.goblin.hit
hazard.spike.hit
world.pickup.generic
ui.menu.accept
```

The file name does not have to match the cue id exactly, but the cue id is the
stable name that future runtime integration should use.


## Current overlay notes

Apply this overlay from the main Ambition checkout with:

```bash
cd /home/joncrall/code/ambition
unzip -o ~/Downloads/ambition_sfx_renderer_overlay_duration_policy.zip
```

Render every active cue in parallel:

```bash
cd /home/joncrall/code/ambition/tools/ambition_sfx_renderer
uv run python -m ambition_sfx_renderer render-all --jobs auto
```

The default output policy is now duration-aware:

- cues with duration `<= 0.300s` write `.wav`;
- cues with duration `> 0.300s` write `.ogg`;
- use `--format-policy both` when you explicitly want both debug WAV and OGG;
- use `--format-policy wav` or `--format-policy ogg` to force one format.

Useful commands:

```bash
uv run python -m ambition_sfx_renderer list
uv run python -m ambition_sfx_renderer render player.dash
uv run python -m ambition_sfx_renderer render player.death --force
uv run python -m ambition_sfx_renderer render-all --jobs auto --force
uv run python -m ambition_sfx_renderer render-all --jobs auto --format-policy both
```

Several cues now have longer tails when that makes sense: `player.death`,
`player.respawn`, `player.precision_blink`, `projectile.fireball.impact`,
`world.portal.enter`, `world.checkpoint.activate`, plus loop-ish beds like
`player.fly.loop`, `player.glide.loop`, `projectile.fireball.travel_loop`,
`hazard.wind.gust_loop`, and `world.platform.loop`.

## v0.3 quality pass: reducing shrillness

The default renderer now applies a final `game_sfx_v2` tone-safety pass unless a
cue opts out with `render.safety_profile: none`. The pass is intentionally mild:
sub/DC cleanup, broad de-harshing around the 2-5 kHz presence band, a cue-family
lowpass, gentle soft clipping, edge fades, and a conservative peak ceiling.

Useful per-cue controls:

```yaml
render:
  safety_profile: game_sfx_v2
  final_peak_db: -8.0
  safety_lowpass_hz: 6500
  deharsh_hz: 3200
  deharsh_amount: 0.20
```

Render everything after applying an overlay:

```bash
cd /home/joncrall/code/ambition/tools/ambition_sfx_renderer
uv run python -m ambition_sfx_renderer render-all --jobs auto --force
```


## Editing / auditioning cues

Each rendered cue directory now contains two convenience files:

- `source.sfx.yaml` — a symlink back to the real YAML recipe.
- `regen.sh` — re-renders the cue and plays the freshest `.wav` / `.ogg` with `ffplay`.

Typical loop:

```bash
cd /home/joncrall/code/ambition/tools/ambition_sfx_renderer
uv run python -m ambition_sfx_renderer render player.precision_blink --force
cd output/player.precision_blink
$EDITOR source.sfx.yaml
./regen.sh
```

`regen.sh --no-play` renders only. `regen.sh --play-only` auditions the existing output without rendering.
