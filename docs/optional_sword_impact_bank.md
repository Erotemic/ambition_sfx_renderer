# Optional sword contact banks

These are audition candidates, not a change to Scout's attack routing. The
existing `player.robot.slash.impact*` recipes, including pogo, are unchanged.
The four alternative swings from the earlier Foley pass are also unchanged.

`optional_sword_impact_bank.json` lists six pools of five cue IDs each. It is an
**authoring inventory**, not a new audio-engine schema. All 30 entries live in
`sounds/examples/`. Two additional standalone blunt-impact candidates are also
listed in the inventory, but excluded from the sword pools. Neutral variant 1 is the previously accepted 20-mode pruned
`weapon.sword.impact.modal`; the remaining 29 are new cue recipes.

| Pool | Authoring basis |
|---|---|
| neutral | Previously accepted CogFire contact, two additional CogFire contacts, one sharper Arktur strike, and one ArtNinja contact with restrained bass |
| flesh.light | Katana cut, sword slice, one short cut from the repeated ArtNinja recording and two brighter ArtNinja contact excerpts |
| flesh.deep | Deep slash, three separate Arktur strikes, and one ArtNinja stab |
| metal.chink | One direct fit to the armor cut, four short authored edge/ring variations |
| metal.gong | Five authored heavier metal resonant bodies using the fitted armor edge |
| robot | Five separate fitted mechanical textures from the transformer recording, each combined with a compact armor edge |

## Audition descriptions (in bank order)

The descriptions in the JSON inventory identify the intended character of each
variant, not a guarantee of subjective resemblance to its source. In this
revision, only neutral 4/5 and light flesh 3/5 change. Heavy metal retains the
same melodic, inharmonic resonant bodies and all five original recipes.

| Variant | Neutral | Light flesh |
|---|---|---|
| 1 | Descending sharp edge, delayed pressure | Fine katana cut, soft body |
| 2 | Weighty contact, trailing cutting texture | Dry, bright slicing rasp |
| 3 | Shorter bright-tail contact | Quick bright shallow cut (new) |
| 4 | Compact decisive slash (new) | Compact soft pulse |
| 5 | Bright penetrating contact, low response (new) | Quick rougher slicing contact (new) |

The former neutral 4 (GrayEpic) and 5 (Dumais) were judged too blunt for
sharp blade contacts. Their procedural parameters and seeds are retained as
`weapon.impact.blunt.compact` and `weapon.impact.blunt.heavy` for separate
review. They are not assigned to any active bank. The former light flesh 3
(clink-like) and 5 (web-cut accent) are superseded rather than reused in the
ordinary sword pools. The old recipes remain in version history.

The two new neutral fits use authored changes to onset timing and modal
powers to emphasize the cutting edge relative to the low-pressure response;
they are not unmodified optimizations. The two new light fits use different
contact excerpts, not pitch shifts of each other.

The source archive contains more sounds than are used in these pools. In
particular, it contains swing-only references and comparisons of earlier
procedural designs; neither is included as a new contact reference. A cleaver
fit was attempted but omitted because its rendered spectral error was worse
than the chosen deep strikes. The source filenames and time selections are
recorded in the JSON inventory and the fitter. No reference audio, encoded
waveform, phase, or spectrogram is included in a cue. Reference licenses have
not been audited in this pass; check applicable permissions before releasing
reference-derived assets or redistributing recordings.

## Authoring workflow

The previous `modal_foley` renderer and `fit_modal_foley.py` are reused without
changes. `fit_impact_bank.py` provides automatically initialized priors for
other contact sounds, using positive matching pursuit over separable
attack/decay and Gaussian spectral atoms. It then uses the existing analytic
SciPy fit and two rendered gain refinements. It needs FFmpeg to read the local
reference files. No reference or optimizer is needed for normal rendering.
The checked-in recipes use 20 fitted modes per source and ten envelope
controls. Authored secondary metal bodies add three to five modes; layered
robot variants have two banks of 20 modes.

From the SFX renderer checkout, with the user's `sounds.zip` extracted to a
local directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run python scripts/fit_impact_bank.py /path/to/references /tmp/impact-fits \
  --workers 4 --maxiter 65 --modes 20

# Author to an isolated destination for comparison with the checked-in cues.
uv run python scripts/author_impact_bank.py /tmp/impact-fits \
  --output /tmp/impact-cues --manifest /tmp/impact-bank.json
```

The first optimization stage is deliberately budget-limited; hitting the
iteration cap is not proof of convergence. Both subsequent refinement stages
fit the actual seeded output's spectral features, not the sample phase.
Individual reference timings were selected around contact, omitting leading
swings where practical. The recipes can be freely edited afterwards.
The authoring script will not overwrite a differing existing file.

Render optional cues without publishing the normal game bank:

```bash
uv run python -m ambition_sfx_renderer render-all --group examples --format-policy wav
```

## Later engine use (proposal, not implemented)

- Choose one complete base impact from the pool appropriate to weapon family,
  target material and hit strength. Keep the original swing triggered by the
  attack animation; trigger the contact on the collision/damage event.
- Use a shuffled bag or a no-immediate-repeat selector per pool, with roughly
  3–5% playback-rate variation and 1 dB gain variation as a starting point.
  Keep selection independent of the simulation RNG. If combat events can be
  replayed during rollback, key the audio event/selection to a stable event ID
  and avoid duplicate audible playback.
- The authored metal and robot base hits already layer edge and material
  response. Do not layer them over another complete base hit. A future mixer
  can expose separate optional accent layers (armor break, sparks, critical
  hit, environmental resonance) if useful, with independent gain and voice
  limits for multi-target hits.
- Audition and promote selected recipes into `sounds/active/` only when the
  pool choices and runtime routing are decided. Pogo is a distinct event, not
  a normal material hit, and is deliberately excluded from these pools.

## Verification

The 30 sword cues and two standalone blunt candidates render at 48 kHz stereo. The renderer's safety filters operate
*after* recipe peak normalization, so final peaks need not equal -4 dBFS
exactly. The bank tests check discoverability, active-bank exclusion,
finite audio, peak/RMS range, end taper, deterministic rendering, early
contact energy, and nonidentical waveforms. The waveform tests are technical
checks, not listening judgments. Material assignments are proposals for
review; the transformer textures especially are not literal
robot contact recordings.
