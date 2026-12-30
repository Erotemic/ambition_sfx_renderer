# Reference recordings

Recordings that a synthesized cue is matched to (README, "Public samples"):
the cue is made by a recipe, and the recording is what it is compared with.
They are not played by the game, and not in git. Each one is credited here
in full, whether or not its license asks for it.

## Used as a reference

- **"Lone wolf howling"** by **mokasza**, Freesound sound 810171,
  <https://freesound.org/people/mokasza/sounds/810171/>, licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The uploader
  states that it was made with an AI model (ElevenLabs) and that no real
  recording was used. The reference for the Inugami's howl (2026-10-21).
  Measuring it (the game repo's `scripts/howl_measure.py`) taught the shape
  of a howl, which the `howl` mode's description states: a rough yelp in
  two voices, a near-pure held note that sags, a fall in which the 2nd
  harmonic grows, a droop, fast jitter and a little shimmer. No data from
  it is in a recipe (Jon: "I don't want to extract raw data and reuse it
  from the sample"); a recipe is a dozen named numbers, and the recording
  is what the result is checked against.
  The file is the one Jon downloaded, at the game repo's
  `untracked/sfx-candidates/810171__mokasza__lone-wolf-howling.mp3`.

- **The prize car's fight** (Jon, 2026-12-01): 28 recordings of cars and
  studio audiences, at the game repo's
  `untracked/reference-sounds/new-car-boss/`. Their file names follow the
  `author-title-id` pattern of the site they came from; read each file's
  page for its author and license before it is used for anything but a
  reference. Measuring them (the game repo's
  `scripts/measure/sfx_reference_measure.py`) taught the structures of the
  `engine`, `tire_squeal`, `crash`, `applause` and `crowd_voices` modes
  (`ambition_sfx_renderer/backends/vehicle_voice.py`, which states what was
  measured). No data from them is in a recipe. They are the references for
  `boss.new_car.*` (rev, roar, screech, skid, crash, total, land, hit, horn,
  horn_fanfare), `show.crowd_cheer` and `show.crowd_aww`. The files:
  - `dragon-studio-car-crash-sound-376882.mp3`
  - `dragon-studio-car-drive-by-whoosh-450445.mp3`
  - `dragon-studio-car-engine-roaring-376881.mp3`
  - `dragon-studio-car-honk-386166.mp3`
  - `floraphonic-rubber-tire-screech-6-202577.mp3`
  - `floraphonic-rubber-tire-screech-7-202580.mp3`
  - `flutie8211-muscle-car-driving-left-to-right-559148.mp3`
  - `freesound_community-car-accident-with-squeal-and-crash-6054.mp3`
  - `freesound_community-car-engine-revving-94831.mp3`
  - `freesound_community-car-horn-90973.mp3`
  - `freesound_community-car-horn-beepsmp3-14659.mp3`
  - `freesound_community-car-motor-revving-99317.mp3`
  - `freesound_community-car-revving_mixdown-28851.mp3`
  - `freesound_community-chrysler-lhs-tire-squeal-03-04-25-2009-7154.mp3`
  - `freesound_community-claps-44774.mp3`
  - `freesound_community-small-crowd-clapping-2-106993.mp3`
  - `km007-car-pass-by-9111.mp3`
  - `pwlpl-car_crash-377291.mp3`
  - `rsf_studios-car-crash-swerving-and-crash-592672.mp3`
  - `soumages-car-engine-335601.mp3`
  - `tanweraman-car-pass-by-337871.mp3`
  - `u_j8f4w9g47f-car-crash-211710.mp3`
  - `u_mgq59j5ayf-sound-effect-car-crash-394903.mp3`
  - `u_sdjy4zhhbd-car-straring-sound-126708.mp3`
  - `universfield-car-braking-153305.mp3`
  - `universfield-crowd-disappointment-reaction-352718.mp3`
  - `universfield-double-car-honk-352443.mp3`
  - `vvqne-applause-383901.mp3`

- **Saloon poker: cards and chips** (2026-12-17). **"Casino Audio" 1.1** by
  **Kenney** (Kenney Vleugels, <https://www.kenney.nl>),
  <https://opengameart.org/content/54-casino-sound-effects-cards-dice-chips>,
  licensed [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The
  game repo keeps the pack at
  `untracked/reference-sounds/poker/kenney_casino-audio.zip` (sha256
  `f36250766ac5bc378c13708ddf12a23a8e54a3251f8d482c7536e51b5dbafa18`).
  Measuring it (`scripts/measure/sfx_reference_measure.py`) taught the shapes
  of the `poker.*` card and chip cues, which
  `game/ambition_poker/art/make_poker_sfx.py` writes: a dealt card is a low
  felt thump under 400 Hz, gone in about 45 ms; a card set down is a bright
  snap, mostly above 4 kHz, with a small thud; cards shoved away are a
  0.35 s scrape above 1.5 kHz; a clay chip is a click and rings above 4 kHz;
  a pot raked in is a low rumble with clicks over it. No data from the
  recordings is in a recipe. Measured against: `card-slide-3`,
  `card-place-2`, `card-shove-1`, `card-shuffle`, `card-fan-1`, `chip-lay-1`
  and `-2`, `chips-stack-3`, `chips-handle-5`.

- **The missed note** (Jon, 2026-12-24). dreggsome, Freesound sounds 845699
  "Guitar Hero Miss 2" and 845702 "Guitar Hero Miss 5", at the game repo's
  `untracked/reference-sounds/`; read each page for its license before it is
  used for anything but a reference. The references of `show.missed_note` and
  `show.missed_note.02`. Each stereo side is fitted on its own
  (`scripts/fit_modal_foley.py`), because the two sides are independent. The
  shape: full level in 10 ms, a plateau of distorted strings with partials to
  7 kHz, and a choke (at 0.19 s) or a fade. No samples are in a recipe.

- **Optional sword Foley** (2026-12-02). References supplied for procedural
  sword swings and contacts, not used as playable samples:
  - qubodup, [Fast Sword Swing](https://freesound.org/people/qubodup/sounds/60004/).
  - CogFireStudios, [Hit Impact Sword](https://freesound.org/people/CogFireStudios/sounds/547035/),
    [Hit Swing Sword](https://freesound.org/people/CogFireStudios/sounds/547037/), and
    [Hit Swing Sword Small 3](https://freesound.org/people/CogFireStudios/sounds/547041/).
  - David Dumais Audio, [Sword Slash with a Designed Impact](https://pixabay.com/sound-effects/film-special-effects-sword-slash-with-a-designed-impact-185434/).

  The four hand-authored `weapon.sword.swing.foley.*` cues and the fitted
  `weapon.sword.impact.modal` cue live in `sounds/examples/` so that the
  active collection, default SFX bank, and existing player cues are unchanged.
  Render individually by ID, or use `render-all --group examples`.
  To promote a cue to the default bank later, move its YAML into `sounds/active/`
  and regenerate the bank; gameplay must still explicitly select its ID.

  The fitted impact models the first 300 ms of Hit Impact Sword (547035).
  Its 20 stochastic modes and ten-point amplitude curve retain no waveform,
  phase or dense spectrum. Reproduce the original fit and then prune its two
  trailing low-energy modes using a local copy of the reference:

  ```bash
  uv run python scripts/fit_modal_foley.py /path/to/reference.wav /tmp/modal-fit.json \
      --duration-ms 300 --render-ms 390 --maxiter 200 --seed 831517 --refine --prune-tail 2
  ```

  Copy `modes` and `amplitude_curve` from the output into the cue layer.
  Pruning does not re-fit or reorder the retained modes, so it preserves the
  seeded excitation of the leading 20 modes. The two removed modes were
  secondary low-frequency responses, not the main bass mode. The fitter
  is an offline authoring tool; it and the reference are not needed to render.

- **A machine that changes its form** (Jon, 2026-12-29). jarredgibb, Freesound
  sound 218270 "Transformer 12", at the game repo's
  `untracked/reference-sounds/mechanical/218270__jarredgibb__transformer-12.wav`.
  The reference of `world.train.stand` and `world.train.fold`
  (`scripts/author_train_form_cues.py`). The shape: a rumble under 300 Hz through
  all of it; one fall from 2 kHz to 500 Hz in 0.2 s; then a buzzing tone at
  650 to 1080 Hz, with a second partial at about 2.5 times that, which jumps to a
  new pitch each 0.1 s; and an end that is cut. No samples are in a recipe.

## Noted for later

- **"Wolf monster sound"**, OpenGameArt,
  <https://opengameart.org/content/wolf-monster-sound>. Jon (2026-10-21):
  "good to have in the bank, although it's more of a grunt". Not used. Read
  its page for its author and license before it is used as a reference.

## Officer

The author supplied three Pixabay recordings in
`untracked/reference-sounds/police/`. The game uses synthesized cues only.

- `freesound_community-police-6007-siren.mp3` by freesound_community and
  `kave_msri-police-sirens-316719.mp3` by kave_msri informed
  `officer.siren`. The first sweep rises from about 600 to 1200 Hz.
  The second reaches about 1500 Hz. Both fit in the time of the ride.
- `freesound_community-ripping-cloth-85086.mp3` by freesound_community
  informed `officer.shirt_rip`. Short groups of noise pulses above
  a low rustle simulate the threads as they break.
