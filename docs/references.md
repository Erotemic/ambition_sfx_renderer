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

## Noted for later

- **"Wolf monster sound"**, OpenGameArt,
  <https://opengameart.org/content/wolf-monster-sound>. Jon (2026-10-21):
  "good to have in the bank, although it's more of a grunt". Not used. Read
  its page for its author and license before it is used as a reference.
