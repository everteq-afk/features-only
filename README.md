<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# Features Only

A first, command-line version of an **extract-and-forget** pipeline for a wearable
traditional Chinese medicine (TCM) health twin, with a test that checks the
"forget" half and a first measurement of what the remaining features reveal.

The idea under test: a phone photographs the face and tongue and a watch records
the pulse; each recording is reduced on the device to a few diagnostic features,
and the recording is deleted. Is that actually private?

> **Status: early research code on synthetic data.** The feature extractors are
> simple placeholders, not validated diagnostic measures. Nothing here gives
> medical advice, and no number here is evidence about real people.

## Run everything with one command

```bash
python -m pip install -r requirements.txt
python -m featuresonly all
```

This takes about half a minute. It

1. generates synthetic tongue images, face images and pulse signals for 200 invented people, two sessions each;
2. colour-corrects each image against its colour card, extracts features, writes one small JSON record per recording, and deletes the recording;
3. runs the retention test;
4. runs the linkage demonstration;
5. rebuilds `results/RESULTS.md` and `results/results.json`.

The run is deterministic: the same seed gives the same tables. The command exits
with an error if a raw recording is left behind or the retention test fails.

Run the unit tests with:

```bash
python -m unittest discover -s tests
```

## What is in the box

| File | What it does |
|---|---|
| `featuresonly/colour.py` | Colour conversions and the colour-card correction |
| `featuresonly/features.py` | Tongue, face and pulse features, and their coarse categories |
| `featuresonly/pipeline.py` | Extract-and-forget for one recording or a whole inbox |
| `featuresonly/retention.py` | The retention test |
| `featuresonly/linkage.py` | The linkage demonstration |
| `featuresonly/synth.py` | Synthetic people and recordings |

### Colour-card correction

Each image contains a 24-patch colour card at a fixed, known position. The
correction fits a least-squares affine map in linear RGB from the measured patch
colours to their reference values and applies it to the whole image. It is a
generic method, written for this repository, and is meant to be replaced by a
production method later; callers only use `colour.correct_image`.

### Features

- **Tongue:** mean colour of the tongue body (CIE L\*a\*b\*), coating fraction and lightness, aspect ratio, area.
- **Face:** mean skin colour and its spread.
- **Pulse:** heart rate, two beat-interval variability measures, and three shape measures of the average beat, plus amplitude.

`features.coarsen` reduces these to a few categories (for example tongue colour
pale / light red / red). The category boundaries are illustrative only.

### Retention test

The test plants canary recordings carrying unique random markers, runs the
pipeline, then searches the workspace and any new files in the system temp
folder. It reports a finding when a raw file remains, when any file contains
bytes of a canary, when any file other than a feature record exists, or when a
feature record is anything more than a short list of numbers.

A test that never fails proves little, so it is also run against three
deliberately faulty pipelines: one keeps a copy of the raw file, one saves a
thumbnail, one hides the raw bytes inside the feature record. The test passes
only if the clean pipeline leaves no finding **and** all three faults are caught.

```bash
python -m featuresonly retention-test
```

### Linkage demonstration

Given one person's features from a new session, a nearest-neighbour attacker
tries to find that person among everyone's features from an earlier session.
The result table reports this for all features, for each source separately, for
colour features with and without colour correction, and for coarse categories.

## Using your own recordings

```bash
python -m featuresonly synth --inbox work/inbox --people 5   # or put your own files there
python -m featuresonly extract --inbox work/inbox --out work/features
```

Raw files are named `<person>_<session>_<kind>.<ext>`, where kind is `tongue` or
`face` (PNG, 256 x 256, with the colour card in the layout defined in
`colour.py`) or `pulse` (NumPy `.npy`, one channel at 256 Hz).
**`extract` deletes every file in the inbox. Work on copies.**

## Limits of this version

- **Not a phone app.** Recordings arrive as files in a folder, standing in for a camera and a watch. A real app would keep them in memory only.
- **Deletion is best effort.** Files are overwritten and removed, but flash storage and some file systems can keep old blocks. The retention test looks at files; it cannot see below the file system, into backups made by the operating system, or into other apps.
- **Fixed card position.** The colour card is not detected; it must be where `colour.py` expects it.
- **No listening or inquiry features yet.** Voice and question-and-answer records are not included.
- **One simple attack.** Stronger attacks (attribute inference, image reconstruction) and the leakage meter with a cumulative limit are future work.
- **Synthetic data only.** The linkage figures follow from the assumptions in `synth.py`, in particular how much invented people differ from each other compared with how much one person varies from day to day.

## Licence

Code: Apache-2.0 (see `LICENSE`). Documentation and result tables: CC BY 4.0.
Every file carries an SPDX licence tag, or is covered by `REUSE.toml`.

## How this code was written

The first version of this repository was written with the help of an AI
assistant (Claude, by Anthropic) and reviewed by the maintainers, who are
responsible for it.
