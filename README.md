# BeatShift, by Tejas Mogare

**Does a heartbeat classifier still work on someone new?**

[Live site](https://alternateacc-1.github.io/beatshift/) · [Results](https://alternateacc-1.github.io/beatshift/results.html) · [Report (PDF)](https://github.com/Alternateacc-1/beatshift/releases/download/v1.1.0/beatshift_report.pdf) · [Reproduce](docs/REPRODUCE.md)

[![ci](https://github.com/Alternateacc-1/beatshift/actions/workflows/ci.yml/badge.svg)](https://github.com/Alternateacc-1/beatshift/actions/workflows/ci.yml)
[![MIT licence](https://img.shields.io/badge/licence-MIT-green)](LICENSE)
[![Pre-registered on OSF](https://img.shields.io/badge/pre--registered-OSF-orange)](https://doi.org/10.17605/OSF.IO/JRH3P)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25113221.svg)](https://doi.org/10.5281/zenodo.25113221)

## What is this?

An ECG is a recording of the heart's electrical signal. BeatShift reads one and labels every heartbeat: normal, or one of three abnormal types.

Models like this often look almost perfect, but sometimes only because they were tested on the same people they learned from. I built one from raw data to a working API (a service that other programs can send an ECG to). Then I measured how well it does on recordings it had never seen.

**This is a research project, not a medical device.**

![Cards with heartbeats on them. Shuffled, one person's blue cards lie in both the training pile and the test pile, and the score is 0.95. Dealt again so that every person is on one side only, the score is 0.51](reports/figures/cards.gif)

*Each card is a heartbeat, and the blue cards are one person. Mix everyone together and the score is 0.95, which is misleading. Keep people apart and it drops to 0.51.*

## What I found

I trained two kinds of model: decision trees, and a small neural network, which is the one the API uses. Training data is what a model learns from. Test data is what it is scored on.

| Question | Answer |
|---|---|
| Same people in training and test? | **0.95.** Looks great, but misleading |
| People kept apart? | **0.51** |
| 22 test recordings kept aside until the end? | **0.53** (decision trees), **0.58** (neural network) |
| What does the network miss there? | 60 % of supraventricular beats (early beats that start in the upper part of the heart), and all fusion beats (the rarest type: a normal and an abnormal beat at once) |
| What helped? | Learning from 100 labelled beats of each test patient. It raised the trees from 0.58 to 0.77 on those patients' later beats, much of it from one patient |
| Did a later fix work? | Inconclusive on a new database. It was meant to help the trees with early beats |

Scores run from 0 to 1, and every beat type counts equally (macro-F1). The first two rows are the decision trees. The trees' 0.58 in the "What helped?" row is their starting point on the later beats only, so it differs from their 0.53 above. One of the 22 test recordings is from a man who is also in the training data; without it, the scores barely change.

## How it works

1. **Find the beats.** A standard detector marks each heartbeat in the recording.
2. **Look at each one.** The code cleans the signal, cuts out a short piece around the beat, and measures the time since the beat before.
3. **Label it.** The neural network uses the shape and the timing to give each of the four beat types a probability. It learned this from 22 recordings labelled by experts.
4. **Answer, or say "unsure".** The most likely type becomes the label. If its probability is too low, the beat is flagged as unsure.

## Built with

Python, PyTorch, LightGBM, ONNX Runtime, FastAPI, Docker and GitHub Actions.

## Try it

**In your browser:** [open the live demo](https://alternateacc-1.github.io/beatshift/#ship) and press "Run the model here". Nothing to install. It uses three recordings the model was trained on, so it shows how the model works, not how good it is.

**On your computer:** you need git and [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs the rest. Start the API:

```bash
git clone https://github.com/Alternateacc-1/beatshift.git
cd beatshift
uv run --no-default-groups --group serve uvicorn ecg.api.app:app --port 8000
```

Then send it a recording from a second terminal, in the same folder. On Windows PowerShell, type `curl.exe` instead of `curl`.

```bash
curl -X POST http://127.0.0.1:8000/v1/analyze -F files=@tests/fixtures/golden_mitdb_201.npy -F fs=360 -F units=mV
```

The answer is a list of beats, each with its label, its probabilities and the unsure flag (`low_confidence`).

With Docker instead: `docker build -f docker/Dockerfile -t ecg-api .`, then `docker run -p 8000:8000 ecg-api`. Neither route installs PyTorch.

## What's in this repo

| Folder | What is in it |
|---|---|
| [`src/ecg/`](src/ecg) | the code: data, training, evaluation and the API |
| [`tests/`](tests) | the automatic tests |
| [`docs/`](docs) | the full results, the model card, the plans and how to reproduce it all |
| [`results/`](results) | every score, saved as files you can open |
| [`reports/figures/`](reports/figures) | the figures |
| [`report/`](report) | the source of the PDF report |
| [`models/`](models) | the trained model that the API uses |
| [`site/`](site) | the source of the website |
| [`configs/`](configs) | the settings |
| [`docker/`](docker) | the recipe for running the API in Docker |

## Limits

- **Not a medical device.** Not for diagnosis.
- **It misses many abnormal beats.** Most supraventricular beats and all fusion beats were missed on the 22 test recordings.
- **It did worst on a third database.** The network scored 0.47 there. I cannot tell how much comes from new patients and how much from where the electrodes were placed.
- **Few people.** With only 22 test recordings, one person can move the score a lot.
- **"Unsure" does not catch every mistake.** Some wrong labels come without the flag.

## For the technical reader

Each beat is labelled normal (N), supraventricular (S), ventricular (V) or fusion (F). The score is macro-F1, the average F1 over the four types, so rare abnormal beats count as much as normal ones. 1.00 is perfect.

**Heartbeat classifiers look almost perfect when tested on the people they learned from. BeatShift measures what is left when they are not.**

<details>
<summary>Findings, with intervals and caveats</summary>

- **Sharing people inflates the score.** The same type of model, gradient-boosted decision trees, scores 0.95 when beats are split at random, and 0.51 when no person is in both training and test. With a random split it probably learns the person, not the beat type.
- **The test set agrees: the trees score 0.53** (95 % interval 0.48 to 0.63). These 22 recordings were scored after the analysis plan was frozen and registered. 21 are from people not in training; record 202 is the same man as training record 201. Without it, the score is still 0.53.
- **Hard beats stay hard.** The neural network behind the API scores 0.58 on the same test set, but misses 60 % of S (early) beats. F beats fail for every model.
- **The network scores lowest on a third database: 0.47.** These are 78 recordings from the MIT-BIH Supraventricular Arrhythmia Database (SVDB). The offline trees score 0.53 there. SVDB does not say which lead it recorded, so I cannot tell how much of the drop comes from the lead and how much from the patients.
- **100 labelled beats from the patient help the trees.** Learning from them raises the causal trees from 0.58 to 0.77, scored on the beats after minute 5. Much of that comes from one recording: without record 232 the gain is 0.07, not 0.19. The network gains only 0.03.
- **A second registered test was inconclusive.** I changed how the trees judge an early beat, because of record 232, and tested that once, on SVDB. The score, there over N, S and V, moved by −0.002 (95 % interval −0.009 to 0.005). [More on this test](docs/RESULTS.md#stage-2-the-svdb-test-h4).

About the moving picture at the top: decision trees on the training half; each card is a heartbeat, and the blue cards are one person. Both numbers are scores on beats left out of training. The 0.95 comes from a flawed split, where the same people are on both sides: it shows the mistake and is not a result. With people kept apart, it is 0.51.

</details>

<details>
<summary>Results table</summary>

Macro-F1 over N, S, V, F. 15-model ensembles, 95 % bootstrap intervals over records (DS2, SVDB) or patients (INCART). The **offline** pipeline may use the whole record; the **causal** one may not (see All limits). The API serves the causal CNN.

| Test set | Trees, offline | Trees, causal | CNN, offline | CNN, causal (API) |
|---|---|---|---|---|
| MIT-BIH DS2 (22 records) | 0.534 [0.480, 0.633] | 0.531 [0.480, 0.607] | 0.594 [0.520, 0.615] | **0.582 [0.530, 0.600]** |
| DS2 without record 202 | 0.529 [0.476, 0.624] | 0.528 [0.478, 0.603] | 0.600 [0.511, 0.620] | 0.587 [0.525, 0.607] |
| DS2, beats found by the API's detector | 0.527 [0.472, 0.621] | 0.520 [0.467, 0.596] | 0.589 [0.513, 0.609] | 0.574 [0.517, 0.593] |
| INCART, a second hospital (32 patients) | 0.684 [0.566, 0.745] | 0.681 [0.569, 0.731] | 0.643 [0.506, 0.698] | 0.615 [0.494, 0.684] |
| SVDB, a third database (78 records) | 0.533 [0.493, 0.574] | 0.523 [0.490, 0.560] | 0.478 [0.442, 0.517] | 0.468 [0.423, 0.514] |

INCART scoring higher is not evidence of better generalisation: its class mix and its hard beats differ. SVDB has only 23 F beats, so its registered score leaves them out ([details](docs/RESULTS.md#stage-2-the-svdb-test-h4)). Sources: `results/final/scores.csv`, `results/stage2/svdb/scores.csv`.

</details>

<details>
<summary>Registered hypotheses and both registrations</summary>

| Hypothesis | Result [95 % CI] | Verdict |
|---|---|---|
| H1: making the pipeline causal lowers DS2 macro-F1 | trees −0.004 [−0.048, 0.008]; CNN −0.012 [−0.038, 0.023] | not supported; losses up to about 0.05 not ruled out |
| H2: the offline trees lose less than the offline CNN from DS2 to INCART | −0.100 [−0.186, 0.045] | descriptive only (a power check on DS1 ruled out a verdict) |
| H3: 100 labelled beats from the patient raise macro-F1 (causal) | trees +0.186 [0.019, 0.272]; CNN +0.029 [0.001, 0.046] | supported |

Without record 232, added at review and not registered: trees +0.073 [0.011, 0.114], CNN +0.008 [−0.0005, 0.027]. H3 is scored on each patient's beats after minute 5, so it does not add up with the table above. Sources: `results/final/h1.csv`, `results/final/h2.csv`, `results/h3/verdicts.csv`.

The plan is registered on OSF: [doi.org/10.17605/OSF.IO/JRH3P](https://doi.org/10.17605/OSF.IO/JRH3P), the same as the git tag `preregistration-frozen`. There was one main evaluation of DS2 and INCART. Its command allows one forced rerun after a bug fix; none was needed. H3 then ran once on DS2, as a separate registered run. Later clarifications, and two API smoke tests that used DS2 record 100 by mistake with no score computed, are in the [Deviations](docs/PREREGISTRATION.md#deviations). The Stage 2 test on a third database, the MIT-BIH Supraventricular Arrhythmia Database, has its own registration: [doi.org/10.17605/OSF.IO/FXTQJ](https://doi.org/10.17605/OSF.IO/FXTQJ), the same as [the Stage 2 plan](docs/PREREGISTRATION_STAGE2.md) at the git tag `stage2-plan-frozen`. Its one hypothesis, H4, came out [inconclusive](docs/RESULTS.md#stage-2-the-svdb-test-h4).

</details>

<details>
<summary>Two strips from the test set</summary>

Ten seconds each, labelled by the API's model. They come from the saved outputs of the main evaluation; no new prediction was made. A red box marks a wrong label, with the true class below it. "?" marks a beat the model is unsure about.

**A typical recording.** Record 210 is the test record whose score under this model is closest to the median of the 22 (210 and 233 tie; the lower number is taken). The strip is its 10 s with the most S beats. 14 of the 15 beats are labelled correctly.

![Ten seconds of test record 210: 14 of 15 beats labelled correctly, one S beat called V, and 3 beats marked unsure](reports/figures/strip_typical_simple.png)

**Where it fails.** Record 232 holds 75 % of the test set's S beats. In its 10 s with the most S beats, the model calls 13 of the 14 S beats normal.

![Ten seconds of test record 232: the model calls 13 of the 14 S beats normal, and is unsure about 4 beats](reports/figures/strip_232_simple.png)

</details>

<details>
<summary>One beat of the API's response</summary>

This record is from the training data, so it only shows the format. The beat is annotated S and the model says S, but its prediction set is empty, so it is flagged. Probabilities are rounded here.

```json
{
  "sample": 5656,
  "time_s": 15.711,
  "label": "S",
  "probabilities": {"N": 0.301, "S": 0.436, "V": 0.215, "F": 0.048},
  "confidence": 0.436,
  "prediction_set": [],
  "low_confidence": true,
  "out_of_range": false
}
```

The full response also has class counts, the share of out-of-range beats, notes, the model version, the latency and a disclaimer. Input: a `.npy` or one-column `.csv` in mV with `fs` (100 to 1000 Hz), or a WFDB `.hea` + `.dat` pair; at most 30 minutes. `GET /health`, `GET /version`, interactive docs at `/docs`. Every response carries an `X-Request-ID` header (yours, if you send a short plain one), which also appears in the service's log line.

</details>

<details>
<summary>What I built</summary>

- **A reproducible pipeline.** From the PhysioNet download to every result table and figure, each made by one `python -m ecg <stage>` command.
- **Two models, two versions each.** Gradient-boosted trees and a small 1D CNN. The causal version uses no signal later than 0.45 s after a beat.
- **A registered plan.** The analysis plan was frozen and registered on OSF before any test prediction. The evaluation checks the hashes of all 60 frozen model files first.
- **An API.** FastAPI and ONNX. It labels each beat of an uploaded ECG and flags the ones it is unsure about. It runs on your own machine or in Docker, and CI tests it and builds the image on every push to main.
- **A website.** [The site](https://alternateacc-1.github.io/beatshift/) tells the story in pictures and runs the API's model in your browser, on three recordings it was trained on.

</details>

<details>
<summary>All limits</summary>

- **F beats fail.** F-F1 is about 0 on DS2. Most training F beats come from one patient (record 208), and most test F beats from another (213); that is the likely reason.
- **One record decides S.** Record 232 holds 75 % of DS2's S beats, and every model handles it badly.
- **Weakest on the third database.** On SVDB the API's network misses about four in five S beats, and about half of the beats it calls V are not V.
- **Few patients.** 22 test records (21 people not in training) and 32 INCART patients, so the intervals are wide.
- **Not causal end to end.** The beat detector (XQRS) uses the whole strip, and a label comes out only after the next beat. Never run on a live signal.
- **No coverage guarantee on new patients.** The prediction sets cover 0.913 of DS2 beats overall, but only 0.12 of S beats.

</details>

## Learn more

- [Results](docs/RESULTS.md): every number, the error analysis, the uncertainty results and a comparison with published work.
- [Model card](docs/MODEL_CARD.md): what the API's model is for, and where it fails.
- [Architecture](docs/ARCHITECTURE.md): the pipeline, training and evaluation in one diagram.
- [Reproduce](docs/REPRODUCE.md): setup and the command behind every file. Tests: `uv run pytest -q`.
- [Pre-registration](docs/PREREGISTRATION.md): the frozen plan and its deviations.

## Data, licence and citation

The code is under the [MIT licence](LICENSE). The data is not included; it is downloaded from PhysioNet and stays under its own licence (Open Data Commons Attribution 1.0). If you use this work, please also cite the data:

- Moody G, Mark R. MIT-BIH Arrhythmia Database (version 1.0.0). PhysioNet (2005). https://doi.org/10.13026/C2F305
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology Magazine 20(3):45–50 (2001).
- St Petersburg INCART 12-lead Arrhythmia Database (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2V88N
- Greenwald SD. Improved detection and classification of arrhythmias in noise-corrupted electrocardiograms using contextual information. PhD thesis, Harvard-MIT Division of Health Sciences and Technology (1990). Data: MIT-BIH Supraventricular Arrhythmia Database (version 1.0.0). https://doi.org/10.13026/C2V30W
- Moody GB, Muldrow WE, Mark RG. A noise stress test for arrhythmia detectors. Computers in Cardiology 11:381–384 (1984). Data: MIT-BIH Noise Stress Test Database (version 1.0.0). https://doi.org/10.13026/C2HS3T
- Pollard T, Moody BE, Lehman L, et al. PhysioNet as a global platform for biomedical research. Nature Health (2026). https://doi.org/10.1038/s44360-026-00096-z

To cite this project, use [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button).
