# BeatShift

[![ci](https://github.com/Alternateacc-1/beatshift/actions/workflows/ci.yml/badge.svg)](https://github.com/Alternateacc-1/beatshift/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![MIT licence](https://img.shields.io/badge/licence-MIT-green)](LICENSE)
[![Pre-registered on OSF](https://img.shields.io/badge/pre--registered-OSF-orange)](https://doi.org/10.17605/OSF.IO/JRH3P)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25113221.svg)](https://doi.org/10.5281/zenodo.25113221)

Pre-registered inter-patient ECG beat classification on MIT-BIH and INCART: patient-grouped evaluation, a real-time (causal) pipeline, conformal prediction sets and shift flags, served with ONNX and FastAPI.

**Status:** v1.0.0: pre-registered evaluation, served model and patient adaptation done; noise robustness study planned for v1.1.

BeatShift is the project; the Python package is `ecg`.

![Macro-F1 of the same gradient-boosted trees on a random split and on grouped cross-validation of the same DS1 patients, and on the unseen DS2 patients](reports/figures/hero.png)

## Three results

Each beat is classified into the four AAMI classes N, S, V and F. The metric is macro-F1, the mean F1 over the four classes, so the rare ectopic classes count as much as normal beats.

1. **A random split flatters the model.** The same gradient-boosted trees (offline pipeline) score macro-F1 0.948 ± 0.014 when the beats of the 22 MIT-BIH DS1 patients are split at random, and 0.508 ± 0.009 when those same patients are kept apart (5-fold grouped cross-validation; mean ± SD over 3 seeds).
2. **On 22 new patients (MIT-BIH DS2) the offline GBM scores 0.534 [0.480, 0.633].** The model the API serves is the real-time (causal) CNN. It scores **0.582 [0.530, 0.600]** on annotated beats and 0.574 [0.517, 0.593] on the beats its own detector (XQRS) finds.
3. **A few labelled beats from the patient help (H3, pre-registered, supported).** Adding a patient's first 100 labelled beats raises the causal GBM's macro-F1 on that patient's beats after minute 5 from 0.581 to 0.767: +0.186 [0.019, 0.272]. For the causal CNN the gain is +0.029 [0.001, 0.046]. Only these k = 100 gains are the registered verdict. Added at review, not registered: record 232 is the largest source of the GBM's gain (without it +0.073 [0.011, 0.114]), and the CNN's gain comes almost all from record 232. H3 is scored on a different set of beats from result 2, so the numbers don't add.

Intervals are 95 % bootstrap intervals over whole records. A random beat split leaks because a half-hour record holds about 2,000 very similar beats of one person: shuffled into training and test, the model can recognise the patient rather than the beat type.

## Hypotheses

Registered before any test-set prediction. Values from `results/final/h1.csv`, `results/final/h2.csv` and `results/h3/verdicts.csv`.

| Hypothesis | What was predicted | Result [95 % CI] | Verdict |
|---|---|---|---|
| H1, GBM | Making the pipeline causal lowers DS2 macro-F1, mostly in S | causal − offline: −0.004 [−0.048, 0.008] | not supported |
| H1, CNN | as above | causal − offline: −0.012 [−0.038, 0.023] | not supported |
| H2 | The offline GBM loses less than the offline CNN from DS2 to INCART | Δ = −0.100 [−0.186, 0.045] | descriptive (the DS1 power check ruled out a verdict) |
| H3, GBM | 100 labelled patient beats raise macro-F1 (causal pipeline) | +0.186 [0.019, 0.272] | supported |
| H3, CNN | as above | +0.029 [0.001, 0.046] | supported |

H1 not supported means no evidence of a loss from going causal; losses of up to about 0.05 cannot be ruled out.

The plan was frozen before the test sets were touched and registered on OSF: [doi.org/10.17605/OSF.IO/JRH3P](https://doi.org/10.17605/OSF.IO/JRH3P). OSF holds the plan as frozen, which is the git tag `preregistration-frozen`. The clarifications written afterwards, each before the numbers it concerns, live in this repository, in the Deviations section of [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md). The test sets were evaluated once, and the run refuses to repeat.

## See it work

Two strips from patients the model never saw (MIT-BIH DS2), taken from the saved outputs of the final run; no new prediction was made. Each beat shows its annotated class, the served model's label and its conformal prediction set. ▼ marks a low-confidence beat (empty set), and shading marks a beat outside the range of the DS1 training beats. Each strip is the 10 s of its record with the most S beats.

![Ten seconds of DS2 record 210, the typical record, as the served causal CNN labelled it](reports/figures/strip_served_typical.png)

**A typical record.** Record 210 is the DS2 record whose causal-CNN macro-F1 is closest to the median over the 22 records (210 and 233 are equally close; the lower is taken). In these 10 s the model labels 14 of the 15 beats correctly. It flags 3 beats as low-confidence: a correct N, a correct S, and an S it calls V, which is also out of range.

![Ten seconds of DS2 record 232 as the served causal CNN labelled it](reports/figures/strip_served_232.png)

**The hardest record.** Record 232 holds 75 % of DS2's S beats (see Limitations). In these 10 s the model labels 13 of the 14 S beats N, 10 of them with the set {N}, a confident miss. The 4 beats with empty sets are flagged low-confidence, among them the one beat it labels S.

Run the API locally, or with Docker (the image has no PyTorch):

```bash
uv sync
uv run uvicorn ecg.api.app:app --port 8000
```

```bash
docker build -f docker/Dockerfile -t ecg-api .
docker run -p 8000:8000 ecg-api
```

Then send it a 30 s strip:

```bash
curl -X POST http://127.0.0.1:8000/v1/analyze -F files=@tests/fixtures/golden_mitdb_201.npy -F fs=360 -F units=mV
```

On Windows PowerShell, use `curl.exe` with the same arguments.

One beat of the response (probabilities rounded here). It shows the response format; this record was in the training data. The beat is annotated S, the model says S, but its prediction set is empty, so it is flagged:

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

The full response also has class counts, the share of out-of-range beats, notes, the model version, the latency and a disclaimer. Input: a `.npy` or one-column `.csv` in mV with `fs` (100 to 1000 Hz), or a WFDB `.hea` + `.dat` pair; at most 30 minutes. `GET /health`, `GET /version`, interactive docs at `/docs`. What the model is for and where it fails: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## How it works

```mermaid
flowchart LR
    A["ECG strip<br/>one lead"] --> B["R peaks<br/>XQRS"]
    B --> C["Causal filter<br/>and features"]
    C --> D["Beat windows<br/>and RR intervals"]
    D --> E["CNN ensemble<br/>15 members, ONNX"]
    E --> F["Conformal set<br/>and out-of-range flag"]
    F --> G["FastAPI<br/>JSON per beat"]
```

Everything a beat uses comes from the signal up to 0.45 s after its R peak: a forward-only filter, an amplitude scale from the previous 10 s, and RR intervals from earlier beats only. The full diagram, with training and evaluation, is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Repository map

```text
src/ecg/              the package: data, features, models, evaluation; python -m ecg <stage>
src/ecg/api/          the FastAPI service around the ONNX model
models/ecg_cnn_causal_v1/   the served model: ONNX graph and metadata
configs/default.yaml  paths, signal settings and model settings
results/              every committed table; index in results/README.md
reports/figures/      every figure; captions in docs/RESULTS.md
docs/                 results, pre-registration, model card, architecture, reproduce guide
tests/                unit, data and API tests, with two 30 s PhysioNet fixtures
docker/               the serving image
.github/workflows/    CI: lint, tests, Docker build and a smoke test on a golden strip
```

## Results

![DS2 macro-F1 of the four ensembles with the served causal CNN marked, and the H3 gains at k = 100](reports/figures/summary.png)

Macro-F1 over N, S, V, F on the test sets, 15-model ensembles, 95 % bootstrap intervals over records (DS2) or patients (INCART):

| Test set | GBM, offline | GBM, causal | CNN, offline | CNN, causal (served) |
|---|---|---|---|---|
| MIT-BIH DS2 (unseen patients) | 0.534 [0.480, 0.633] | 0.531 [0.480, 0.607] | 0.594 [0.520, 0.615] | **0.582 [0.530, 0.600]** |
| DS2, XQRS-detected beats | 0.527 [0.472, 0.621] | 0.520 [0.467, 0.596] | 0.589 [0.513, 0.609] | 0.574 [0.517, 0.593] |
| DS2 without record 202 | 0.529 [0.476, 0.624] | 0.528 [0.478, 0.603] | 0.600 [0.511, 0.620] | 0.587 [0.525, 0.607] |
| INCART (second hospital) | 0.684 [0.566, 0.745] | 0.681 [0.569, 0.731] | 0.643 [0.506, 0.698] | 0.615 [0.494, 0.684] |

Record 202 is the same man as DS1 record 201. INCART scoring higher is not evidence of better generalisation: its class mix and its hard beats differ. Source: `results/final/scores.csv`. Everything else, including the error analysis, the uncertainty results and a comparison with published work, is in [`docs/RESULTS.md`](docs/RESULTS.md).

<details>
<summary>Macro-F1 over N, S, V and per-class results</summary>

Macro-F1 over N, S, V (registered secondary metric):

| Test set | GBM, offline | GBM, causal | CNN, offline | CNN, causal |
|---|---|---|---|---|
| DS2 | 0.713 [0.640, 0.844] | 0.703 [0.637, 0.806] | 0.792 [0.693, 0.820] | 0.776 [0.707, 0.799] |
| INCART | 0.843 [0.683, 0.922] | 0.857 [0.710, 0.920] | 0.846 [0.665, 0.914] | 0.804 [0.645, 0.891] |

Per class on DS2 (Se = sensitivity, +P = positive predictive value):

| Ensemble | S Se / +P | V Se / +P | F-F1 |
|---|---|---|---|
| GBM, offline | 0.139 / 0.433 | 0.937 / 0.974 | 0.000 |
| GBM, causal | 0.140 / 0.304 | 0.939 / 0.955 | 0.015 |
| CNN, offline | 0.449 / 0.506 | 0.927 / 0.929 | 0.000 |
| CNN, causal | 0.399 / 0.467 | 0.948 / 0.900 | 0.000 |

</details>

<details>
<summary>Development results on DS1 (model selection only)</summary>

5-fold grouped cross-validation on the 22 DS1 patients, pooled out-of-fold beats, mean ± SD over 3 seeds. These numbers chose the models and say nothing about the test sets.

| Model | Pipeline | Macro-F1 (N,S,V,F) | Macro-F1 (N,S,V) |
|---|---|---|---|
| GBM | offline | 0.508 ± 0.009 | 0.677 ± 0.012 |
| GBM | causal | 0.515 ± 0.007 | 0.687 ± 0.010 |
| CNN | offline | 0.482 ± 0.020 | 0.642 ± 0.027 |
| CNN | causal | 0.458 ± 0.021 | 0.611 ± 0.028 |

The random beat split of DS1 (offline GBM, deliberately wrong) gives 0.948 ± 0.014. Details: [`docs/RESULTS.md`](docs/RESULTS.md#development-results-ds1-only).

</details>

<details>
<summary>Size and speed</summary>

On the development laptop's CPU (`results/development/benchmark.csv`). Both are 15-member causal ensembles; a strip's time covers XQRS, features and model.

| | Causal CNN (served) | Causal GBM |
|---|---|---|
| Size | 427,740 parameters; ONNX file 1.8 MB | 9,552 trees; 16.5 MB of model files |
| Model only, one beat (median / 95th percentile) | 0.92 / 1.19 ms | 22.2 / 23.3 ms |
| 30-minute record 101 (1,854 beats) | 6.2 s | 5.2 s |
| 30-minute record 215 (3,337 beats) | 17.9 s | 16.5 s |
| Peak memory, serving record 101 | 350 MB | 203 MB |

Most of a strip's time goes into the features: the template-correlation feature compares each beat with the median of all earlier beats, so the time grows with the square of the number of beats.

</details>

## Limitations

- **Not a medical device.** A research project; not for diagnosis.
- **F beats fail.** F-F1 is about 0 on DS2 for every model: most F beats in training come from one patient (record 208), and most in DS2 from another (record 213).
- **One record decides S on DS2.** Record 232 holds 75 % of DS2's S beats, and every model handles it badly.
- **Few patients.** 22 test patients in DS2 and 32 in INCART, so the intervals are wide.
- **Not fully real-time.** The R-peak detector (XQRS) filters the whole strip forwards and backwards, so it is not causal. A beat's label comes out only once the next beat has been detected.
- **No coverage guarantee on new patients.** Conformal coverage is promised only for beats like the DS1 calibration beats. On DS2 it reaches 0.913 overall but 0.12 for S beats.
- **The CNN may be under-trained.** It stopped early on most DS1 folds (best epoch 1–5).
- **The out-of-range flag is a check on four simple signals,** not a validated detector of distribution shift.

## Reproduce

Every table and figure comes from one `python -m ecg <stage>` command; [`docs/REPRODUCE.md`](docs/REPRODUCE.md) lists them, with setup for PowerShell and bash. Tests: `uv run pytest -q`.

## Data, licence and citation

The code is under the [MIT licence](LICENSE). The data is not included; it is downloaded from PhysioNet and stays under its own licence (Open Data Commons Attribution 1.0). If you use this work, please also cite the data:

- Moody G, Mark R. MIT-BIH Arrhythmia Database (version 1.0.0). PhysioNet (2005). https://doi.org/10.13026/C2F305
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology Magazine 20(3):45–50 (2001).
- St Petersburg INCART 12-lead Arrhythmia Database (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2V88N
- Pollard T, Moody BE, Lehman L, et al. PhysioNet as a global platform for biomedical research. Nature Health (2026). https://doi.org/10.1038/s44360-026-00096-z

To cite this project, use [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button).
