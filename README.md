# Inter-patient ECG heartbeat classification on MIT-BIH and INCART

Single-lead heartbeat classification (AAMI N/S/V/F) evaluated on patients the model has never seen (MIT-BIH DS2) and on a second hospital (INCART), instead of on a random beat split that leaks patients between training and test.

**Work in progress.** The test sets (DS2 and INCART) were evaluated once, on 2026-12-11, after the models were frozen and the analysis plan was registered. The main result is below. Everything under "Development results" comes from the training records (MIT-BIH DS1) only.

## Data

| Set | Records | N | S | V | F | Q | Total |
|---|---|---|---|---|---|---|---|
| MIT-BIH DS1 (training) | 22 | 45,866 | 944 | 3,788 | 415 | 8 | 51,021 |
| MIT-BIH DS2 (test) | 22 | 44,259 | 1,837 | 3,221 | 388 | 7 | 49,712 |
| INCART (external test) | 75 (32 patients) | 153,704 | 1,960 | 20,011 | 219 | 6 | 175,900 |

Lead MLII (MIT-BIH) or II (INCART), picked by name. The four paced MIT-BIH records are excluded. Beats map to AAMI classes as in de Chazal et al. (2004); the DS1 and DS2 counts match the counts later papers report for this split. Source: `results/class_counts.csv`.

The first and last beat of each record are dropped, because one of their RR intervals is missing, and so are beats in the first 7 s, where the real-time (causal) filter has not yet settled and has no history to normalise against. Both pipelines score exactly the same beats (`results/edge_drops.csv`). Q beats are counted but neither trained on nor scored.

## Why a random beat split leaks

A half-hour record holds about 2,000 beats from one person, and that person's beats look very much alike. If beats are shuffled into training and test at random, almost every test beat has near-copies from the same patient in the training set. The model can then score well by recognising patients rather than heartbeat types, and the score says little about a new patient.

The honest setup keeps whole patients apart. Here, model selection uses 5-fold cross-validation on DS1 where each fold holds whole records, and the final test is on DS2, a separate set of patients (de Chazal et al. 2004). Records 201 and 202 come from the same man, so DS2 is also reported without record 202.

## Main result

The analysis plan was written and frozen before any test-set prediction: [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md), tag `preregistration-frozen`. The 60 frozen models (15 per ensemble) were checked by SHA-256 before the run. The full results, the error analysis and a comparison with published work are in [`docs/RESULTS.md`](docs/RESULTS.md).

**The same gradient-boosted-tree setup scores macro-F1 0.948 on a random beat split of DS1, and 0.534 [0.480, 0.633] on the unseen DS2 patients.** The CNN scores 0.594 [0.520, 0.615] on DS2.

Macro-F1 over N, S, V, F (primary metric):

| Evaluation | GBM, offline | GBM, causal | CNN, offline | CNN, causal |
|---|---|---|---|---|
| Random beat split of DS1 (**deliberately wrong**) | 0.948 ± 0.014 | — | — | — |
| DS1 5-fold grouped CV (model selection) | 0.508 ± 0.009 | 0.515 ± 0.007 | 0.482 ± 0.020 | 0.458 ± 0.021 |
| MIT-BIH DS2 (unseen patients) | 0.534 [0.480, 0.633] | 0.531 [0.480, 0.607] | 0.594 [0.520, 0.615] | 0.582 [0.530, 0.600] |
| DS2 without record 202 | 0.529 [0.476, 0.624] | 0.528 [0.478, 0.603] | 0.600 [0.511, 0.620] | 0.587 [0.525, 0.607] |
| INCART (second hospital) | 0.684 [0.566, 0.745] | 0.681 [0.569, 0.731] | 0.643 [0.506, 0.698] | 0.615 [0.494, 0.684] |

Macro-F1 over N, S, V (pre-registered secondary metric):

| Evaluation | GBM, offline | GBM, causal | CNN, offline | CNN, causal |
|---|---|---|---|---|
| Random beat split of DS1 (**deliberately wrong**) | 0.966 ± 0.006 | — | — | — |
| DS1 5-fold grouped CV (model selection) | 0.677 ± 0.012 | 0.687 ± 0.010 | 0.642 ± 0.027 | 0.611 ± 0.028 |
| MIT-BIH DS2 (unseen patients) | 0.713 [0.640, 0.844] | 0.703 [0.637, 0.806] | 0.792 [0.693, 0.820] | 0.776 [0.707, 0.799] |
| DS2 without record 202 | 0.705 [0.635, 0.832] | 0.698 [0.634, 0.801] | 0.800 [0.681, 0.827] | 0.783 [0.700, 0.809] |
| INCART (second hospital) | 0.843 [0.683, 0.922] | 0.857 [0.710, 0.920] | 0.846 [0.665, 0.914] | 0.804 [0.645, 0.891] |

How to read the tables:
- **DS1 rows** are means ± SD over 3 training seeds. The random split was run only for the offline GBM ("—").
- **Test-set rows** are the 15-model ensembles, with 95 % bootstrap intervals over whole records (DS2) or whole patients (INCART).
- Sources: `results/leaky.csv`, `results/cv_<model>_<pipeline>.csv` (DS1 rows) and `results/final/scores.csv` (test-set rows).

What the test sets show:
- **F (fusion) beats score about 0 on DS2 for every model.** 362 of DS2's 388 F beats come from one patient (record 213), and almost all F beats in training come from one other patient (record 208). The 4-class number on DS2 is therefore close to the mean of three working classes and a zero, which is why the N, S, V number is shown next to it.
- **Making the pipeline causal (real-time capable) shows no evidence of a loss (H1, not supported).**
  - The causal minus offline macro-F1 on DS2 is −0.004 [−0.048, 0.008] for the GBM and −0.012 [−0.038, 0.023] for the CNN.
  - Losses of up to about 0.05 cannot be ruled out.
  - The S-class part is not supported either.
- **INCART scores higher than DS2, but this is not evidence of generalisation.** The two test sets differ in class mix and in how hard their ectopic beats are; see `docs/RESULTS.md`. The pre-registered GBM-versus-CNN comparison across the two sets (H2) is descriptive: Δ = −0.100 [−0.186, 0.045], where Δ = drop(GBM) − drop(CNN) and drop = DS2 macro-F1 − INCART macro-F1.
- **One record decides the S results on DS2.**
  - Record 232 holds 75 % of DS2's S beats. Its S beats are early relative to the recent beats but not relative to the record's median interval, because they make up most of the record.
  - The GBM's S sensitivity is 0.14 on DS2 and 0.55 without 232. The offline CNN catches 40 % of 232's S beats.
- **Detected R peaks (XQRS) instead of annotated ones change DS2 macro-F1 by −0.005 to −0.011.**
- **Where the causal CNN's conformal sets reach their 0.90 target, they do so through N beats.** With one threshold for all classes, it covers 0.913 of DS2 beats and 0.941 of INCART beats, but S beats only 0.12 and 0.49 and F beats not at all; its worst units are DS2 record 232 (0.25) and INCART patient P31 (0.51). The offline CNN stays below 0.90 on both (0.868, 0.871). Coverage on new patients is not guaranteed, and these numbers are descriptive.
- **Abstaining on low-confidence beats (causal CNN): macro-F1 on the kept beats is higher on INCART (0.682 vs 0.615 on all beats) and unchanged on DS2 (0.583 vs 0.582).** Descriptive, with no paired interval.
- **The out-of-range flag gives no evidence of firing more on the external hospital.** It flags 3 of 22 DS2 records and 14 of 75 INCART records; the difference in flag rate is 0.05 [−0.14, 0.22].
- **A few labelled beats from the patient help (H3, supported at the registered k = 100 for both models).** GBM: macro-F1 +0.186 [0.019, 0.272], and record 232 is the largest source (without it +0.073 [0.011, 0.114], added at review, not registered). CNN: a small gain of +0.029 [0.001, 0.046], which comes almost entirely from record 232. The labelled beats are the patient's first 100 N, S, V or F beats after the 7 s warm-up, and the models are scored on the beats after minute 5 (`results/h3/`).

  ![Macro-F1 against the number of labelled beats](reports/figures/h3_f1_vs_k.png)
- **The GBM result is consistent with the closest prior work.** Alforja & Aban (medRxiv 2026) report DS2 macro-F1 0.58 (record bootstrap 0.49–0.67) for gradient-boosted trees, and 0.63 without record 232. Their 0.58 lies inside our interval, and without 232 the two are 0.63 and 0.606. Most of the gap is F: their F-F1 is 0.20, ours 0.

## Development results (DS1 only)

### Why the split matters

The same LightGBM model on the same 22 DS1 patients (46 features: 6 RR-interval features and 40 beat-shape features). Only the way the beats are split changes.

| Evaluation | Model | Macro-F1 (N,S,V,F) | Macro-F1 (N,S,V) | S Se / +P | V Se / +P | Notes |
|---|---|---|---|---|---|---|
| Random beat split on DS1 (**deliberately wrong evaluation**) | GBM | 0.948 ± 0.014 | 0.966 ± 0.006 | 0.928 / 0.917 | 0.986 / 0.970 | patients leak between training and test |
| DS1 5-fold grouped CV | GBM | 0.508 ± 0.009 | 0.677 ± 0.012 | 0.220 / 0.194 | 0.892 / 0.810 | pooled out-of-fold beats; model selection only |

Macro-F1 over N, S, V, F is the primary metric; macro-F1 over N, S, V is shown next to it because F beats come mostly from one patient (below). Values are means ± SD over 3 training seeds (in the random-split row, each seed also draws a new split). Se = sensitivity, +P = positive predictive value. Intervals that resample records are given for the test sets (main result above). Sources: `results/leaky.csv`, `results/cv_gbm_offline.csv`.

What the gap shows:
- Macro-F1 falls from 0.95 to 0.51 once patients are kept apart. Overall accuracy hardly moves (0.993 vs 0.946), because 90 % of beats are normal. That is why accuracy is not used as the headline.
- S beats (supraventricular) drop from 0.93 to 0.22 sensitivity. They look like normal beats and differ mainly in timing, which varies from patient to patient.
- F (fusion) beats score 0 in grouped CV. 371 of DS1's 413 scored F beats come from one patient (record 208). When that patient is held out, the model has seen only 31 F beats from other people. With the random split, the model has already seen that patient's F beats in training.

### Models and pipelines (DS1 grouped CV)

Two models: the LightGBM above, and a small 1D CNN (four convolution blocks on a 0.7 s beat window plus the RR features, about 28,500 parameters). Each runs in two pipelines:
- **offline**: zero-phase filtering and features that may use the whole record, including the next RR interval;
- **causal**: everything a beat uses comes from the signal up to 0.45 s after its R peak (forward-only filter, amplitude scale from the previous 10 s, RR intervals from earlier beats only), so it could run on a live monitor.

| Model | Pipeline | Macro-F1 (N,S,V,F) | Macro-F1 (N,S,V) | S Se / +P | V Se / +P |
|---|---|---|---|---|---|
| GBM | offline | 0.508 ± 0.009 | 0.677 ± 0.012 | 0.220 / 0.194 | 0.892 / 0.810 |
| GBM | causal | 0.515 ± 0.007 | 0.687 ± 0.010 | 0.240 / 0.242 | 0.842 / 0.841 |
| CNN | offline | 0.482 ± 0.020 | 0.642 ± 0.027 | 0.164 / 0.160 | 0.849 / 0.755 |
| CNN | causal | 0.458 ± 0.021 | 0.611 ± 0.028 | 0.187 / 0.203 | 0.766 / 0.630 |
| CNN, no augmentation | offline | 0.461 ± 0.016 | 0.615 ± 0.022 | 0.236 / 0.192 | 0.858 / 0.568 |

Pooled out-of-fold beats on DS1, means ± SD over 3 seeds; 15 models per row (5 folds × 3 seeds), every run deterministic. These numbers choose nothing about the test sets and say nothing about them. On DS1 the CNN does not beat the gradient-boosted trees, and it stops training early on most folds (best epoch 1–5), so it may be under-trained. Sources: `results/cv_<model>_<pipeline>.csv`.

### Calibration

Each model's probabilities are rescaled by one temperature T, fitted on its DS1 out-of-fold predictions: GBM 1.53 (offline) and 1.26 (causal), CNN 1.01 for both. The CNN was already close to calibrated. The calibration error on DS1 is in-sample (T was fitted on the same predictions), so it is shown only as a check; the honest figure comes from the test sets. Sources: `results/calibration.csv`, `reports/figures/reliability_ds1.png`.

### Is DS1 enough to compare the two models?

A record-level bootstrap of the GBM − CNN difference in macro-F1 on DS1 gives 0.026, 95 % interval [−0.013, 0.063]. The planned test-set comparison can only separate the models if this interval is narrow enough; it is not (√2 × width = 0.108 > 0.10), so the GBM-vs-CNN comparison on the test sets will be reported as descriptive, as the analysis plan says it must be in that case. Source: `results/h2_power.csv`.

## Reproduce

```powershell
. .\scripts\env.ps1
uv sync
uv run python -m ecg download mitdb
uv run python -m ecg download incartdb
uv run python -m ecg build-beats
uv run python -m ecg preprocess-report
uv run python -m ecg features
uv run python -m ecg cv --model gbm --pipeline offline
uv run python -m ecg cv --model gbm --pipeline causal
uv run python -m ecg leaky --model gbm
uv run python -m ecg rr-ablation --model gbm
uv run python -m ecg cv --model cnn --pipeline offline
uv run python -m ecg cv --model cnn --pipeline causal
uv run python -m ecg cv --model cnn --pipeline offline --no-augment
uv run python -m ecg calibrate
uv run python -m ecg power-check
uv run python -m ecg conformal
uv run python -m ecg ood
uv run python -m ecg final-eval
uv run python -m ecg final-report
uv run python -m ecg uncertainty --ds1-check
uv run python -m ecg uncertainty
uv run python -m ecg export
uv run python -m ecg ood-window-check
uv run python -m ecg benchmark
uv run python -m ecg h3
uv run python -m ecg h3-breakdown
uv run python -m ecg h3-figure
```

`final-eval` runs once: it refuses to start if `results/final/` already holds a run, and it checks every frozen model file against the hashes in the pre-registration before reading any test record (`--dry-run` runs the same code on DS1 records; `--preflight` builds the test-set features without any model). `final-report` builds the error-analysis tables and figures from the saved outputs of that run. `conformal` and `ood` fit the prediction-set thresholds and the out-of-range bands on DS1; `uncertainty` applies them to the saved outputs of the final run, and `--ds1-check` first confirms that the same code reproduces the DS1 values. `h3` also runs once (`--dry-run` runs it on three DS1 records): it adds each DS2 patient's first k labelled beats to the DS1 training beats, retrains the GBM and fine-tunes each CNN member's last layers, and scores the beats after minute 5. `h3-breakdown` and `h3-figure` build the per-class table and the figure from its saved predictions, without refitting. `build-beats` needs both databases because it also builds the INCART class counts (the INCART download is about 795 MB). `preprocess-report` writes the edge-drop and peak-snapping tables; `rr-ablation` and `--no-augment` are DS1-only explorations. The CNN runs need a CUDA GPU (45 trainings take about 8 minutes on an RTX 3050 laptop GPU) and `scripts/env.ps1`, which sets the variable PyTorch needs for deterministic GPU results. Fold models are saved under `models/cv/`. Runs are logged to a local MLflow store (`mlflow.db`); open the viewer with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

`export` checks the 15 frozen causal CNNs against the pre-registration hashes and writes them, with their RR scalers and temperature, as one ONNX graph (`models/ecg_cnn_causal_v1/`). `ood-window-check` looks at how the out-of-range rule behaves on 100-beat runs of DS1, and `benchmark` measures model size, latency and memory.

## Run the API

The service classifies the beats of an uploaded single-lead strip with the causal CNN. It is a research demo, not a medical device. What the model is for, how well it does and where it fails: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

```powershell
. .\scripts\env.ps1
uv sync
uv run uvicorn ecg.api.app:app --port 8000
```

Or with Docker (the image holds only the serving dependencies, no PyTorch):

```powershell
docker build -f docker/Dockerfile -t ecg-api .
docker run -p 8000:8000 ecg-api
```

Then, from another shell:

```powershell
curl.exe -X POST http://127.0.0.1:8000/v1/analyze -F files=@tests/fixtures/golden_mitdb_201.npy -F fs=360 -F units=mV
```

- **Input:** one `.npy` or one-column `.csv` file in mV with `fs` (100 to 1000 Hz, resampled to 360 Hz) and `units=mV`, or a WFDB `.hea` plus `.dat` pair, from which the lead is picked by name (`MLII`, then `II`, or the one given as `lead`). At most 20 MB and 30 minutes. NaN values or a flat line give a 422.
- **Output:** for each beat, its sample and time, the label (N, S, V or F), the calibrated probabilities, a conformal prediction set (always empty or one class) and a `low_confidence` flag; plus class counts, the share of out-of-range beats, notes, the model version, the latency and a disclaimer. Beats in the first 7 s of a strip are never classified.
- `GET /health` and `GET /version` (model and commit hashes, headline metrics). Interactive docs at `/docs`.
- Each request writes one JSON log line with sizes and timings, never the signal.

### Size and speed

On the development laptop's CPU (`results/benchmark.csv`, `python -m ecg benchmark`). Both models are the 15-member causal ensembles; the time for a strip covers the whole path (XQRS, features, model).

| | Causal CNN (served) | Causal GBM |
|---|---|---|
| Size | 427,740 parameters (15 x 28,516); ONNX file 1.8 MB | 9,552 trees, 142,557 leaves; 16.5 MB of model files |
| Model only, one beat (median / 95th percentile) | 0.92 / 1.19 ms | 22.2 / 23.3 ms |
| 30-minute DS1 record 101 (1,854 beats) | 6.2 s | 5.2 s |
| 30-minute DS1 record 215 (3,337 beats, the most in DS1) | 17.9 s | 16.5 s |
| 30 minutes at 220 bpm, synthetic (6,572 beats) | 72.3 s | 69.0 s |
| 30 minutes of Gaussian noise (5,085 detections) | 42.2 s | 40.0 s |
| Peak memory, serving record 101 in a fresh process with only the serving packages | 350 MB | 203 MB |

Almost all of a strip's time goes into the features, not the model: the template-correlation feature compares each beat with the median of all earlier beats of the strip, so the time grows with the square of the number of beats.
