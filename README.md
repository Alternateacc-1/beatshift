# Inter-patient ECG heartbeat classification on MIT-BIH and INCART

Single-lead heartbeat classification (AAMI N/S/V/F) evaluated on patients the model has never seen (MIT-BIH DS2) and on a second hospital (INCART), instead of on a random beat split that leaks patients between training and test.

**Work in progress (v1).** Everything below comes from the training records (MIT-BIH DS1) only. The test sets (DS2 and INCART) have not been used for any prediction or score yet. They are evaluated once, after the models are frozen and the analysis plan is registered.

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

## Results so far (DS1 only)

### Why the split matters

The same LightGBM model on the same 22 DS1 patients (46 features: 6 RR-interval features and 40 beat-shape features). Only the way the beats are split changes.

| Evaluation | Model | Macro-F1 (N,S,V,F) | Macro-F1 (N,S,V) | S Se / +P | V Se / +P | Notes |
|---|---|---|---|---|---|---|
| Random beat split on DS1 (**deliberately wrong evaluation**) | GBM | 0.948 ± 0.014 | 0.966 ± 0.006 | 0.928 / 0.917 | 0.986 / 0.970 | patients leak between training and test |
| DS1 5-fold grouped CV | GBM | 0.508 ± 0.009 | 0.677 ± 0.012 | 0.220 / 0.194 | 0.892 / 0.810 | pooled out-of-fold beats; model selection only |

Macro-F1 over N, S, V, F is the primary metric; macro-F1 over N, S, V is shown next to it because F beats come mostly from one patient (below). Values are means ± SD over 3 training seeds (in the random-split row, each seed also draws a new split). Se = sensitivity, +P = positive predictive value. Confidence intervals that resample records come with the final evaluation. Sources: `results/leaky.csv`, `results/cv_gbm_offline.csv`.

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
```

`build-beats` needs both databases because it also builds the INCART class counts (the INCART download is about 795 MB). `preprocess-report` writes the edge-drop and peak-snapping tables; `rr-ablation` and `--no-augment` are DS1-only explorations. The CNN runs need a CUDA GPU (45 trainings take about 8 minutes on an RTX 3050 laptop GPU) and `scripts/env.ps1`, which sets the variable PyTorch needs for deterministic GPU results. Fold models are saved under `models/cv/`. Runs are logged to a local MLflow store (`mlflow.db`); open the viewer with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.
