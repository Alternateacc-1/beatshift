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

The first and last beat of each record are dropped, because one of their RR intervals is missing (`results/edge_drops.csv`). Q beats are counted but neither trained on nor scored.

## Why a random beat split leaks

A half-hour record holds about 2,000 beats from one person, and that person's beats look very much alike. If beats are shuffled into training and test at random, almost every test beat has near-copies from the same patient in the training set. The model can then score well by recognising patients rather than heartbeat types, and the score says little about a new patient.

The honest setup keeps whole patients apart. Here, model selection uses 5-fold cross-validation on DS1 where each fold holds whole records, and the final test is on DS2, a separate set of patients (de Chazal et al. 2004). Records 201 and 202 come from the same man, so DS2 is also reported without record 202.

## First results (DS1 only)

The same LightGBM model on the same 22 DS1 patients (46 features: 6 RR-interval features and 40 beat-shape features). Only the way the beats are split changes.

| Evaluation | Model | Macro-F1 (N,S,V,F) | Macro-F1 (N,S,V) | S Se / +P | V Se / +P | Notes |
|---|---|---|---|---|---|---|
| Random beat split on DS1 (**deliberately wrong evaluation**) | GBM | 0.953 ± 0.004 | 0.967 ± 0.005 | 0.917 / 0.922 | 0.991 / 0.978 | patients leak between training and test |
| DS1 5-fold grouped CV | GBM | 0.514 ± 0.003 | 0.685 ± 0.005 | 0.240 / 0.217 | 0.897 / 0.812 | pooled out-of-fold beats; model selection only |

Macro-F1 over N, S, V, F is the primary metric; macro-F1 over N, S, V is shown next to it because F beats come mostly from one patient (below). Values are means ± SD over 3 training seeds (in the random-split row, each seed also draws a new split). Se = sensitivity, +P = positive predictive value. Confidence intervals that resample records come with the final evaluation. Sources: `results/leaky.csv`, `results/cv_gbm.csv`.

What the gap shows:
- Macro-F1 falls from 0.95 to 0.51 once patients are kept apart. Overall accuracy hardly moves (0.994 vs 0.947), because 90 % of beats are normal. That is why accuracy is not used as the headline.
- S beats (supraventricular) drop from 0.92 to 0.24 sensitivity. They look like normal beats and differ mainly in timing, which varies from patient to patient.
- F (fusion) beats score 0 in grouped CV. 372 of DS1's 414 F beats come from one patient (record 208). When that patient is held out, the model has seen only 31 F beats from other people. With the random split, the model has already seen that patient's F beats in training.

## Reproduce

```powershell
. .\scripts\env.ps1
uv sync
uv run python -m ecg download mitdb
uv run python -m ecg download incartdb
uv run python -m ecg build-beats
uv run python -m ecg preprocess-report
uv run python -m ecg features
uv run python -m ecg cv --model gbm
uv run python -m ecg leaky --model gbm
uv run python -m ecg rr-ablation --model gbm
```

`build-beats` needs both databases because it also builds the INCART class counts (the INCART download is about 795 MB). `preprocess-report` writes the edge-drop and peak-snapping tables; `rr-ablation` is a DS1-only exploration (no RR, offline RR, causal RR features). Runs are logged to a local MLflow store (`mlflow.db`); open the viewer with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.
