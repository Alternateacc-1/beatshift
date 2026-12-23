# Results

These files are committed on purpose: they are the record of the registered runs, so every number in the README and in [`docs/RESULTS.md`](../docs/RESULTS.md) can be checked here without running anything. Each table also names the MLflow run that wrote it. [`docs/REPRODUCE.md`](../docs/REPRODUCE.md) lists the command behind every file.

## Files kept at the top level

These seven stay here because the pre-registration names them, or because frozen code reads them, by this path:

| File | What it holds |
|---|---|
| `folds.json` | the 5 record-grouped cross-validation folds on DS1 |
| `temperatures.json` | the fitted temperature of each model and pipeline |
| `conformal_thresholds.json` | the conformal thresholds q, fitted on DS1 (SHA-256 in the pre-registration) |
| `conformal_ds1.csv` | prediction-set statistics on DS1 at those thresholds |
| `ood_bands.json` | the DS1 percentile bands and the record limit X (SHA-256 in the pre-registration) |
| `ood_ds1_records.csv` | each DS1 record's out-of-range share, leave-one-record-out |
| `h2_power.csv` | the DS1 power check that made H2 descriptive |

## Folders

| Folder | What it holds | Test sets? |
|---|---|---|
| `dataset/` | class counts per set and per record, beats dropped at record edges, peak-snapping shifts | label counts only |
| `cv/` | DS1 5-fold grouped cross-validation, one file per model and pipeline (pooled, and `_folds` per fold) | no |
| `development/` | the deliberately wrong random split, the RR ablation, DS1 calibration, the out-of-range check on 100-beat runs, and the size and speed benchmark | no |
| `final/` | the one final evaluation on DS2 and INCART: scores, H1, H2, per record, leave-one-record-out, detected peaks, Q beats, reliability | yes, run once |
| `analysis/` | error analysis from the saved final-run outputs, the H3 per-class breakdown (added at review), and the counts added for the site | yes, saved outputs |
| `uncertainty/` | conformal coverage, abstaining and out-of-range flags on the saved final-run outputs, plus the DS1 reproduction check | yes, saved outputs |
| `h3/` | patient adaptation (H3): scores, verdicts, per record, the real k per record | yes, run once |
| `stage2/` | the later work: training curves and the noise study on DS1, the frozen v2 models' hashes, the registered SVDB test (`svdb/`) and its exploratory follow-up (`svdb_followup/`) | SVDB: run once; the follow-up reads saved outputs |

## Run markers

- `final/run.json` and `h3/run.json` record each one-time run: commit, MLflow run, seeds, temperatures, and the SHA-256 of every saved prediction file. Later stages check their inputs against these hashes.
- `final/scoring_started.json` was written after all final-run predictions were saved and just before the first metric was computed; it holds their SHA-256. `final/.done` marks the run as complete. `final-eval` refuses to start while `final/` holds any file.

Figures are in [`reports/figures/`](../reports/figures/), each shown with a one-line caption in [`docs/RESULTS.md`](../docs/RESULTS.md).
