# Reproduce

Every table and figure in this repository comes from one `python -m ecg <stage>` command. The committed files in `results/` and `reports/figures/` are the record of the runs that produced the reported numbers, so you can check any of them without running anything.

## Set up

Python 3.12 and [uv](https://docs.astral.sh/uv/). The training stages need a CUDA GPU for the CNN; everything else runs on a CPU.

```powershell
# PowerShell
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"   # deterministic GPU results (CNN training)
$env:ECG_DATA_DIR = "D:\ecg-data"          # optional: where data/ lives (default: ./data)
uv sync
```

```bash
# bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export ECG_DATA_DIR=/path/to/ecg-data      # optional
uv sync
```

If CNN training stops with a message about `scripts/env.ps1`, set `CUBLAS_WORKSPACE_CONFIG` as shown above: that script set it on the development machine and is not part of the repository.

Tests: `uv run pytest -q` (tests marked `data` need the PhysioNet records and are skipped without them; CI runs `-m "not data"`).

## Stages, in order

```powershell
uv run python -m ecg download mitdb
uv run python -m ecg download incartdb       # about 795 MB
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
uv run python -m ecg readme-figures
```

The 45 CNN trainings take about 8 minutes on an RTX 3050 laptop GPU, and `h3` about 3 hours. Fold models are saved under `models/cv/` (not committed). Runs are logged to a local MLflow store; open it with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Stage 2

Run after the stages above, in this order. `b1-cv` and `b2-cv` train on DS1 only.

```powershell
uv run python -m ecg download-stage2 nstdb
uv run python -m ecg b1-curves
uv run python -m ecg b1-cv
uv run python -m ecg b2-cv --model gbm --pipeline causal
uv run python -m ecg b2-cv --model gbm --pipeline offline
uv run python -m ecg b2-cv --model cnn --pipeline causal
uv run python -m ecg b2-cv --model cnn --pipeline causal --b1
uv run python -m ecg noise-study
uv run python -m ecg download-stage2 svdb
uv run python -m ecg svdb-labels
uv run python -m ecg stage2-freeze
uv run python -m ecg svdb-eval --dry-run     # DS1 records only
uv run python -m ecg svdb-eval               # run once
uv run python -m ecg svdb-followup
```

## Report, one-page summary and site

```powershell
uv run python -m ecg numbers                 # report/numbers.json
typst compile --root . report/main.typ beatshift_report.pdf
typst compile --root . report/one_page.typ beatshift_one_page.pdf
uv run python -m ecg site-data
uv run python -m ecg site                    # needs Node.js; writes .tools/site-build
```

The PDFs need [Typst](https://typst.app/) 0.15.1 and are attached to the release, not committed. `numbers` reads the local MLflow store for the rows with a mean ± SD, and `site-data` reads the saved predictions, so both need a full run first. Their outputs are committed, so the PDFs and the site can be built from a fresh clone. The two scripts that take pictures of the site (`site/draw-stills.mjs`, `site/draw-gif.mjs`) also need Playwright (1.66.1 used) and sharp (0.35.6 used); a build does not run them.

## Which command makes which result

**Run once.** `final-eval` and `h3` evaluate the test sets and refuse to start if `results/final/` or `results/h3/` already holds a run. `final-eval --force` allows one rerun after a bug fix, with both runs reported; it has not been used. Their `--dry-run` options run the same code on DS1 records only. Files marked *pinned* are named in the pre-registration and stay at the top of `results/`. `final-eval` and `uncertainty` refuse to run if the SHA-256 of `conformal_thresholds.json` or `ood_bands.json` differs from the registered value, and `final-eval` also checks the temperatures and the SHA-256 of all 60 frozen model files. Rerunning `build-beats`, `calibrate`, `power-check`, `conformal` or `ood` overwrites their pinned files without asking; `git diff results/` shows whether anything changed.

| Result | Command | Notes |
|---|---|---|
| `results/folds.json`, `results/dataset/class_counts*.csv` | `build-beats` | folds pinned; counts are labels only |
| `results/dataset/edge_drops.csv`, `snap_shifts_ds1.csv` | `preprocess-report` | |
| `results/cv/cv_<model>_<pipeline>[_noaug][_folds].csv` | `cv` | DS1 only |
| `results/development/leaky.csv` | `leaky` | deliberately wrong split, DS1 only |
| `results/development/rr_ablation.csv` | `rr-ablation` | DS1 only |
| `results/temperatures.json`, `results/development/calibration.csv`, `reports/figures/reliability_ds1.png` | `calibrate` | temperatures pinned |
| `results/h2_power.csv` | `power-check` | pinned |
| `results/conformal_thresholds.json`, `results/conformal_ds1.csv` | `conformal` | pinned |
| `results/ood_bands.json`, `results/ood_ds1_records.csv` | `ood` | pinned |
| `results/final/*` | `final-eval` | **run once** |
| `results/analysis/` (except `h3_breakdown.csv`); figures `confusion_ds2`, `per_record_ds2`, `reliability_test`, `h1_h2_intervals`, `s_rr_ds2`, `gallery_ds2`, `strip_232` | `final-report` | from the saved final-run outputs |
| `results/uncertainty/ds1_check.csv` | `uncertainty --ds1-check` | DS1 only |
| `results/uncertainty/` (the rest); figures `coverage_by_unit`, `abstain_curve`, `ood_shares` | `uncertainty` | from the saved final-run outputs |
| `models/ecg_cnn_causal_v1/model.onnx`, `metadata.json` | `export` | checks the frozen model hashes |
| `results/development/ood_window_check*.csv` | `ood-window-check` | DS1 only |
| `results/development/benchmark.csv` | `benchmark` | machine-dependent |
| `results/h3/*` | `h3` | **run once** |
| `results/analysis/h3_breakdown.csv` | `h3-breakdown` | from the saved H3 predictions |
| `reports/figures/h3_f1_vs_k.png` | `h3-figure` | |
| `results/stage2/b1_curves_*.csv`, `b1_choice.json` | `b1-curves` | DS1 only |
| `results/cv/stage2/*` | `b1-cv`, `b2-cv` | DS1 only |
| `results/stage2/b2_cutoffs.csv` | `b2-cv` | DS1 only |
| `results/stage2/noise_scores.csv`, `noise_curve.png` | `noise-study` | DS1 with added noise |
| `results/stage2/svdb_label_counts.csv` | `svdb-labels` | labels only |
| `results/stage2/frozen_v2.json`, `ds1_paired.csv` | `stage2-freeze` | pinned in the Stage 2 plan |
| `results/stage2/svdb_dryrun/*` | `svdb-eval --dry-run` | DS1 only |
| `results/stage2/svdb/*` | `svdb-eval` | **run once** |
| `results/stage2/svdb_followup/*` | `svdb-followup` | from the saved SVDB predictions (exploratory) |
| `report/numbers.json` | `numbers` | from the files above and MLflow |
| `site/data/*.json`, `site/drawn/*.json`, `results/analysis/site_counts.json` | `site-data` | from the recordings and the saved predictions; only the demo strips (DS1) are run through the served model |
| `site/stills/*.webp` | `node site/draw-stills.mjs` | pictures of the 3D scenes, taken from a served build with Playwright |
| `reports/figures/cards.gif` | `node site/draw-gif.mjs` | the cards scene, recorded the same way |
| figures `banner`, `hero`, `summary`, `strip_served_typical`, `strip_served_232`, `strip_typical_simple`, `strip_232_simple` | `readme-figures` | from committed results and the saved final-run outputs |

`build-beats` needs both databases because it also counts the INCART labels. `final-report`, `uncertainty`, `h3-breakdown` and `readme-figures` read saved outputs only and never run a model on the test sets.
