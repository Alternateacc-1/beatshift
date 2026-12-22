# Architecture

From the PhysioNet download to the API. Boxes are modules in `src/ecg/`, `python -m ecg`
stages, or files; the dashed parts run once each: `final-eval` and then `h3` after the
pre-registration was frozen, and `svdb-eval` after the Stage 2 plan was frozen.

```mermaid
flowchart TD
    subgraph Data["Data (data/, git-ignored)"]
        DL["download<br/>data/download.py<br/>SHA-256 manifest"] --> REC["records.py<br/>lead by name (MLII / II)<br/>INCART 257 to 360 Hz"]
        REC --> LAB["labels.py<br/>AAMI N S V F Q"]
        LAB --> SPLIT["splits.py, beats.py<br/>DS1 / DS2 / INCART, 5 grouped folds on DS1"]
    end

    subgraph Train["Development: DS1 only"]
        SPLIT --> PRE["preprocess.py<br/>band-pass (offline or causal), edge rule,<br/>peak snap, amplitude scale, windows"]
        PRE --> FEAT["features.py<br/>RR and morphology features"]
        FEAT --> GBM["models/gbm.py<br/>LightGBM"]
        FEAT --> CNN["models/cnn.py + train.py<br/>1D CNN with RR branch"]
        GBM --> CV["cv.py<br/>5 folds x 3 seeds = 15 members per variant"]
        CNN --> CV
        CV --> CAL["calibrate.py<br/>temperature on DS1 out-of-fold logits"]
        CAL --> CONF["conformal.py<br/>marginal LAC q"]
        FEAT --> OOD["ood.py<br/>DS1 bands and limit X"]
    end

    subgraph Freeze["Frozen: models, hashes, temperatures, q, bands"]
        CAL --> FROZEN["models/cv/*, results/*.json<br/>SHA-256 in the pre-registration"]
        CONF --> FROZEN
        OOD --> FROZEN
    end

    subgraph Holdout["Once: final-eval on DS2 and INCART, then H3 on DS2"]
        FROZEN -.-> FE["final_eval.py<br/>eval_features.py + rpeaks.py (XQRS)<br/>evaluate.py, bootstrap.py"]
        FE -.-> RES["results/final/, results/uncertainty/"]
        FE -.-> H3["h3.py<br/>first k labelled beats per DS2 patient:<br/>GBM retrained, CNN heads fine-tuned"]
        H3 -.-> RESH3["results/h3/"]
    end

    subgraph Stage2["Stage 2 (stage2/): after the main evaluation"]
        FEAT --> V2["b1.py, b2.py<br/>v2 models on DS1: weight decay (B1),<br/>RR reference without premature beats (B2)"]
        NSTDB["NSTDB noise records"] --> NOISE["noise.py<br/>v1 models on DS1 with added noise"]
        V2 --> FREEZE2["freeze.py<br/>temperatures, cut-offs, SHA-256<br/>in the Stage 2 plan"]
        FREEZE2 -.-> SVDBE["svdb_eval.py<br/>v1 and v2 models, once, on SVDB (ECG1)"]
        FROZEN -.-> SVDBE
        SVDBE -.-> RESS["results/stage2/svdb/"]
        RESS --> FOLLOW["svdb_followup.py<br/>why H4 was inconclusive (exploratory)"]
    end

    subgraph Serve["Serving"]
        FROZEN --> EXP["export.py<br/>15 causal CNNs + RR scalers + T<br/>in one ONNX graph, parity check"]
        EXP --> ONNX["models/ecg_cnn_causal_v1/<br/>model.onnx + metadata.json"]
        ONNX --> API["api/app.py, api/inference.py<br/>FastAPI + onnxruntime"]
        UP["upload: .npy / .csv (mV, fs) or .hea + .dat"] --> API
        API --> STEPS["read lead, check, resample to 360 Hz<br/>XQRS (rpeaks.detect_peaks)<br/>eval_features.beat_features<br/>ONNX, conformal set, out-of-range flags"]
        STEPS --> OUT["JSON: per-beat label, probabilities,<br/>prediction_set, low_confidence,<br/>out_of_range, notes"]
        ONNX --> DOCKER["docker/Dockerfile<br/>python:3.12-slim, serve dependencies only"]
    end
```

The API reuses the exact functions the final evaluation used for detected peaks
(`rpeaks.detect_peaks`, `eval_features.beat_features`, `records.resample`); tests check this
by identity and pin those files to the commit of the final evaluation. The ONNX graph is
checked against `calibrate.ensemble_proba` on the frozen torch members, and two DS1 golden
snippets check the whole request path against values built without the API code.

The [project site](https://alternateacc-1.github.io/beatshift/) is a set of static pages: `python -m ecg site` builds them from `site/` and `report/numbers.json`, and its demo runs the same `model.onnx` in the browser.

Some code comments mention DECISIONS. That is the private development log, which is not part of this repository; the decisions that matter for the results are in `PREREGISTRATION.md` (including its Deviations) and `RESULTS.md`.
