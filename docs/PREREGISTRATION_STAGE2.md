# Pre-registration, Stage 2: a record-RR fix tested on the MIT-BIH Supraventricular Arrhythmia Database

**Status: FINAL.** Laid out after OSF's Secondary Data Preregistration template. This file is committed on its own, registered on OSF and linked to the first registration (10.17605/OSF.IO/JRH3P) before any SVDB signal is read by a model. After that commit only the "Deviations" section at the bottom may change; each entry there gives its reason.

## Part 1. Study information

### Title
BeatShift Stage 2: a record-RR fix in a single registered test on the MIT-BIH Supraventricular Arrhythmia Database, with exploratory noise and training analyses on MIT-BIH DS1.

### Authors
Tejas Mogare.

### Why this study exists, and what it does not change
The RR fix registered here came from the error analysis of the first study, done after its DS2 and INCART results were seen. On DS2 record 232 most S beats are early compared with the recent beats but not compared with the record's median RR interval, because that median is itself an interval between S beats. The first registration rules out tuning anything after DS2 or INCART numbers are seen. This study keeps that rule:
- The fix defines new models (v2). The first study's models, numbers and verdicts stay as they are.
- The fix's one free value, the prematurity cut-off c, is fitted on MIT-BIH DS1 only, by the rule in Part 3. The value 0.9, which appears in the first study's DS2 analysis tables, is not used.
- The v2 models get a single registered test, on a database the project has not used before (SVDB).
- DS2 and INCART are never scored again, by any model.

A dated entry in the first registration's Deviations section (git commit `917b2e1`, 2026-12-21) records this plan before any v2 model was trained.

### Research question
Does a record RR reference that leaves out premature intervals improve S-beat-sensitive classification on a new database rich in supraventricular beats?

### Hypothesis
H4: on SVDB, the causal GBM with the B2 RR reference (`gbm_causal_rr2`) has a higher N, S, V macro-F1 than the registered causal GBM of the first study (`gbm_causal`).

## Part 2. Data description

### Datasets
- **Test:** MIT-BIH Supraventricular Arrhythmia Database (SVDB) 1.0.0, doi 10.13026/C2V30W, ODC-By 1.0. 78 half-hour two-lead records at 128 Hz with reference beat annotations.
- **Development:** MIT-BIH Arrhythmia Database, the 22 DS1 records, as in the first study.
- **Noise (exploratory study only):** MIT-BIH Noise Stress Test Database 1.0.0, the `bw`, `em` and `ma` noise records.

### Data identifiers and integrity
SVDB and NSTDB files were downloaded on 2026-12-21 and checked against PhysioNet's SHA-256 list. Their hashes are recorded in `data/manifest_stage2.json` (SHA-256 `1deac6d0d875508fd39761007fd3bad51c4e809ea9f1a0c8198ea45ccf19e874`). The first study's `data/manifest.json` is unchanged.

### Lead
The signal named `ECG1`, picked by name, in every record. PhysioNet does not say which body lead ECG1 is. It is not known to be MLII, the lead every model was trained on. This is a limitation of the test, fixed here before any SVDB result exists.

### Processing (unchanged from the first study's final evaluation)
- Resampling 128 → 360 Hz with `scipy.signal.resample_poly`; annotation indices moved to the nearest sample at 360 Hz.
- Beat symbols mapped to AAMI N, S, V, F, Q with the first study's map. Every SVDB beat symbol is in that map (checked by the label count). Q beats are predicted but not scored.
- The same edge rule (first and last beat, windows crossing the record edge, beats in the first 7 s), peak snapping, filters, and unusable-scale rule (a beat is dropped if its amplitude scale is not finite and positive or its window holds a non-finite value).
- Primary: reference beat positions. Secondary, descriptive: XQRS detections matched to reference beats within 150 ms, unmatched reference beats counted as missed.
- Resampling unit: the record. SVDB does not document which records share a subject, so each record is treated as its own subject.

## Part 3. Variables and models

### Models scored in the one run
Every ensemble is 15 members (5 DS1 folds × 3 seeds) with the first study's folds, seeds, early-stopping fold and ensemble rule (each member's logits divided by the ensemble's temperature, softmax, averaged; argmax is the class).

| Ensemble | Change from v1 | Temperature | Role |
|---|---|---|---|
| `gbm_causal` | none (first study) | registered there | H4 baseline |
| `gbm_causal_rr2` | B2 | 1.4329 | H4 |
| `gbm_offline` | none (first study) | registered there | descriptive |
| `gbm_offline_rr2` | B2 | 1.4699 | descriptive |
| `cnn_offline` | none (first study) | registered there | descriptive |
| `cnn_causal` (the served model) | none (first study) | registered there | descriptive |
| `cnn_causal_rr2` | B2 | 1.0898 | descriptive |
| `cnn_causal_train2` | B1 | 0.9686 | descriptive |
| `cnn_causal_train2_rr2` | B1 and B2 | 1.0834 | descriptive |

The first study's 60 model files are checked against the hashes in its registration. The 75 v2 member files (and the GBM members' provenance files) are checked against `results/stage2/frozen_v2.json` (SHA-256 `09bdb99f93a800beaa2f70dc270beab6d15e3649f010eb49d6482fbf8ab443a5`), which lists each file's SHA-256, each member's cut-off and each ensemble's temperature, fitted on its own pooled DS1 out-of-fold logits. The models were frozen from the code at commit `0bac8e97d49a7d412fa375868f9487255f4a9739`, and the freeze record was committed in `700fabe370d7ff07c46a6761a8cc48a56392a15f`.

### B2: the RR reference
`rr_prev_rec` = `rr_prev` / reference. In v1 the reference is the median of all the record's RR intervals (offline) or of the intervals so far, the current one included (causal). In B2 only intervals whose `rr_prev_local` (the interval over the mean of the last 10, itself included) is at least c enter that median. In the causal pipeline, before any interval qualifies, the v1 running median is used. Nothing else in the feature set changes.

c is chosen by Youden's J between DS1 N and S beats on `rr_prev_local` (S when below c), on the three training folds of each cross-validation round, the lowest value on ties. Each member uses the c of the round it was trained in:

| Round (scored fold) | c |
|---|---|
| 0 | 0.9133 |
| 1 | 0.9356 |
| 2 | 0.9159 |
| 3 | 0.9222 |
| 4 | 0.9223 |

Values rounded to 4 places; `results/stage2/frozen_v2.json` holds each member's exact value. The value fitted on all 22 DS1 records, 0.9146, is reported and not used.

### B1: the CNN training change
The v1 CNN keeps its best stop-fold epoch, which is early (epochs 1 to 8 for every fold and seed except one fold). A run that trained every fold for all 40 epochs (DS1, seed 0, both pipelines; MLflow `87fe442003934b10a4c94d45db9c3565`) logged the stop fold's measures per epoch, never the scored fold. The rule fixed before that run picked outcome (c), every stop measure peaking early while the training loss keeps falling, on 6 of 10 curves, exactly the pre-set majority of 6 (outcome (a) held on 2 and (b) on 1; a curve can meet more than one). The one change it allows was made: AdamW weight decay 1e-4 → 1e-2. No other change was tried.

### Measured variables
Reference AAMI class and each ensemble's predicted class, per scored beat.

## Part 4. Knowledge of data

### What was seen before this registration
- **SVDB:** file hashes; header fields (signal names, sampling rate, length); beat symbols counted per record (`results/stage2/svdb_label_counts.csv`, commit `7235645`). Beats the edge rule keeps: N 161,630, S 12,154, V 9,904, F 23, Q 79. S beats are in 73 of 78 records, 66 records have at least 10, and record 865, with 1,818 S beats, holds 15 % of them. The unusable-scale rule needs the signal, so the scored counts can be slightly lower. No SVDB signal sample has been read by any model, and no SVDB prediction, detection or score exists.
- **MIT-BIH DS1:** used for all development, as before. The DS1 results below are known.
- **MIT-BIH DS2 and INCART:** the first study's results are known; they motivated B2. They are not used here.

### DS1 results known at registration (exploratory)
DS1 grouped cross-validation, pooled out-of-fold, N, S, V macro-F1, mean ± SD over 3 seeds:

| Ensemble | v1 | v2 |
|---|---|---|
| GBM, causal (B2) | 0.687 ± 0.010 | 0.696 ± 0.001 |
| GBM, offline (B2) | 0.677 ± 0.012 | 0.676 ± 0.010 |
| CNN, causal (B2) | 0.611 ± 0.029 | 0.610 ± 0.021 |
| CNN, causal (B1) | 0.611 ± 0.029 | 0.611 ± 0.012 |
| CNN, causal (B1 and B2) | 0.611 ± 0.029 | 0.615 ± 0.021 |

Paired record-bootstrap differences on DS1 (seed-averaged out-of-fold ensembles): `results/stage2/ds1_paired.csv`. The noise study (plan `docs/NOISE_STUDY.md`, commit `effd5af`) is in `results/stage2/noise_scores.csv`.

## Part 5. Analyses

### Metric
N, S, V macro-F1, computed as the first study's secondary metric: pool all scored beats (reference class N, S, V or F) of all records into one 4 × 4 confusion matrix, compute F1 = 2TP / (2TP + FP + FN) for each class from that matrix, and take the unweighted mean of the N, S and V values. Predictions stay 4-class, so an N, S or V beat predicted as F is a miss for its class, and an F beat predicted as N, S or V is a false positive for that class. It is not an average of per-record scores. In a bootstrap resample the pool is the beats of the drawn records, a record drawn twice counting twice. 4-class macro-F1 (the same, F included), per-class sensitivity and positive predictive value, balanced accuracy and MCC are reported for every ensemble, on reference and on detected beats.

### Statistical model and inference criteria for H4
- Statistic: N, S, V macro-F1 of `gbm_causal_rr2` minus that of `gbm_causal`, on SVDB reference beats.
- Interval: 95 % percentile interval from 10,000 paired record resamples, seed 0 (both ensembles drawing the same records).
- **Supported** if the interval lies entirely above 0; **contradicted** if entirely below 0; **inconclusive** otherwise.
- Width rule: if the interval is wider than 0.10, H4 is descriptive only and gets no verdict. On DS1 out-of-fold predictions the same paired interval over the 22 records has width 0.023 (`results/stage2/ds1_paired.csv`), so the rule is not expected to bite on 78 records. The SVDB width cannot be known before the run, and the rule applies whatever it turns out to be.
- One verdict. Every other comparison (each v2 ensemble against its v1 one, the detected-beat results, per-record tables) is descriptive. SVDB results do not revisit H1, H2 or H3.

### Exclusions and missing data
Q beats are not scored. No record is left out for lacking a class: all its scored beats enter the pooled matrix. As in the first study's code, the macro mean covers the classes with at least one reference beat in the pool (the whole test set, or the whole resample); N, S and V are all present in the full SVDB pool. A resample whose statistic is undefined is dropped from the interval, and the number dropped is reported.

### Exploratory analyses on DS1 (no verdicts)
- B1 and B2 against v1 on DS1 cross-validation (Part 4).
- Noise study: the four v1 pipelines on DS1 with NSTDB noise at 24, 18, 12, 6 and 0 dB (plan `docs/NOISE_STUDY.md`).

### The run
`python -m ecg svdb-eval`, after this registration is live, at a commit after the one that freezes this file: the next commit writes the frozen commit's hash into the code (`FROZEN_PLAN_COMMIT` in `src/ecg/stage2/svdb_eval.py`). The run refuses to start unless this file matches the frozen commit, checks every model file and fitted value against its registered hash, saves every prediction with its SHA-256 before any score, and writes a run-once marker. A dry run on three DS1 records (`--dry-run`) checked beforehand that every member reproduces its own saved out-of-fold logits (`results/stage2/svdb_dryrun/run.json`). If a bug is found after the run, it is fixed, the run is repeated once, and both are reported under Deviations.

### After the run
A results note is added to the OSF project and linked from this registration. The registration itself is never edited.

## Links
- Code and releases: https://github.com/Alternateacc-1/beatshift
- Archive: Zenodo concept DOI 10.5281/zenodo.25113221
- First study: 10.17605/OSF.IO/JRH3P

## Deviations
### 2026-12-21: written after the SVDB run
1. **The run.** Registered on OSF as 10.17605/OSF.IO/FXTQJ (2026-12-21 06:03 UTC), then run at commit `95d7ac7` (MLflow `f93e9e704e084e0da810eed384d61876`). The run finished without an error and was not repeated.
2. **One V beat fewer than the registered count.** Part 4 gives 9,904 kept V beats; the run scored 9,903. The last annotation of record 860 (an N beat) is at sample 230,400 of a signal of 230,400 samples, one past its end. The evaluation, like the first study's, drops annotations outside the signal; the label count did not. So the V beat before it becomes the record's last beat, which the edge rule drops. Every other count matches. Nothing was changed because of this.
3. **Unusable-scale rule.** It dropped no beat.
