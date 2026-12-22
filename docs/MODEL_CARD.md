# Model card: ecg_cnn_causal_v1

Research demo. Not a medical device. Not for diagnosis.

## The served model

- **What it is:** the causal 1D CNN, an ensemble of 15 members (5 DS1 cross-validation folds × 3 training seeds). Each member is a small convolutional network on a 252-sample beat window (0.25 s before to 0.45 s after the R peak, at 360 Hz) with a branch for three RR-interval features. Each member's logits are divided by one temperature (T = 1.0129, fitted on DS1 out-of-fold predictions), passed through softmax, and the 15 probability vectors are averaged.
- **Files:** `models/ecg_cnn_causal_v1/model.onnx` (ONNX opset 18; the 15 members, their RR scalers, T, softmax and averaging in one graph) and `metadata.json` (SHA-256 of the ONNX file and of each frozen member, the frozen-model commit, the config and feature-settings hashes, q, the out-of-range bands and X, and the headline metrics). The ONNX output matches the frozen torch members run through the final evaluation's own code to within 2.4e-7.
- **Output:** for each beat, probabilities for the AAMI classes N (normal and bundle branch block), S (supraventricular ectopic), V (ventricular ectopic) and F (fusion), the most probable class, a conformal prediction set, a `low_confidence` flag and an `out_of_range` flag. Q (unclassifiable and paced) is never predicted.
- **Causal:** every input a beat uses comes from the signal up to 0.45 s after its R peak (forward-only filter, amplitude scale from the previous 10 s, RR intervals from earlier beats). A test (`tests/api/test_causality.py`) checks this through the served path with the R peaks held fixed. Two things still delay a label on a live signal:
  - The API's R-peak detector (XQRS) filters the whole uploaded strip forwards and backwards, so peak detection itself is not causal.
  - The last detected beat of a strip is always skipped, so a beat's label can only come out once the next beat has been detected and 0.51 s of signal follows its peak (the window plus the peak-snapping and shift margins), whichever comes later.
- **Warm-up:** no beat in the first 7 s of a strip is classified (5 s for the forward filter to settle, 2 s of settled history for the amplitude scale), and the first and last detected beats are skipped.

## Intended use

- Showing, on public research data, how a heartbeat classifier behaves on recordings kept out of its training, and how much of its confidence can be trusted.
- Teaching and research on inter-patient evaluation, calibration and conformal prediction.

## Not intended for

- Any diagnosis, triage, monitoring or alarm on real people.
- Paced rhythms (the four paced MIT-BIH records were excluded from training and testing).
- Leads other than MLII (MIT-BIH) or II (INCART). The one test on another lead is SVDB's `ECG1`, whose body lead PhysioNet does not state. Scores there were low ([below](#on-a-third-database-svdb)), and that test cannot tell how much is the lead and how much the patients.
- Inputs not in millivolts. `.npy` and `.csv` uploads must say `units="mV"`; WFDB uploads must have mV in the header.
- Q beats, or deciding whether a strip is an ECG at all.

## Data

| | MIT-BIH Arrhythmia Database 1.0.0 | St Petersburg INCART 12-lead Arrhythmia Database 1.0.0 |
|---|---|---|
| Source | PhysioNet (`mitdb`) | PhysioNet (`incartdb`) |
| Licence | Open Data Commons Attribution 1.0 | Open Data Commons Attribution 1.0 |
| Subjects | 47 subjects, 48 half-hour records; 44 used (paced 102, 104, 107, 217 excluded) | 32 patients, 75 half-hour records |
| Lead, rate | MLII, 360 Hz | II, 257 Hz, resampled to 360 Hz |
| Role | DS1 (22 records): training, model selection, calibration, conformal and out-of-range fitting. DS2 (22 records, 21 people not in training): test, one main evaluation, then H3 as a separate registered run | external test, scored in the one main evaluation |
| Beats N / S / V / F / Q | DS1 45,866 / 944 / 3,788 / 415 / 8; DS2 44,259 / 1,837 / 3,221 / 388 / 7 | 153,704 / 1,960 / 20,011 / 219 / 6 |

Known quirks: records 201 (DS1) and 202 (DS2) come from the same man, so DS2 is also reported without 202. DS2 record 100 was also run through the API twice by mistake, with no score computed ([Deviations](PREREGISTRATION.md#deviations)). Record 114 has its leads swapped, so leads are always picked by name. INCART beat labels were corrected by hand, but its beat positions were placed by an algorithm, so R peaks are snapped to the local maximum. Counts: `results/dataset/class_counts.csv`.

Two more PhysioNet databases were used in Stage 2, after this model was frozen. Neither trained it. Both are under the Open Data Commons Attribution 1.0 licence.

- **MIT-BIH Supraventricular Arrhythmia Database 1.0.0 (`svdb`):** 78 half-hour records, 128 Hz resampled to 360 Hz, signal `ECG1`. Beats N / S / V / F / Q: 162,340 / 12,198 / 9,943 / 23 / 79. One registered test ([plan](PREREGISTRATION_STAGE2.md)).
- **MIT-BIH Noise Stress Test Database 1.0.0 (`nstdb`):** its three noise records, added to DS1 signals in the noise study.

## Performance

From the one final evaluation (MLflow run `dd86afc98d3948dd8ed9a01483ec23ed`, `results/final/scores.csv`). Intervals are 95 % bootstrap intervals over records (DS2) or patients (INCART). "DS2, XQRS beats" scores each reference beat through the XQRS detection matched to it within 150 ms; the 162 reference beats with no kept detection count as missed. It is the row closest to what the API does. The others use the reference beat positions.

| Set | Beats | Macro-F1 (N, S, V, F) | Macro-F1 (N, S, V) | S Se / +P | V Se / +P | F Se |
|---|---|---|---|---|---|---|
| DS2 | 49,491 | 0.582 [0.530, 0.600] | 0.776 [0.707, 0.799] | 0.399 / 0.467 | 0.948 / 0.900 | 0.000 |
| DS2 without 202 | 47,362 | 0.587 [0.525, 0.607] | 0.783 [0.700, 0.809] | 0.388 / 0.518 | 0.948 / 0.913 | 0.000 |
| DS2, XQRS beats | 49,491 | 0.574 [0.517, 0.593] | 0.766 [0.690, 0.790] | 0.399 / 0.458 | 0.901 / 0.892 | 0.000 |
| INCART | 175,161 | 0.615 [0.494, 0.684] | 0.804 [0.645, 0.891] | 0.712 / 0.441 | 0.875 / 0.887 | 0.032 |

Calibration error (ECE, 15 bins): 0.065 on DS2, 0.078 on INCART.

### On a third database (SVDB)

SVDB was chosen because it is rich in S beats. This model was scored there in the registered Stage 2 test, unchanged (MLflow run `f93e9e704e084e0da810eed384d61876`, `results/stage2/svdb/scores.csv`; intervals over the 78 records).

| Set | Beats | Macro-F1 (N, S, V, F) | Macro-F1 (N, S, V) | S Se / +P | V Se / +P | F Se |
|---|---|---|---|---|---|---|
| SVDB | 183,710 | 0.468 [0.423, 0.514] | 0.624 [0.564, 0.685] | 0.186 / 0.624 | 0.892 / 0.488 | 0.000 |
| SVDB, XQRS beats | 183,710 | 0.457 [0.412, 0.504] | 0.610 [0.550, 0.671] | 0.190 / 0.605 | 0.794 / 0.465 | 0.000 |

These are its lowest macro-F1 scores on any test set. It misses about four in five S beats, and about half of the beats it calls V are not V. None of the three CNNs retrained in Stage 2 scored higher there, and the served model did not change ([RESULTS](RESULTS.md#stage-2-the-svdb-test-h4)). Prediction sets and the out-of-range flag were not evaluated on SVDB.

### With added noise

In the noise study, real recorded noise was added to the DS1 records and each beat was scored by fold models that did not train on its record (`results/stage2/noise_scores.csv`). The causal CNN's N, S, V macro-F1 (mean ± SD over 3 seeds) falls from 0.611 ± 0.029 on the clean signal to 0.528 ± 0.013 with electrode-motion noise at 6 dB and 0.485 ± 0.018 at 0 dB; muscle noise at 0 dB gives 0.451 ± 0.028. The out-of-range flag marks 68.5 % of beats at 6 dB of electrode motion. Beat positions came from the annotations, so beats missed or invented by the detector are not counted. The CNN was trained with Gaussian noise at 20–30 dB and baseline wander, so part of its robustness to mild noise was taught.

## Prediction sets and `low_confidence`

Marginal split-conformal (LAC) with α = 0.10, fitted on DS1 out-of-fold predictions: q = 0.4169, so a class enters the set when its probability is at least 1 − q = 0.583. Because 0.583 is above 0.5, a set is always **empty or a single class**. `low_confidence` is true when the set is empty: the model's top calibrated probability for the beat is below 0.583. Mondrian (per-class) sets were evaluated too but are not served.

All of the following were measured on reference beat positions, not on XQRS beats (`results/uncertainty/conformal.csv`, `abstain.csv`, MLflow run `e645b9311f8e46d09783966622452b1a`):

| | DS2 | DS2 without 202 | INCART |
|---|---|---|---|
| Beats flagged `low_confidence` | 6.2 % | 5.3 % | 5.1 % |
| Coverage, all beats (target 0.90) | 0.913 [0.846, 0.962] | 0.921 | 0.941 [0.910, 0.966] |
| True S beats: covered / empty set / single wrong class | 12.4 % / 61.8 % / 25.8 % | 12.0 % / 61.7 % / 26.4 % | 49.2 % / 38.0 % / 12.7 % |
| Macro-F1 of the unflagged beats (all beats) | 0.583 (0.582) | 0.581 (0.587) | 0.682 (0.615) |

So most missed S beats are flagged, but about a quarter of DS2's S beats get a confident wrong label. The flag is not an error detector, coverage is reached mostly through N beats, and coverage on new patients is not guaranteed.

## Out-of-range warning

A beat is out of range when its RR interval, amplitude scale, R amplitude or noise index lies outside the 0.5–99.5 percentile band of the DS1 beats. The limit X = 0.2193 is the 95th percentile of the DS1 records' out-of-range shares (leave-one-record-out). The API marks each beat (`out_of_range`) and always reports the share; it warns only when at least 100 beats were classified and the share exceeds X, and it says X was fitted on 30-minute recordings.

| | Records flagged | Record flag rate [95 % CI] |
|---|---|---|
| DS1 (leave-one-record-out) | 2 of 22 | 0.091 |
| DS2 | 3 of 22 | 0.136 [0.000, 0.273] |
| INCART | 14 of 75 (6 of 32 patients) | 0.187 [0.088, 0.293] |

DS2 and INCART rates were measured on reference beat positions (`results/uncertainty/ood_summary.csv`). On DS1, XQRS beats flag the same 2 of 22 records, and runs of 100 consecutive beats are flagged more often than whole records: 12.9 % of runs on reference beats, 15.1 % on XQRS beats (`results/development/ood_window_check.csv`), mostly in records 203, 205 and 207. It is a check on simple signals, not a validated detector of distribution shift.

## Known failure modes

- **S beats in rhythms where early beats are common.** DS2 record 232 holds 75 % of DS2's S beats; they are early relative to the recent beats but not to the record's typical interval. S sensitivity on DS2 is 0.40 and on SVDB 0.19. A follow-up on SVDB found that most S beats missed by the GBM (causal) were visibly early, so timing alone does not explain the misses ([RESULTS](RESULTS.md#why-h4-was-inconclusive-exploratory)).
- **F beats** are almost never recognised (F-F1 about 0 on DS2): F beats come mostly from one patient in each database (208 in DS1, 213 in DS2).
- **Noise.** XQRS finds "beats" in pure noise (5,085 in 30 minutes of Gaussian noise, `results/development/benchmark.csv`), and the model labels them. On 5 minutes of such noise every beat is out of range and the warning fires (a test checks this), but short or partly noisy strips can pass unwarned.
- **Detection errors.** Missed or extra XQRS detections change the RR features of the neighbouring beats; on DS2, V sensitivity drops from 0.948 (reference beats) to 0.901 (XQRS beats), and on SVDB from 0.892 to 0.794.
- **Possibly under-trained.** On DS1 the CNN stopped early on most folds (best epoch 1–5). Training longer did not help in Stage 2: a version with stronger weight decay scored the same on DS1 (0.611 ± 0.012 against 0.611 ± 0.029, N, S, V).
- **Different amplitude or lead.** Inputs not in mV, or from another lead, change the waveform the model sees.

## Patient adaptation (research only)

In the H3 study, adding a patient's first 100 labelled beats and fine-tuning the CNN's last layers raised DS2 macro-F1 by a small +0.029 [0.001, 0.046] for the causal CNN, almost all of it from one record (232); the retrained GBM gained +0.186 [0.019, 0.272]. The served model does not do this: it is the frozen CNN, unchanged, and it never learns from uploads (`docs/RESULTS.md`, "Patient adaptation (H3)").

## Serving limits

Uploads up to 20 MB, sent with a Content-Length header; `fs` a whole number from 100 to 1000 Hz (resampled to 360 Hz); at most 30 minutes; no NaN; a strip whose peak-to-peak is below 0.01 mV is refused as a flat line. On the development laptop's CPU a typical 30-minute record (DS1 101, 1,854 beats) takes about 6 s and the worst case measured (30 minutes at 220 bpm, 6,572 beats) about 72 s, because one feature's cost grows with the square of the number of beats; the model itself takes about 1 ms per beat. Peak memory 350 MB. Details: `results/development/benchmark.csv`. The Docker image lets uvicorn handle at most 4 requests at once and answers 503 beyond that. There is no limit on time per request, so a worst-case strip holds a CPU core for over a minute.
