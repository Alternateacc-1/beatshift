# Results of the final evaluation

## What was run

The test sets were evaluated once, on 2026-12-11, by `python -m ecg final-eval` at commit `9d083c0` (MLflow run `dd86afc98d3948dd8ed9a01483ec23ed`, tag `evaluation=final-holdout`). The results are in `results/final/` (commit tagged `final-evaluation`).

Before that run:
- the analysis plan was frozen in [`docs/PREREGISTRATION.md`](PREREGISTRATION.md) (tag `preregistration-frozen`, commit `0b98ae1`);
- its clarifications (Deviations, 2026-12-11, points 1–12) were committed and pushed.

The run started from the pushed `main`. It checked the SHA-256 of all 60 frozen model files and the two DS1-fitted files, and the fitted temperatures, against the registered values. It did not stop, and it was not run again.

Scored beats:
- MIT-BIH DS2: 22 records, 49,491 beats.
- INCART: 75 records from 32 patients, 175,161 beats.

The edge rule dropped 214 DS2 beats and 733 INCART beats. The unusable-scale rule dropped none. Q beats (7 in DS2, 6 in INCART) were predicted but not scored.

Every interval is a 95 % percentile bootstrap interval from 10,000 resamples of whole records (DS2, seed 0) or whole patients (INCART, seed 1). The same draws are shared by every model within a test set, so comparisons within a set are paired. The intervals cover variation between patients, not between training seeds.

Undefined resamples:
- No resample left macro-F1 undefined.
- The F-F1 difference in H1 was undefined in 1 of the 10,000 DS2 resamples (a resample with no F beat).
- In a resample without some class, predictions of that class are not penalised: macro-F1 is the mean over the classes that are present. The phase 3 power check used the same rule.

## Main table

Macro-F1 over N, S, V and F (the primary metric):

| Test set | GBM, offline | GBM, causal | CNN, offline | CNN, causal |
|---|---|---|---|---|
| DS2 | 0.534 [0.480, 0.633] | 0.531 [0.480, 0.607] | 0.594 [0.520, 0.615] | 0.582 [0.530, 0.600] |
| DS2 without 202 | 0.529 [0.476, 0.624] | 0.528 [0.478, 0.603] | 0.600 [0.511, 0.620] | 0.587 [0.525, 0.607] |
| DS2 without 232 | 0.606 [0.537, 0.647] | 0.585 [0.513, 0.615] | 0.568 [0.505, 0.599] | 0.578 [0.522, 0.606] |
| DS2 without 213 | 0.540 [0.488, 0.645] | 0.530 [0.479, 0.611] | 0.601 [0.530, 0.620] | 0.585 [0.531, 0.604] |
| DS2, detected peaks | 0.527 [0.472, 0.621] | 0.520 [0.467, 0.596] | 0.589 [0.513, 0.609] | 0.574 [0.517, 0.593] |
| INCART | 0.684 [0.566, 0.745] | 0.681 [0.569, 0.731] | 0.643 [0.506, 0.698] | 0.615 [0.494, 0.684] |

Macro-F1 over N, S and V (pre-registered secondary metric):

| Test set | GBM, offline | GBM, causal | CNN, offline | CNN, causal |
|---|---|---|---|---|
| DS2 | 0.713 [0.640, 0.844] | 0.703 [0.637, 0.806] | 0.792 [0.693, 0.820] | 0.776 [0.707, 0.799] |
| DS2 without 202 | 0.705 [0.635, 0.832] | 0.698 [0.634, 0.801] | 0.800 [0.681, 0.827] | 0.783 [0.700, 0.809] |
| DS2 without 232 | 0.808 [0.716, 0.863] | 0.775 [0.680, 0.819] | 0.758 [0.673, 0.799] | 0.771 [0.697, 0.808] |
| DS2 without 213 | 0.721 [0.651, 0.859] | 0.706 [0.639, 0.815] | 0.801 [0.707, 0.826] | 0.781 [0.708, 0.805] |
| DS2, detected peaks | 0.703 [0.629, 0.827] | 0.690 [0.620, 0.793] | 0.785 [0.683, 0.813] | 0.766 [0.690, 0.790] |
| INCART | 0.843 [0.683, 0.922] | 0.857 [0.710, 0.920] | 0.846 [0.665, 0.914] | 0.804 [0.645, 0.891] |

Per class (point values; Se = sensitivity, +P = positive predictive value):

| Test set | Ensemble | S Se / +P | V Se / +P | F-F1 | ECE |
|---|---|---|---|---|---|
| DS2 | GBM, offline | 0.139 / 0.433 | 0.937 / 0.974 | 0.000 | 0.032 |
| DS2 | GBM, causal | 0.140 / 0.304 | 0.939 / 0.955 | 0.015 | 0.038 |
| DS2 | CNN, offline | 0.449 / 0.506 | 0.927 / 0.929 | 0.000 | 0.047 |
| DS2 | CNN, causal | 0.399 / 0.467 | 0.948 / 0.900 | 0.000 | 0.065 |
| INCART | GBM, offline | 0.803 / 0.509 | 0.886 / 0.951 | 0.205 | 0.066 |
| INCART | GBM, causal | 0.824 / 0.558 | 0.897 / 0.939 | 0.153 | 0.082 |
| INCART | CNN, offline | 0.730 / 0.565 | 0.893 / 0.934 | 0.032 | 0.077 |
| INCART | CNN, causal | 0.712 / 0.441 | 0.875 / 0.887 | 0.048 | 0.078 |

Accuracy is 0.94–0.98 in every row, because most beats are normal, so it is not used as a headline. Balanced accuracy, MCC and per-class FPR are in `results/final/scores.csv`.

**F beats fail on DS2 for every model.** F-F1 is 0.015 at best, because the four ensembles call 368–383 of the 388 DS2 F beats (95–99 %) normal (`reports/figures/confusion_ds2.png`). There are two reasons:
- F beats are rare, and in both halves of MIT-BIH they come mostly from one person. In training, 371 of the 413 scored DS1 F beats are from record 208. In the test set, 362 of the 388 DS2 F beats are from record 213.
- The models have therefore learned one patient's fusion beats, and those don't carry over to another patient's.

So the 4-class macro-F1 on DS2 is close to the mean of three working classes and a zero, and the N, S, V number shows the rest.

## H1: cost of causality (DS2)

Causal minus offline, paired on the same beats:

| Model | Macro-F1 difference | S-F1 difference | Largest class change | Verdict | S part |
|---|---|---|---|---|---|
| GBM | −0.004 [−0.048, 0.008] | −0.019 [−0.189, 0.002] | S | not supported | not supported |
| CNN | −0.012 [−0.038, 0.023] | −0.045 [−0.083, 0.057] | S | not supported | not supported |

There is no evidence of a loss from making the pipeline causal: for both models the macro-F1 interval includes 0.

This does not show that the causal pipeline performs as well. The intervals reach −0.048 (GBM) and −0.038 (CNN), so the data cannot rule out losses of up to about 0.05 in macro-F1.

The S part is not supported for either model. H1 itself is not supported (Deviations, point 12), and both S-F1 intervals also include 0. The S change is the largest of the four classes in both models, but the intervals are too wide to say more. Figure: `reports/figures/h1_h2_intervals.png`.

## H2: offline GBM versus offline CNN across test sets (descriptive)

The phase 3 power check made H2 descriptive, so it gives no verdict. Each drop is DS2 macro-F1 minus INCART macro-F1:

| | DS2 | INCART | Drop (DS2 − INCART) |
|---|---|---|---|
| GBM, offline | 0.534 | 0.684 | −0.149 |
| CNN, offline | 0.594 | 0.643 | −0.049 |

Δ = drop(GBM) − drop(CNN) = −0.100, 95 % interval [−0.186, 0.045], from independent record (DS2) and patient (INCART) bootstraps.

### INCART scores higher than DS2

All four ensembles score higher on INCART than on DS2. This should not be read as better generalisation. The two test sets differ in class mix and in how hard their ectopic beats are:
- **Class mix.** INCART has relatively more V beats (11 % of beats, against 6.5 % in DS2) and fewer S beats (1.1 % against 3.7 %).
- **Which beats are hard.** DS2's S beats are dominated by record 232, which every model handles badly (below). INCART's S beats are also concentrated: records I33 and I34, from one patient, hold 57.5 % of them (`results/class_counts_by_record.csv`). But INCART's S sensitivity is 0.71–0.82 for every ensemble, against 0.14–0.45 on DS2.
- **Data.** INCART was resampled from 257 Hz and its beat positions were placed by an algorithm. Its patient bootstrap has 32 units, against 22 records for DS2.

The comparison is between two different test problems. The same model scoring differently on them is expected.

## Sensitivity rows and leave-one-record-out

- **Without 202** (the same man as DS1 record 201): little change, at most 0.006.
- **Without 213** (93 % of DS2's F beats): little change, at most 0.007, because F stays near zero on the remaining 26 F beats.
- **Without 232** (75 % of DS2's S beats): the biggest change. The GBM goes up (offline 0.534 to 0.606) and the CNN goes slightly down (offline 0.594 to 0.568).
  - The CNN catches far more of 232's S beats than the GBM does (below). Removing the record therefore helps the GBM and takes away one of the CNN's better records.
  - Its S +P also falls without 232 (0.506 to 0.255), because the false S calls elsewhere then weigh more.

Leaving out one record at a time (`results/final/loro.csv`):
- Record 232 moves the offline GBM by +0.072 and the offline CNN by −0.026, more than any other record.
- Record 222 comes next, at −0.024 for the GBM.
- No other record moves any ensemble by more than 0.007.

`reports/figures/per_record_ds2.png` shows each record's macro-F1. `results/final/per_record.csv` has the beat counts and per-class Se and +P.

## Detected R peaks (DS2 only)

With XQRS detections in place of the reference annotations:
- 162 of the 49,491 scored beats (0.33 %) had no matching detection and counted as misses of their true class. 124 of these were V beats, mostly in records 210, 221 and 233.
- No matched detection was lost to the edge rule.
- There were 56 extra detections (1.1 per 1,000 reference beats); 28–43 of them, depending on the ensemble, were called V.

Macro-F1 changes by −0.005 to −0.011, and V sensitivity falls by 0.03–0.06, the only clear per-class change.

This shows the results are robust to the switch from annotated to detected peaks on DS2. It says nothing about INCART or about noisier recordings. Tables: `results/final/detected_peaks.csv`, `results/final/detected_extras.csv`.

## Calibration

Temperatures fitted on DS1 out-of-fold predictions were applied unchanged:
- ECE on DS2: 0.032–0.065.
- ECE on INCART: 0.066–0.082.

In the middle confidence range (0.5–0.9), accuracy is mostly above confidence. The models are somewhat under-confident there, and the effect is stronger on INCART. Most beats fall in the top bin, where accuracy exceeds confidence by at most 0.04. Figure: `reports/figures/reliability_test.png`; table: `results/final/reliability.csv`.

## Q beats

The 7 DS2 and 6 INCART Q beats were predicted N or V by every ensemble, and never S or F (`results/final/q_beats.csv`). They are not part of any score.

## Comparison with published results

Protocols differ between papers (class sets, leads, beat exclusions, operating points), so this is indicative only. Published DS2 F1 values:

| Study | Method | S-F1 | V-F1 |
|---|---|---|---|
| de Chazal et al. 2004 | linear discriminants, morphology + RR | 0.511* | 0.797* |
| Mondéjar-Guerra et al. 2019 | ensemble of SVMs, RR + morphology | 0.607* | 0.943* |
| Saenz-Cogollo & Agelli 2020 | random forest, small feature set | 0.731 | 0.909 |
| Alforja & Aban 2026 (preprint) | XGBoost, waveform + RR + context | 0.199 | 0.954 |
| This project, DS2 | GBM (offline, causal) | 0.210, 0.191 | 0.955, 0.947 |
| This project, DS2 | CNN (offline, causal) | 0.476, 0.430 | 0.928, 0.923 |

\* Computed from the reported Se and +P by Alforja & Aban.

V is the easier ectopic class in every study. S varies hugely between papers, and the GBM's S-F1 here is at the low end, close to the preprint's.

**Sanity check against the closest prior work.** Alforja & Aban (medRxiv preprint, 2026) report a best DS2 macro-F1 of 0.58 (95 % record bootstrap 0.49–0.67) for XGBoost. That is a 4-class mean over N, S, V and F, from reference annotations, lead MLII, the same four paced records excluded, and 5,000 record resamples. Without record 232 it rises to 0.63.

Ours, with the closest setup (gradient-boosted trees, offline features), is **0.534 [0.480, 0.633]**, and **0.606** without record 232.

The two are consistent:
- The preprint's value lies inside our interval, and the two intervals largely overlap.
- Their S-F1 (0.199) and V-F1 (0.954) are close to ours (0.210 and 0.955).
- Most of the gap in macro-F1 is F: they report F-F1 0.197, against 0 here, and 0.197 / 4 ≈ 0.05.

Our result is therefore consistent with the published level on DS2, and record 232 has a similarly large effect on it.

References: de Chazal P, O'Dwyer M, Reilly RB, IEEE TBME 51(7):1196–1206, 2004. Mondéjar-Guerra V et al., Biomed Signal Process Control 47:41–48, 2019. Saenz-Cogollo JF, Agelli M, Algorithms 13(4):75, 2020. Alforja EV, Aban JC. Timing and context features in machine learning classification of inter-patient ECG heartbeats on the MIT-BIH benchmark. medRxiv, 2026. https://www.medrxiv.org/content/10.64898/2026.10.04.26364683v1

## Error analysis

The tables come from `python -m ecg final-report` (MLflow run `7f3b29fa52524fd98efdeacc51176a76`, tag `evaluation=final-analysis`). That command reads only the saved outputs of the single run, plus the raw signal of record 232 for one strip. Tables are in `results/analysis/`, figures in `reports/figures/`.

### Record 232 and the S beats

Record 232 holds 1,377 of DS2's 1,831 scored S beats (75 %), and it decides the S results. The offline GBM calls only 0.4 % of them S. Its S sensitivity is 0.14 on the full DS2 and 0.55 without 232. The offline CNN calls 40 % of them S.

The RR features show why (`results/analysis/s_rr_ds2.csv`, `reports/figures/s_rr_ds2.png`):

| Beats | Number | Median RR / recent mean (`rr_prev_local`) | Median RR / record median (`rr_prev_rec`) | GBM calls S | CNN calls S |
|---|---|---|---|---|---|
| DS2 S beats, record 232 | 1,377 | 0.74 | 0.99 | 0.4 % | 39.7 % |
| DS2 S beats, other records | 454 | 0.67 | 0.65 | 54.8 % | 60.6 % |
| DS2 N beats | 44,066 | 1.00 | 1.01 | 0.7 % | 1.8 % |
| DS1 S beats (training) | 943 | 0.82 | 0.63 | | |

- **What normally marks an S beat.** An S beat normally comes early. Its preceding interval is short both against the recent beats and against the record's usual interval, and that is how the DS1 S beats look.
- **What is different in record 232.** 232's S beats are still early against the recent beats, but not against the record median. They make up most of the record, so the record's "usual" interval is itself an S-to-S interval.
- **What the GBM does.** Its errors are consistent with it relying on the record-normalised interval. This is a correlation in the table below, not a tested mechanism (there is no ablation). Even 232's S beats that are clearly early against the recent beats (`rr_prev_local` below 0.8, 989 beats) are almost all called N: sensitivity 0.5 %, against 68 % for the same bin in the other records (`results/analysis/s_by_rr_bin_ds2.csv`).
- **What the CNN does.** It sees the beat shape as well as the RR inputs, and it catches 46 % of that bin.

The preprint suggested that local-median RR normalisation may fail in such a record. It proposed two remedies: normalising per subject, or leaving ectopic intervals out of the median. Here the local ratio still marks 232's S beats as early, and the record-level ratio does not. That points to the second remedy, because a median that includes the S intervals is what hides them.

The ECG strip (`reports/figures/strip_232.png`) shows the 10 s of record 232 with the most S beats. It is a regular run of S beats, each called N by the offline GBM. Without an earlier normal rhythm to compare against, the run looks like a normal rhythm.

### The five worst records

These are the records with the most misclassified beats (`results/analysis/worst_records_ds2.csv`):

| Record | Beats | GBM errors (main confusion) | CNN errors (main confusion) |
|---|---|---|---|
| 232 | 1,773 | 1,372 (S as N: 1,362) | 831 (S as N: 796) |
| 213 | 3,237 | 506 (F as N: 361) | 519 (F as N: 361) |
| 222 | 2,473 | 300 (N as S: 236) | 467 (N as S: 442) |
| 219 | 2,144 | 86 (N as S: 72) | 150 (N as S: 134) |
| 210 | 2,637 | 63 (V as N: 15) | (not in the CNN's five) |
| 202 | 2,129 | (not in the GBM's five) | 207 (N as S: 177) |

Three kinds of error dominate:
- **S beats called N** (232).
- **F beats called N** (213).
- **N beats called S in records with atrial flutter or fibrillation** (222, 219, 202; all three have such episodes in their rhythm annotations). During these episodes, normal-labelled beats arrive at irregular intervals. Some of them come early enough to look like S beats on timing alone.

The CNN makes more of the third kind, which comes with its higher S sensitivity.

### The most confident errors

The gallery (`reports/figures/gallery_ds2.png`, `results/analysis/gallery_ds2_cnn_causal.csv`) shows the 12 misclassified DS2 beats with the highest confidence from the causal CNN, at most two per record. It uses the causal CNN because that model sees exactly the windows shown.

What it shows:
- **Most are S beats called N with near-certainty** (records 103, 232, 234, 219). Their QRS shape is normal, and their preceding RR interval is not short: RR / recent mean is 0.91–1.07. On one beat's shape and timing they are normal beats, and only the annotation (from rhythm context) says otherwise.
- **The two 213 F beats look like normal QRS complexes** with a slightly changed shape. The model has never seen this patient's fusion beats.
- **The two 210 V beats have an upright QRS of moderate width**, and their preceding interval is long (RR ratio 1.4 and 1.9), not short. Neither the timing nor an obviously wide shape marks them as ventricular.
- **One N beat in record 121 called V sits on a steep baseline drift**, so its window is dominated by the drift rather than the beat. That is a noise error.
- **Two 232 windows carry visible high-frequency noise.**

None of these errors comes from a broken input: the beats are well centred, and the windows are clean apart from the noise cases above. The model is confidently wrong when a single beat, with its timing, really does look like the wrong class.

## Files

| What | Where |
|---|---|
| All registered scores, with intervals | `results/final/scores.csv` |
| H1 and H2 rows | `results/final/h1.csv`, `results/final/h2.csv` |
| Per-record table, leave-one-record-out | `results/final/per_record.csv`, `results/final/loro.csv` |
| Detected peaks | `results/final/detected_peaks.csv`, `results/final/detected_extras.csv` |
| Edge and scale drops, Q beats, calibration bins | `results/final/drops.csv`, `results/final/q_beats.csv`, `results/final/reliability.csv` |
| Run record (hashes, seeds, commit, beat counts) | `results/final/run.json` |
| Error analysis tables | `results/analysis/` |
| Figures | `reports/figures/` |
