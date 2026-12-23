# Results

Everything this project measured: the development results on MIT-BIH DS1, the one final evaluation on DS2 and INCART, the uncertainty and shift analysis, and patient adaptation (H3). The pre-registration refers to the project's phases: phase 3 = model selection on DS1 and the freeze; 4 = final evaluation; 5 = serving; 6 = H3; 7 = uncertainty and shift.

Contents:
- [Final evaluation: what was run](#what-was-run) and [main table](#main-table)
- [H1: cost of causality](#h1-cost-of-causality-ds2) and [H2: GBM versus CNN across test sets](#h2-offline-gbm-versus-offline-cnn-across-test-sets-descriptive)
- [Sensitivity rows](#sensitivity-rows-and-leave-one-record-out), [detected R peaks](#detected-r-peaks-ds2-only), [calibration](#calibration), [Q beats](#q-beats)
- [Comparison with published results](#comparison-with-published-results)
- [Error analysis](#error-analysis)
- [Uncertainty and shift](#uncertainty-and-shift-descriptive)
- [Patient adaptation (H3)](#patient-adaptation-h3)
- [Development results (DS1 only)](#development-results-ds1-only)
- [Stage 2: new models and a noise study (DS1 only)](#stage-2-new-models-and-a-noise-study-ds1-only-exploratory)
- [Stage 2: the SVDB test (H4)](#stage-2-the-svdb-test-h4)
- [Size and speed](#size-and-speed), [summary figures and strips](#summary-figures-and-strips) and [files](#files)

## What was run

The main evaluation on DS2 and INCART ran once, on 2026-12-11, by `python -m ecg final-eval` at commit `9d083c0` (MLflow run `dd86afc98d3948dd8ed9a01483ec23ed`, tag `evaluation=final-holdout`). The results are in `results/final/` (commit tagged `final-evaluation`).

Before that run:
- the analysis plan was frozen in [`docs/PREREGISTRATION.md`](PREREGISTRATION.md) (tag `preregistration-frozen`, commit `0b98ae1`);
- its clarifications (Deviations, 2026-12-11, points 1–12) were committed and pushed.

The run started from the pushed `main`. It checked the SHA-256 of all 60 frozen model files and the two DS1-fitted files, and the fitted temperatures, against the registered values. It did not stop, and it was not run again.

DS2 was used again after that run:
- H3 was a separate registered run on DS2 with its own models, also run once ([Patient adaptation](#patient-adaptation-h3)).
- The API was run twice on the start of DS2 record 100 by mistake, in a smoke test. The predicted labels were printed, but no score was computed and nothing was changed because of them.

The H3 rule is part of the frozen plan. Its later clarifications and the two smoke tests are recorded in the plan's [Deviations](PREREGISTRATION.md#deviations) section.

Scored beats:
- MIT-BIH DS2: 22 records (21 people not in training, plus record 202, the same man as DS1 record 201), 49,491 beats.
- INCART: 75 records from 32 patients, 175,161 beats.

The edge rule dropped 214 DS2 beats and 733 INCART beats. The unusable-scale rule dropped none. Q beats (7 in DS2, 6 in INCART) were predicted but not scored.

Every interval is a 95 % percentile bootstrap interval from 10,000 resamples of whole records (DS2, seed 0) or whole patients (INCART, seed 1). The same draws are shared by every model within a test set, so comparisons within a set are paired. The intervals cover variation between patients, not between training seeds.

Undefined resamples:
- No resample left macro-F1 undefined.
- The F-F1 difference in H1 was undefined in 1 of the 10,000 DS2 resamples (a resample with no F beat).
- In a resample without some class, predictions of that class are not penalised: macro-F1 is the mean over the classes that are present. The power check on DS1, before the freeze, used the same rule.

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

**F beats fail on DS2 for every model.** F-F1 is 0.015 at best, because the four ensembles call 368–383 of the 388 DS2 F beats (95–99 %) normal (`reports/figures/confusion_ds2.png`). Two things probably explain it:
- F beats are rare, and in both halves of MIT-BIH they come mostly from one person. In training, 371 of the 413 scored DS1 F beats are from record 208. In the test set, 362 of the 388 DS2 F beats are from record 213.
- The models may therefore have learned one patient's fusion beats, which don't carry over to another patient's. This was not tested.

So the 4-class macro-F1 on DS2 is close to the mean of three working classes and a zero, and the N, S, V number shows the rest.

![DS2 confusion matrices of the offline GBM and the offline CNN: beat counts (top) and shares of each true class (bottom)](../reports/figures/confusion_ds2.png)

*DS2 confusion matrices of the offline GBM and the offline CNN: beat counts (top) and shares of each true class (bottom).*

## H1: cost of causality (DS2)

Causal minus offline, paired on the same beats:

| Model | Macro-F1 difference | S-F1 difference | Largest class change | Verdict | S part |
|---|---|---|---|---|---|
| GBM | −0.004 [−0.048, 0.008] | −0.019 [−0.189, 0.002] | S | not supported | not supported |
| CNN | −0.012 [−0.038, 0.023] | −0.045 [−0.083, 0.057] | S | not supported | not supported |

There is no evidence of a loss from making the pipeline causal: for both models the macro-F1 interval includes 0.

This does not show that the causal pipeline performs as well. The intervals reach −0.048 (GBM) and −0.038 (CNN), so the data cannot rule out losses of up to about 0.05 in macro-F1.

The S part is not supported for either model. H1 itself is not supported (Deviations, point 12), and both S-F1 intervals also include 0. The S change is the largest of the four classes in both models, but the intervals are too wide to say more.

![The H1 differences (causal minus offline, macro-F1 and S-F1) and the H2 Δ, with their 95 % intervals](../reports/figures/h1_h2_intervals.png)

*The H1 differences (causal minus offline, macro-F1 and S-F1) and the H2 Δ, with their 95 % intervals.*

## H2: offline GBM versus offline CNN across test sets (descriptive)

The power check on DS1, done before the freeze, made H2 descriptive, so it gives no verdict. Each drop is DS2 macro-F1 minus INCART macro-F1:

| | DS2 | INCART | Drop (DS2 − INCART) |
|---|---|---|---|
| GBM, offline | 0.534 | 0.684 | −0.149 |
| CNN, offline | 0.594 | 0.643 | −0.049 |

Δ = drop(GBM) − drop(CNN) = −0.100, 95 % interval [−0.186, 0.045], from independent record (DS2) and patient (INCART) bootstraps.

### INCART scores higher than DS2

All four ensembles score higher on INCART than on DS2. This should not be read as better generalisation. The two test sets differ in class mix and in how hard their ectopic beats are:
- **Class mix.** INCART has relatively more V beats (11 % of beats, against 6.5 % in DS2) and fewer S beats (1.1 % against 3.7 %).
- **Which beats are hard.** DS2's S beats are dominated by record 232, which every model handles badly (below). INCART's S beats are also concentrated: records I33 and I34, from one patient, hold 57.5 % of them (`results/dataset/class_counts_by_record.csv`). But INCART's S sensitivity is 0.71–0.82 for every ensemble, against 0.14–0.45 on DS2.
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

`results/final/per_record.csv` has the beat counts and per-class Se and +P.

![Macro-F1 of each DS2 record for the four ensembles](../reports/figures/per_record_ds2.png)

*Macro-F1 of each DS2 record for the four ensembles.*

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

In the middle confidence range (0.5–0.9), accuracy is mostly above confidence. The models are somewhat under-confident there, and the effect is stronger on INCART. Most beats fall in the top bin, where accuracy exceeds confidence by at most 0.04. Table: `results/final/reliability.csv`.

![Reliability diagrams on DS2 and INCART after temperature scaling, one panel per ensemble](../reports/figures/reliability_test.png)

*Reliability diagrams on DS2 and INCART after temperature scaling, one panel per ensemble.*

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

The RR features show why (`results/analysis/s_rr_ds2.csv`):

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

![rr_prev_local (the RR interval over the mean of the last 10) for record 232's S beats, the other DS2 S beats and the DS2 N beats](../reports/figures/s_rr_ds2.png)

*rr_prev_local (the RR interval over the mean of the last 10) for record 232's S beats, the other DS2 S beats and the DS2 N beats.*

The preprint suggested that local-median RR normalisation may fail in such a record. It proposed two remedies: normalising per subject, or leaving ectopic intervals out of the median. Here the local ratio still marks 232's S beats as early, and the record-level ratio does not. That points to the second remedy, because a median that includes the S intervals is what hides them.

*Update (2026-12-21): the second remedy was built (B2) and tested on a new database, SVDB, under its own registration. The result was inconclusive: [H4](#h4-does-the-b2-reference-help-the-causal-gbm). The pattern seen in 232 turned out to be rare there ([follow-up](#why-h4-was-inconclusive-exploratory)).*

The ECG strip below shows the 10 s of record 232 with the most S beats. It is a regular run of S beats, each called N by the offline GBM. Without an earlier normal rhythm to compare against, the run looks like a normal rhythm.

![The 10 s of record 232 with the most S beats: upper letters are the annotated class, lower letters the offline GBM's prediction, x marks an error](../reports/figures/strip_232.png)

*The 10 s of record 232 with the most S beats: upper letters are the annotated class, lower letters the offline GBM's prediction, x marks an error.*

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

The gallery (`results/analysis/gallery_ds2_cnn_causal.csv`) shows the 12 misclassified DS2 beats with the highest confidence from the causal CNN, at most two per record. It uses the causal CNN because that model sees exactly the windows shown.

What it shows:
- **Most are S beats called N with near-certainty** (records 103, 232, 234, 219). Their QRS shape is normal, and their preceding RR interval is not short: RR / recent mean is 0.91–1.07. On one beat's shape and timing they are normal beats, and only the annotation (from rhythm context) says otherwise.
- **The two 213 F beats look like normal QRS complexes** with a slightly changed shape. The model has never seen this patient's fusion beats.
- **The two 210 V beats have an upright QRS of moderate width**, and their preceding interval is long (RR ratio 1.4 and 1.9), not short. Neither the timing nor an obviously wide shape marks them as ventricular.
- **One N beat in record 121 called V sits on a steep baseline drift**, so its window is dominated by the drift rather than the beat. That is a noise error.
- **Two 232 windows carry visible high-frequency noise.**

None of these errors comes from a broken input: the beats are well centred, and the windows are clean apart from the noise cases above. The model is confidently wrong when a single beat, with its timing, really does look like the wrong class.

![The 12 most confident errors of the causal CNN on DS2, at most two per record, each titled with its true and predicted class](../reports/figures/gallery_ds2.png)

*The 12 most confident errors of the causal CNN on DS2, at most two per record, each titled with its true and predicted class.*

### Counts added for the site

Counted on 2026-12-22 and 2026-12-23 from the saved predictions of the two registered runs (the final evaluation and H3), for the project site. No model was run on a test set, nothing was scored again, and no number elsewhere in this file changed. These counts were not registered. Source: `results/analysis/site_counts.json`.

The served causal CNN on DS2, true type down and predicted type across (abstentions counted by their top class):

| True type | said N | said S | said V | said F | found | right when said | scored beats |
|---|---|---|---|---|---|---|---|
| N | 43,181 | 791 | 93 | 1 | 98 % | 97 % | 44,066 |
| S | 863 | 730 | 237 | 1 | 40 % | 47 % | 1,831 |
| V | 127 | 39 | 3,040 | 0 | 95 % | 90 % | 3,206 |
| F | 378 | 2 | 8 | 0 | 0 % | 0 % | 388 |

| What was counted | Model | Count |
|---|---|---|
| True S beats of DS2 marked unsure | CNN, causal | 62 % (1,131 of 1,831) |
| True S beats of DS2 given a wrong label without being marked unsure | CNN, causal | 26 % (473 of 1,831) |
| S beats of DS2 missed, and those of record 232 among them | CNN, causal | 1,101 and 945 |
| F beats of DS2, and those of record 213 among them | | 388 and 362 |
| Record 232 after minute 5: S beats found before adaptation (k = 0) | GBM, causal | 8 of 1,166 |
| Record 232 after minute 5: S beats found after adaptation (k = 100) | GBM, causal | 1,046 of 1,166 |
| Record 232 after minute 5: other beats called S before adaptation | GBM, causal | 0 of 318 |
| Record 232 after minute 5: other beats called S after adaptation | GBM, causal | 1 of 318 |

How early the S beats of DS2 look after minute 5, by two inputs of the causal GBM (medians). The [table above](#record-232-and-the-s-beats) gives the offline inputs over whole recordings.

| Beats | Number | RR / mean of the last ten (`causal_rr_prev_local`) | RR / running median (`causal_rr_prev_rec`) |
|---|---|---|---|
| Record 232 | 1,166 | 0.75 | 1.00 |
| Other DS2 records | 441 | 0.67 | 0.63 |

The mistakes of the served causal CNN on DS2 by record (2,540 of 49,491 scored beats, so 95 % are right; answering N every time would be right on 89 %), and the minute of each record that the results page draws. It is the minute whose share of mistakes is closest to that of the whole record (`src/ecg/site_pages.py`); only the minute of record 210 is fixed, by the strip the page opens on. Records 232, 222, 213, 202 and 219 hold 89 % of the mistakes. 11 of the 22 minutes have none.

| Record | Mistakes | Scored beats | Minute drawn from | Mistakes in it | Beats in it |
|---|---|---|---|---|---|
| 100 | 3 | 2,263 | 138 s | 0 | 75 |
| 103 | 3 | 2,075 | 1,389 s | 0 | 67 |
| 105 | 31 | 2,557 | 768 s | 1 | 83 |
| 111 | 2 | 2,115 | 1,718 s | 0 | 76 |
| 113 | 9 | 1,787 | 1,049 s | 0 | 59 |
| 117 | 2 | 1,528 | 1,604 s | 0 | 51 |
| 121 | 4 | 1,855 | 1,655 s | 0 | 71 |
| 123 | 3 | 1,511 | 703 s | 0 | 50 |
| 200 | 54 | 2,589 | 439 s | 2 | 83 |
| 202 | 242 | 2,129 | 1,526 s | 14 | 122 |
| 210 | 50 | 2,637 | 1,599.72 s | 2 | 89 |
| 212 | 0 | 2,737 | 570 s | 0 | 94 |
| 213 | 456 | 3,237 | 1,562 s | 15 | 106 |
| 214 | 33 | 2,250 | 258 s | 1 | 70 |
| 219 | 131 | 2,144 | 1,083 s | 4 | 65 |
| 221 | 5 | 2,417 | 458 s | 0 | 80 |
| 222 | 476 | 2,473 | 562 s | 15 | 78 |
| 228 | 5 | 2,043 | 297 s | 0 | 73 |
| 231 | 11 | 1,563 | 1,523 s | 0 | 62 |
| 232 | 946 | 1,773 | 1,432 s | 31 | 58 |
| 233 | 24 | 3,066 | 1,602 s | 1 | 101 |
| 234 | 50 | 2,742 | 786 s | 1 | 92 |

| What was counted | Model | Count |
|---|---|---|
| S beats of record 232 found | CNN, causal | 31 % (432 of 1,377; 69 % missed) |
| S beats of the other DS2 records found | CNN, causal | 66 % (298 of 454; 34 % missed) |
| Median gap before the N beats and the S beats of record 100 | | 0.80 s and 0.60 s |
| Median gap before the S beats of record 232 | | 0.73 s |

The strips of early beats start at 1,441.273 s of record 100 and 1,346.5 s of record 232. They were picked by eye: in the first an S beat comes after 0.59 s, close to that record's median, and in the second the network finds 3 of 9 S beats, close to its share in the whole record.

One of the 15 networks (`fold0_seed0`, trained on folds 2, 3 and 4, record 119 among them) on two beats of training record 119. The filters are numbers 10, 1 and 4 of its 16 first-layer filters, counted from 0. This is the only model that was run for this section.

| What was read off | V beat | N beat |
|---|---|---|
| Strongest reaction of filter 10 | 3.53 | 3.27 |
| Strongest reaction of filter 1 | 3.44 | 2.84 |
| Strongest reaction of filter 4 | 2.45 | 0.61 |
| Gap before the beat, and mean of the last ten gaps | 0.55 s and 0.91 s | |
| Its answer for N / S / V / F | 0.000 / 0.010 / 0.989 / 0.000 | |

F1 of each beat type behind the scores the site draws as circles. Every beat type owns an equal part of a circle and fills its F1 of it, so the filled part of the whole circle is macro-F1. DS1 rows are means over three seeds. No new scores: `results/development/leaky.csv`, `results/cv/`, `results/final/scores.csv`, `results/analysis/h3_breakdown.csv` and `results/stage2/svdb/scores.csv` already held them.

| Test | Model | N | S | V | F |
|---|---|---|---|---|---|
| DS1, beats shuffled | GBM, offline | 0.9970 | 0.9220 | 0.9783 | 0.8955 |
| DS1, grouped CV | GBM, offline | 0.9754 | 0.2064 | 0.8489 | 0.0000 |
| DS1, grouped CV | CNN, causal | 0.9647 | 0.1788 | 0.6882 | 0.0000 |
| DS2 | GBM, offline | 0.9724 | 0.2101 | 0.9553 | 0.0000 |
| DS2 | GBM, causal | 0.9703 | 0.1915 | 0.9465 | 0.0152 |
| DS2 | CNN, offline | 0.9722 | 0.4757 | 0.9280 | 0.0000 |
| DS2 | CNN, causal | 0.9746 | 0.4303 | 0.9235 | 0.0000 |
| INCART | GBM, offline | 0.9892 | 0.6229 | 0.9173 | 0.2049 |
| INCART | GBM, causal | 0.9879 | 0.6656 | 0.9175 | 0.1533 |
| INCART | CNN, offline | 0.9884 | 0.6372 | 0.9128 | 0.0321 |
| INCART | CNN, causal | 0.9856 | 0.5447 | 0.8810 | 0.0478 |
| SVDB | GBM, offline | 0.9676 | 0.3499 | 0.8125 | 0.0000 |
| SVDB | GBM, causal | 0.9631 | 0.3009 | 0.8294 | 0.0000 |
| SVDB | GBM, causal, B2 | 0.9619 | 0.2936 | 0.8308 | 0.0000 |
| SVDB | CNN, causal | 0.9540 | 0.2864 | 0.6310 | 0.0000 |
| DS2 after minute 5, k = 0 | GBM, causal | 0.9612 | 0.2004 | 0.9367 | 0.2238 |
| DS2 after minute 5, k = 100 | GBM, causal | 0.9825 | 0.7280 | 0.9586 | 0.3971 |
| DS2 after minute 5, k = 0 | CNN, causal | 0.9728 | 0.5641 | 0.9431 | 0.0000 |
| DS2 after minute 5, k = 100 | CNN, causal | 0.9774 | 0.6702 | 0.9474 | 0.0000 |

## Uncertainty and shift (descriptive)

These numbers come from `python -m ecg uncertainty` (MLflow run `e645b9311f8e46d09783966622452b1a`), as registered in the pre-registration ("Uncertainty and distribution shift") and clarified in its Deviations point 13, which was committed and pushed before any of them was computed. The stage reads only the saved outputs of the final run, each checked against its SHA-256 in `results/final/run.json`, and the two DS1-fitted files. Nothing was refitted and no new prediction was made. The same code run on DS1 (`python -m ecg uncertainty --ds1-check`, MLflow run `6f0e1f52df9545b18ad294f2fb998281`) reproduces the frozen DS1 thresholds, bands and tables exactly. Two descriptive additions were made after the first uncertainty results had been seen, during review: the split of missed beats into empty and wrong single-class sets, and the per-class numbers at the registered abstain point. Neither is registered, and neither changes a registered number.

All of this is descriptive. Split conformal prediction promises coverage only for beats exchangeable with the calibration beats (DS1 out-of-fold). New patients and a new hospital are not, so no number below is a guarantee.

### Conformal prediction sets

Target coverage is 0.90. Marginal LAC (one threshold for all classes) is primary; Mondrian LAC (one threshold per class) is secondary.

| Set | Model | Method | Coverage [95 % CI] | N | S | V | F | Mean set size | Multi-class sets |
|---|---|---|---|---|---|---|---|---|---|
| DS2 | causal CNN | marginal | 0.913 [0.846, 0.962] | 0.956 | 0.124 | 0.882 | 0.000 | 0.94 | 0 % |
| DS2 | causal CNN | Mondrian | 0.938 [0.894, 0.976] | 0.932 | 1.000 | 0.984 | 1.000 | 2.76 | 99.5 % |
| DS2 | offline CNN | marginal | 0.868 [0.790, 0.932] | 0.917 | 0.038 | 0.774 | 0.000 | 0.89 | 0 % |
| DS2 | offline CNN | Mondrian | 0.896 [0.823, 0.955] | 0.887 | 0.999 | 0.945 | 0.992 | 2.62 | 97.5 % |
| DS2 without 202 | causal CNN | marginal | 0.921 [0.852, 0.970] | 0.967 | 0.120 | 0.882 | 0.000 | 0.95 | 0 % |
| DS2 without 202 | offline CNN | marginal | 0.874 [0.792, 0.941] | 0.925 | 0.039 | 0.773 | 0.000 | 0.90 | 0 % |
| INCART | causal CNN | marginal | 0.941 [0.910, 0.966] | 0.970 | 0.492 | 0.771 | 0.000 | 0.95 | 0 % |
| INCART | causal CNN | Mondrian | 0.951 [0.919, 0.972] | 0.950 | 1.000 | 0.954 | 0.986 | 2.69 | 99.3 % |
| INCART | offline CNN | marginal | 0.871 [0.802, 0.926] | 0.901 | 0.180 | 0.720 | 0.000 | 0.88 | 0 % |
| INCART | offline CNN | Mondrian | 0.876 [0.795, 0.936] | 0.870 | 1.000 | 0.914 | 0.991 | 2.54 | 95.6 % |

The Mondrian rows for DS2 without 202 are in `results/uncertainty/conformal.csv`.

- **Marginal coverage is carried by N beats.** The causal CNN reaches 0.913 on DS2 and 0.941 on INCART, but S coverage is 0.12 and 0.49 and F coverage is 0 on both. Marginal sets give no per-class guarantee, and these numbers show why that matters: almost 9 in 10 beats are N.
- **The offline CNN is below 0.90 on both test sets** (0.868 and 0.871).
- **INCART's higher coverage is not evidence of generalisation.** As for the main scores, the two test sets differ in class mix and in how hard their ectopic beats are.
- **Mondrian sets reach their S and F coverage only by being uninformative.** 99.3–99.5 % of causal CNN sets and 95.6–97.5 % of offline CNN sets hold more than one class, with a mean size of 2.5–2.8 of the 4 classes. This was already visible on DS1, which is why marginal LAC was registered as primary.
- **Coverage varies widely between patients.** For the causal CNN with marginal sets, the median record (DS2) or patient (INCART) is covered at 0.98 and 0.97, but the worst unit is far lower: DS2 record 232 at 0.25 (its S beats, see "Error analysis") and INCART patient P31 at 0.51. The full per-unit values are in `results/uncertainty/coverage_by_unit.csv`.

![Conformal coverage of each DS2 record and INCART patient, by method and model; the dashed line is the 0.90 target](../reports/figures/coverage_by_unit.png)

*Conformal coverage of each DS2 record and INCART patient, by method and model; the dashed line is the 0.90 target.*

**What happens to the S beats that are missed** (added at review, not registered). With marginal sets, a missed beat either has an empty set (it is flagged as low-confidence) or holds a single wrong class (it is not flagged). For the true S beats, causal CNN:

| Set | Covered | Empty set (flagged) | Wrong single class (not flagged) |
|---|---|---|---|
| DS2 | 0.124 [0.032, 0.546] | 0.618 [0.343, 0.679] | 0.258 [0.094, 0.403] |
| INCART | 0.492 [0.091, 0.636] | 0.380 [0.245, 0.682] | 0.127 [0.080, 0.403] |

So most missed S beats are flagged: 71 % of DS2's missed S beats (0.618 of 0.876) and 75 % of INCART's (0.380 of 0.508). Still, a quarter of DS2's S beats (0.258) get a single wrong class, which means a confident wrong answer. The offline CNN flags more of its misses (DS2: 0.783 empty, 0.179 wrong single class).

### Abstaining on low-confidence beats

A beat is low-confidence when its marginal set does not hold exactly one class. At that registered point, macro-F1 on the beats that are kept:

| Set | Model | Abstained [95 % CI] | Macro-F1, all beats | Macro-F1, kept beats [95 % CI] |
|---|---|---|---|---|
| DS2 | causal CNN | 6.2 % [2.6, 11.2] | 0.582 | 0.583 [0.532, 0.641] |
| DS2 | offline CNN | 11.2 % [5.5, 18.2] | 0.594 | 0.544 [0.485, 0.630] |
| INCART | causal CNN | 5.1 % [2.8, 8.1] | 0.615 | 0.682 [0.517, 0.716] |
| INCART | offline CNN | 12.4 % [7.0, 19.3] | 0.643 | 0.693 [0.512, 0.727] |

On DS2, macro-F1 on the kept beats is unchanged for the causal CNN and lower for the offline CNN; on INCART it is higher for both. There is no paired interval for these changes, and each kept-beat interval contains the all-beats value, so they are descriptive only.

Per class (added at review, not registered; `results/uncertainty/abstain.csv`), the DS2 change comes from S. Abstaining removes many correct S predictions: of the 1,131 true S beats the causal CNN abstains on, 503 had been predicted S (offline CNN: 752 of 1,433). S-F1 falls from 0.430 to 0.368 for the causal CNN and from 0.476 to 0.221 for the offline CNN, while V-F1 rises (0.923 to 0.979 causal). On INCART, S-F1 rises (causal 0.545 to 0.763).

The figure below shows the same quantity for cutoffs on the top probability from 0.25 to 0.99. Only the marked point carries the conformal guarantee, and only on data exchangeable with DS1. At very high cutoffs a whole class can disappear from the kept beats (from cutoff 0.98 for the causal CNN on DS2). Macro-F1 is then the mean over the classes left, so it rises for that reason alone. That part of each curve is drawn dashed (added at review).

![Macro-F1 on the kept beats against the share abstained, for cutoffs on the top probability; the registered point is marked](../reports/figures/abstain_curve.png)

*Macro-F1 on the kept beats against the share abstained, for cutoffs on the top probability; the registered point is marked.*

### Out-of-range beats (the OOD flag)

A beat is out of range when any of four signals (RR interval, amplitude scale, R amplitude, noise) falls outside the 0.5–99.5 percentile band of the DS1 beats. A record is flagged when more than X = 0.219 of its beats are out of range.

| Set | Records flagged | Record flag rate [95 % CI] | Beats out of range |
|---|---|---|---|
| DS1 (leave-one-record-out) | 2 of 22 | 0.091 | — |
| DS2 | 3 of 22 | 0.136 [0.000, 0.273] | 10.1 % |
| DS2 without 202 | 3 of 21 | 0.143 [0.000, 0.286] | 10.5 % |
| INCART | 14 of 75 (6 of 32 patients) | 0.187 [0.088, 0.293] | 13.6 % |

- **No evidence that the flag fires more often on INCART.** The INCART − DS2 difference in record flag rate is 0.05 [−0.14, 0.22].
- **What triggers it.** On DS2: amplitude scale (213, 233) and RR interval (231). On INCART, the signal most often outside its band is the R amplitude (8 of 14 flagged records), then amplitude scale and noise (3 each). These are out-of-range beats on simple signals. They are not a validated detector of distribution shift.
- **Flagged and unflagged records.** Macro-F1 is lower on the flagged records (causal CNN: DS2 0.547 vs 0.580; INCART 0.439 vs 0.638). This is descriptive only: there are no intervals, few flagged records, and a different class mix (INCART flagged records have 0.2 % S beats, the others 1.3 %; DS2 0.5 % and 4.3 %; `results/uncertainty/ood_by_flag.csv`). It does not show that the flag predicts errors.

![Share of out-of-range beats per record (DS1 leave-one-record-out, DS2, DS2 without 202, INCART); a record above the line X = 0.219 is flagged](../reports/figures/ood_shares.png)

*Share of out-of-range beats per record (DS1 leave-one-record-out, DS2, DS2 without 202, INCART); a record above the line X = 0.219 is flagged.*

## Patient adaptation (H3)

Registered question: does adding a patient's first k labelled beats (from the first 5 minutes, after the 7 s warm-up) to the DS1 training beats raise macro-F1 on that patient's beats after minute 5? The GBM is retrained (91 rounds, 3 seeds) and each causal CNN member's head is fine-tuned (20 epochs), with the patient's beats weighted 10 times. The run used the saved DS2 reference beats, the frozen temperatures and the DS2 bootstrap draws of the final evaluation (seed 0, 10,000 draws over records). The details were committed before any H3 number (pre-registration, Deviations, "H3 clarifications"). It ran once, at commit `74c58d6`, MLflow run `d8b356e8a0aa4718b75fb66e3c083734`.

**Verdict (registered: standard DS2, k = 100, macro-F1 gain over k = 0, 95 % paired interval above 0):**

| Model | Macro-F1 at k = 0 | at k = 100 | Gain [95 % CI] | Verdict |
|---|---|---|---|---|
| GBM, causal | 0.581 | 0.767 | +0.186 [0.019, 0.272] | supported |
| CNN, causal | 0.620 | 0.649 | +0.029 [0.001, 0.046] | supported |

F1 at k = 0 comes from the retrained and fine-tuned models on the beats after minute 5, so it is not the H1 number.

Macro-F1 and S-F1 at every k (DS2, 22 records, 41,486 test beats; S-F1 has no verdict):

| k | GBM macro-F1 | GBM gain | GBM S-F1 | CNN macro-F1 | CNN gain | CNN S-F1 |
|---|---|---|---|---|---|---|
| 0 | 0.581 [0.487, 0.636] | — | 0.200 | 0.620 [0.530, 0.656] | — | 0.564 |
| 20 | 0.683 [0.567, 0.719] | +0.103 [0.006, 0.178] | 0.589 | 0.633 [0.533, 0.678] | +0.013 [−0.006, 0.024] | 0.610 |
| 50 | 0.707 [0.575, 0.753] | +0.127 [0.001, 0.218] | 0.696 | 0.642 [0.536, 0.690] | +0.022 [−0.004, 0.037] | 0.645 |
| 100 | 0.767 [0.580, 0.814] | +0.186 [0.019, 0.272] | 0.728 | 0.649 [0.543, 0.696] | +0.029 [0.001, 0.046] | 0.670 |
| 250 | 0.831 [0.596, 0.881] | +0.251 [0.032, 0.338] | 0.756 | 0.694 [0.568, 0.739] | +0.074 [0.006, 0.094] | 0.698 |
| 500 | 0.843 [0.598, 0.892] | +0.262 [0.033, 0.349] | 0.759 | 0.823 [0.574, 0.868] | +0.203 [0.010, 0.225] | 0.707 |

- **k = 500 means "all labelled beats up to minute 5".** Many records have fewer than 500 scored beats in their first 5 minutes: the real k is 243–250 at k = 250 and 243–500 (median 360) at k = 500. At k ≤ 100 every record gave the full k (`results/h3/real_k.csv`).
- **DS2 without record 202** (its patient's record 201 is in DS1; descriptive): the gain at k = 100 is +0.197 [0.021, 0.280] for the GBM and +0.031 [0.003, 0.049] for the CNN.
- The S-F1 gain at k = 100 is +0.528 [0.024, 0.860] for the GBM and +0.106 [0.004, 0.166] for the CNN.

**Where the gain comes from** (added at review, not registered; `results/analysis/h3_breakdown.csv`, MLflow `a2ad826ec64f4d478b841253194f4528`, computed from the saved H3 predictions without refitting). Pooled per-class F1 on DS2, and the macro-F1 gain without record 232 (its 21 records resampled with the same seed, as for DS2 without 202):

| Model | k | N | S | V | F | Gain without 232 [95 % CI] |
|---|---|---|---|---|---|---|
| GBM | 0 | 0.961 | 0.200 | 0.937 | 0.224 | — |
| GBM | 100 | 0.983 | 0.728 | 0.959 | 0.397 | +0.073 [0.011, 0.114] |
| GBM | 500 | 0.985 | 0.759 | 0.965 | 0.663 | +0.147 [0.018, 0.204] |
| CNN | 0 | 0.973 | 0.564 | 0.943 | 0.000 | — |
| CNN | 100 | 0.977 | 0.670 | 0.947 | 0.000 | +0.008 [−0.0005, 0.027] |
| CNN | 500 | 0.982 | 0.707 | 0.959 | 0.643 | +0.178 [0.006, 0.215] |

- **GBM.** Record 232 is the largest source: S-F1 rises from 0.200 to 0.728 at k = 100, and without 232 the gain falls from +0.186 to +0.073. Per record (`results/h3/per_record.csv`), the GBM's macro-F1 at k = 100 rises by 0.71 on 232, 0.24 on 233, 0.18 on 113, 0.10 on 105 and 0.08 on 111; 14 of the 22 records change by less than 0.02.
- **CNN.** A small gain, which comes almost entirely from record 232 (+0.14 there; +0.07 on 219; 20 of 22 records change by less than 0.02). Without 232 the interval reaches 0.
- **The CNN's jump at k = 500 is F.** F-F1 goes from 0 to 0.643, worth about +0.16 of the +0.203 macro-F1 gain. Record 213 holds 269 of DS2's 288 F test beats, so this rests on one patient; every F-F1 interval has a lower bound of 0.
- The per-class and without-232 rows are descriptive. The word "supported" applies only to the two registered verdicts above.

![Macro-F1 on the beats after minute 5 against the number of labelled patient beats k, for DS2 and DS2 without record 232, with 95 % record-bootstrap intervals](../reports/figures/h3_f1_vs_k.png)

*Macro-F1 on the beats after minute 5 against the number of labelled patient beats k, for DS2 and DS2 without record 232, with 95 % record-bootstrap intervals.*

## Development results (DS1 only)

### Why the split matters

The same LightGBM model on the same 22 DS1 patients (46 features: 6 RR-interval features and 40 beat-shape features). The main change is how the beats are split. The two rows also differ in size: the random split trains on 72 % of the beats and scores 20 %, while grouped CV trains on three of the five folds and scores every beat once.

| Evaluation | Model | Macro-F1 (N,S,V,F) | Macro-F1 (N,S,V) | S Se / +P | V Se / +P | Notes |
|---|---|---|---|---|---|---|
| Random beat split on DS1 (**deliberately wrong evaluation**) | GBM | 0.948 ± 0.014 | 0.966 ± 0.006 | 0.928 / 0.917 | 0.986 / 0.970 | patients leak between training and test |
| DS1 5-fold grouped CV | GBM | 0.508 ± 0.009 | 0.677 ± 0.012 | 0.220 / 0.194 | 0.892 / 0.810 | pooled out-of-fold beats; model selection only |

Macro-F1 over N, S, V, F is the primary metric; macro-F1 over N, S, V is shown next to it because F beats come mostly from one patient (below). Values are means ± SD over 3 training seeds (in the random-split row, each seed also draws a new split). Se = sensitivity, +P = positive predictive value. Intervals that resample records are given for the test sets (see the main table). Sources: `results/development/leaky.csv`, `results/cv/cv_gbm_offline.csv`.

What the gap shows:
- Macro-F1 falls from 0.95 to 0.51 once patients are kept apart. Overall accuracy hardly moves (0.993 vs 0.946), because 90 % of beats are normal. That is why accuracy is not used as the headline.
- S beats (supraventricular) drop from 0.93 to 0.22 sensitivity. They look like normal beats and differ mainly in timing, which varies from patient to patient.
- F (fusion) beats score 0 in grouped CV. 371 of DS1's 413 scored F beats come from one patient (record 208). When that patient is held out, the model has seen only 31 F beats from other people. With the random split, the model has already seen that patient's F beats in training.

### Models and pipelines (DS1 grouped CV)

Two models: the LightGBM above, and a small 1D CNN (four convolution blocks on a 0.7 s beat window plus the RR features, about 28,500 parameters). Each runs in two pipelines:
- **offline**: zero-phase filtering and features that may use the whole record, including the next RR interval;
- **causal**: everything a beat uses comes from the signal up to 0.45 s after its R peak (forward-only filter, amplitude scale from the previous 10 s, RR intervals from earlier beats only). This covers the classifier only: the R-peak detector the API uses (XQRS) is not causal, and a beat's label only comes out once the next beat has been detected (see the model card). It has not been run on a live signal.

| Model | Pipeline | Macro-F1 (N,S,V,F) | Macro-F1 (N,S,V) | S Se / +P | V Se / +P |
|---|---|---|---|---|---|
| GBM | offline | 0.508 ± 0.009 | 0.677 ± 0.012 | 0.220 / 0.194 | 0.892 / 0.810 |
| GBM | causal | 0.515 ± 0.007 | 0.687 ± 0.010 | 0.240 / 0.242 | 0.842 / 0.841 |
| CNN | offline | 0.482 ± 0.020 | 0.642 ± 0.027 | 0.164 / 0.160 | 0.849 / 0.755 |
| CNN | causal | 0.458 ± 0.021 | 0.611 ± 0.028 | 0.187 / 0.203 | 0.766 / 0.630 |
| CNN, no augmentation | offline | 0.461 ± 0.016 | 0.615 ± 0.022 | 0.236 / 0.192 | 0.858 / 0.568 |

*Erratum (2026-12-21): in the CNN, causal row, the SD of macro-F1 (N,S,V) is 0.029, not 0.028: MLflow run `2799968d2e694decbda79416441dae30` logs `macro_f1_nsv_sd` = 0.028541952667478384, which rounds to 0.029 (0.611 ± 0.029). The row above is left as first published.*

Pooled out-of-fold beats on DS1, means ± SD over 3 seeds; 15 models per row (5 folds × 3 seeds), every run deterministic. These numbers choose nothing about the test sets and say nothing about them. On DS1 the CNN does not beat the gradient-boosted trees, and it stops training early on most folds (best epoch 1–5), so it may be under-trained. Sources: `results/cv/cv_<model>_<pipeline>.csv`.

### Calibration on DS1

Each model's probabilities are rescaled by one temperature T, fitted on its DS1 out-of-fold predictions: GBM 1.53 (offline) and 1.26 (causal), CNN 1.01 for both. The CNN was already close to calibrated. The calibration error on DS1 is in-sample (T was fitted on the same predictions), so it is shown only as a check; the honest figure comes from the test sets. Source: `results/development/calibration.csv`.

![Reliability on DS1 out-of-fold predictions before and after temperature scaling (in-sample: T was fitted on the same predictions)](../reports/figures/reliability_ds1.png)

*Reliability on DS1 out-of-fold predictions before and after temperature scaling (in-sample: T was fitted on the same predictions).*

### Is DS1 enough to compare the two models?

A record-level bootstrap of the GBM − CNN difference in macro-F1 on DS1 gives 0.026, 95 % interval [−0.013, 0.063]. The planned test-set comparison can only separate the models if this interval is narrow enough; it is not (√2 × width = 0.108 > 0.10), so the GBM-vs-CNN comparison on the test sets will be reported as descriptive, as the analysis plan says it must be in that case. Source: `results/h2_power.csv`.

## Stage 2: new models and a noise study (DS1 only, exploratory)

Everything in this section was measured on MIT-BIH DS1 only, after the main evaluation. None of it changes a registered model or number above, and no DS2 or INCART beat was scored again. The plan for the new (v2) models is in the pre-registration's Deviations (2026-12-21). Their only test, on the MIT-BIH Supraventricular Arrhythmia Database, comes under a separate registration and is not reported here yet.

*Update (2026-12-21): that test has now run; see [Stage 2: the SVDB test (H4)](#stage-2-the-svdb-test-h4).*

### B1: why the CNN stops early, and one training change

A run trained every fold for all 40 epochs (seed 0, both pipelines) and recorded the stop fold's measures per epoch, never the scored fold (MLflow run `87fe442003934b10a4c94d45db9c3565`). The rule for what to change was fixed and committed before the run. Outcome (c), every stop-fold measure peaking by epoch 10 while the training loss keeps falling, held on 6 of the 10 curves, exactly the pre-set majority of 6. On those curves the training loss fell from 0.64–0.74 to 0.04–0.06 and the stop fold's weighted cross-entropy rose after its early minimum, which is consistent with overfitting the training folds' records. So the one change the rule allows for (c) was made, AdamW weight decay from 1e-4 to 1e-2, and nothing else was tried.

| Model | Pipeline | Macro-F1 (N,S,V,F) | Macro-F1 (N,S,V) | MLflow run |
|---|---|---|---|---|
| CNN, v1 | causal | 0.458 ± 0.021 | 0.611 ± 0.029 | `2799968d2e694decbda79416441dae30` |
| CNN, weight decay 1e-2 (B1) | causal | 0.458 ± 0.009 | 0.611 ± 0.012 | `8c87900b05fa4509be5e22fd1c26cf1a` |

The change does not raise the score; the spread over the 3 seeds is narrower. Sources: `results/stage2/b1_curves_epochs.csv`, `results/stage2/b1_curves_rule.csv`, `results/cv/stage2/cv_cnn_causal_train2.csv`.

### B2: a record RR reference without premature intervals

`rr_prev_rec` divides the previous RR interval by a record reference. B2 builds that reference only from intervals whose ratio to the mean of the last 10 intervals is at least a cut-off c, fitted by Youden's J between DS1 N and S beats on the three training folds of each round (lowest value on ties). The fitted values are 0.913, 0.936, 0.916, 0.922 and 0.922 for scored folds 0 to 4; the value on all of DS1, 0.915, is not used. Source: `results/stage2/b2_cutoffs.csv`.

| Model | Pipeline | Macro-F1 (N,S,V,F) | Macro-F1 (N,S,V) | S F1 | MLflow run |
|---|---|---|---|---|---|
| GBM, B2 | causal | 0.522 ± 0.001 | 0.696 ± 0.001 | 0.260 ± 0.005 | `c5b5a3113b05412b80f6f246f5f179fd` |
| GBM, B2 | offline | 0.507 ± 0.008 | 0.676 ± 0.010 | 0.206 ± 0.032 | `3bcf921fd82b4fe98be1f1c2d8317c27` |
| CNN, B2 | causal | 0.457 ± 0.016 | 0.610 ± 0.021 | 0.182 ± 0.011 | `303d3b579f4d4d62b87db654289c0264` |
| CNN, B1 and B2 | causal | 0.461 ± 0.016 | 0.615 ± 0.021 | 0.206 ± 0.032 | `4cbbdb8254034c72b40f5358964c6761` |

Pooled DS1 out-of-fold beats, mean ± SD over 3 seeds, as in the v1 table above. For comparison, the v1 GBM, causal scores 0.687 ± 0.010 (N,S,V) with S F1 0.241 ± 0.031. Sources: `results/cv/stage2/cv_<model>.csv`.

### Noise study

How each v1 model's DS1 out-of-fold N,S,V macro-F1 changes when real recorded noise from the MIT-BIH Noise Stress Test Database is added to the whole record. The plan (`docs/NOISE_STUDY.md`) was committed before any noisy signal was built. Noise power follows PhysioNet's `nst`; the noisy signal goes through the unchanged v1 pipeline, with reference beat positions. Each cell is the mean ± SD over 3 seeds. The last column is the share of the served model's beats outside the DS1 OOD bands (in-sample at the clean level, where the bands were fitted).

| Noise | SNR | GBM, offline | GBM, causal | CNN, offline | CNN, causal (served) | Out-of-range beats, CNN, causal (served) |
|---|---|---|---|---|---|---|
| none | — | 0.677 ± 0.012 | 0.687 ± 0.010 | 0.642 ± 0.027 | 0.611 ± 0.029 | 3.7 % |
| baseline wander | 24 dB | 0.675 ± 0.012 | 0.685 ± 0.011 | 0.644 ± 0.026 | 0.613 ± 0.028 | 2.6 % |
| baseline wander | 18 dB | 0.670 ± 0.009 | 0.677 ± 0.008 | 0.645 ± 0.027 | 0.615 ± 0.031 | 2.5 % |
| baseline wander | 12 dB | 0.663 ± 0.007 | 0.667 ± 0.010 | 0.642 ± 0.028 | 0.616 ± 0.032 | 3.2 % |
| baseline wander | 6 dB | 0.645 ± 0.000 | 0.645 ± 0.013 | 0.632 ± 0.028 | 0.600 ± 0.031 | 9.6 % |
| baseline wander | 0 dB | 0.611 ± 0.009 | 0.584 ± 0.008 | 0.595 ± 0.025 | 0.559 ± 0.025 | 40.9 % |
| electrode motion | 24 dB | 0.662 ± 0.007 | 0.672 ± 0.010 | 0.647 ± 0.027 | 0.609 ± 0.030 | 2.4 % |
| electrode motion | 18 dB | 0.646 ± 0.003 | 0.645 ± 0.011 | 0.639 ± 0.030 | 0.598 ± 0.027 | 4.0 % |
| electrode motion | 12 dB | 0.594 ± 0.010 | 0.586 ± 0.007 | 0.606 ± 0.027 | 0.570 ± 0.020 | 26.5 % |
| electrode motion | 6 dB | 0.525 ± 0.013 | 0.523 ± 0.005 | 0.539 ± 0.029 | 0.528 ± 0.013 | 68.5 % |
| electrode motion | 0 dB | 0.492 ± 0.012 | 0.483 ± 0.004 | 0.505 ± 0.047 | 0.485 ± 0.018 | 95.1 % |
| muscle artifact | 24 dB | 0.670 ± 0.008 | 0.679 ± 0.010 | 0.645 ± 0.026 | 0.613 ± 0.032 | 6.7 % |
| muscle artifact | 18 dB | 0.664 ± 0.008 | 0.668 ± 0.010 | 0.636 ± 0.027 | 0.601 ± 0.040 | 14.2 % |
| muscle artifact | 12 dB | 0.642 ± 0.005 | 0.628 ± 0.012 | 0.604 ± 0.026 | 0.562 ± 0.041 | 28.1 % |
| muscle artifact | 6 dB | 0.601 ± 0.009 | 0.563 ± 0.009 | 0.542 ± 0.018 | 0.506 ± 0.032 | 55.8 % |
| muscle artifact | 0 dB | 0.546 ± 0.005 | 0.501 ± 0.003 | 0.463 ± 0.016 | 0.451 ± 0.028 | 83.0 % |

![N,S,V macro-F1 on DS1 out-of-fold beats against SNR, one panel per noise type](../results/stage2/noise_curve.png)

*N,S,V macro-F1 on DS1 out-of-fold beats against SNR, one panel per noise type, one line per v1 model.*

- Electrode motion hurts most: at 6 dB every model is near 0.52–0.54, and the OOD flag marks most beats out of range.
- Under muscle artifact the GBMs hold up better than the CNNs. Under baseline wander both CNNs stay within 0.005 of their clean score down to 12 dB.
- The CNN was trained with Gaussian noise at 20–30 dB and baseline wander, the GBM with no augmentation, so the CNN's flat start is partly taught. Reference beat positions remove the missed and extra beats that noise causes in practice, so these scores are an upper bound.
- The clean row reproduces the v1 cross-validation exactly. A first start of the run was stopped after 3 of 16 conditions, before any score was read, to write the table at full precision; the reported run is MLflow `4c21700208e8499ea9bc534a752da3c2`. Sources: `results/stage2/noise_scores.csv`, `results/stage2/noise_curve.png`.

## Stage 2: the SVDB test (H4)

The new models were tested on the MIT-BIH Supraventricular Arrhythmia Database (SVDB, 78 half-hour records, 128 Hz), a database not used before in this project. The plan was frozen first ([`docs/PREREGISTRATION_STAGE2.md`](PREREGISTRATION_STAGE2.md), commit `ff13b8c`, tag `stage2-plan-frozen`) and registered on OSF ([10.17605/OSF.IO/FXTQJ](https://doi.org/10.17605/OSF.IO/FXTQJ), 2026-12-21 06:03 UTC). The run came after that, on the same day: `python -m ecg svdb-eval` at commit `95d7ac7` (MLflow run `f93e9e704e084e0da810eed384d61876`). It checked the plan text, the SHA-256 of all v1 and v2 model files and the fitted temperatures before reading a signal, and saved every prediction before computing a score. It did not stop, and it was not run again. No DS2 or INCART beat was scored.

Scored beats: 183,710 (N 161,630, S 12,154, V 9,903, F 23). The edge rule dropped 793 beats and the unusable-scale rule none. The 79 Q beats were predicted but not scored. The kept V count is one below the registered label count (9,904): the last annotation of record 860 lies one sample past the end of its signal, so the evaluation drops it and the V beat before it becomes the record's last beat (see the plan's [Deviations](PREREGISTRATION_STAGE2.md#deviations)).

Intervals are 95 % percentile intervals from 10,000 resamples of the 78 records (seed 0), the same draws for every ensemble. No resample was undefined.

### H4: does the B2 reference help the causal GBM?

**Inconclusive.** N,S,V macro-F1 is 0.695 for the GBM, causal, B2 and 0.698 for the GBM, causal (v1): a difference of −0.002 [−0.009, 0.005]. The interval is 0.014 wide, under the 0.10 limit, so the registered rule gives a verdict, and the interval includes 0.

| New ensemble | Compared with | Difference in macro-F1 (N,S,V) | Width | Status |
|---|---|---|---|---|
| GBM, causal, B2 | GBM, causal (v1) | −0.002 [−0.009, 0.005] | 0.014 | **H4: inconclusive** |
| GBM, offline, B2 | GBM, offline (v1) | −0.006 [−0.018, 0.002] | 0.020 | descriptive |
| CNN, causal, B2 | CNN, causal (v1, served) | −0.036 [−0.052, −0.020] | 0.033 | descriptive |
| CNN, causal, B1 | CNN, causal (v1, served) | −0.001 [−0.009, 0.007] | 0.015 | descriptive |
| CNN, causal, B1 and B2 | CNN, causal (v1, served) | −0.014 [−0.029, −0.002] | 0.027 | descriptive |

- The gain that the GBM, causal, B2 showed on DS1 cross-validation (0.696 ± 0.001 against 0.687 ± 0.010 for v1) did not appear on SVDB, where the point estimate is slightly negative.
- The fix was meant to find more S beats. The GBM, causal, B2 labels 2,636 of the 12,154 S beats correctly, the GBM, causal (v1) 2,671.
- For the CNN, causal, both ensembles with B2 score lower than v1, with intervals below 0. These comparisons were registered as descriptive, so they carry no verdict.

### Scores on reference beats

Se = sensitivity, +P = positive predictive value (n/a: the class was never predicted).

| Ensemble | Macro-F1 (N,S,V) | Macro-F1 (N,S,V,F) | N Se / +P | S Se / +P | V Se / +P | F Se / +P |
|---|---|---|---|---|---|---|
| GBM, offline (v1) | 0.710 [0.657, 0.764] | 0.533 [0.493, 0.574] | 0.986 / 0.950 | 0.238 / 0.659 | 0.872 / 0.761 | 0.000 / 0.000 |
| GBM, offline, B2 | 0.704 [0.652, 0.759] | 0.528 [0.489, 0.570] | 0.981 / 0.950 | 0.240 / 0.557 | 0.878 / 0.757 | 0.000 / 0.000 |
| GBM, causal (v1) | 0.698 [0.653, 0.746] | 0.523 [0.490, 0.560] | 0.980 / 0.947 | 0.220 / 0.477 | 0.865 / 0.796 | 0.000 / 0.000 |
| GBM, causal, B2 | 0.695 [0.649, 0.746] | 0.522 [0.487, 0.560] | 0.978 / 0.946 | 0.217 / 0.454 | 0.870 / 0.795 | 0.000 / 0.000 |
| CNN, offline (v1) | 0.638 [0.589, 0.689] | 0.478 [0.442, 0.517] | 0.982 / 0.954 | 0.135 / 0.524 | 0.887 / 0.621 | 0.000 / 0.000 |
| CNN, causal (v1, served) | 0.624 [0.564, 0.685] | 0.468 [0.423, 0.514] | 0.955 / 0.953 | 0.186 / 0.624 | 0.892 / 0.488 | 0.000 / n/a |
| CNN, causal, B2 | 0.588 [0.531, 0.648] | 0.441 [0.398, 0.486] | 0.948 / 0.953 | 0.131 / 0.545 | 0.911 / 0.448 | 0.000 / 0.000 |
| CNN, causal, B1 | 0.623 [0.563, 0.684] | 0.467 [0.423, 0.514] | 0.957 / 0.953 | 0.179 / 0.629 | 0.893 / 0.493 | 0.000 / n/a |
| CNN, causal, B1 and B2 | 0.610 [0.548, 0.674] | 0.457 [0.411, 0.506] | 0.945 / 0.955 | 0.183 / 0.592 | 0.907 / 0.447 | 0.000 / 0.000 |

- Every ensemble finds few S beats: S sensitivity runs from 0.131 (CNN, causal, B2) to 0.240 (GBM, offline, B2).
- No ensemble labels any of the 23 F beats correctly, so F pulls 4-class macro-F1 down for all of them.
- Looked at after the result, not registered: record 865 holds 15 % of the S beats, and the GBM, causal finds 2 of its 1,818 with or without B2.

### Scores on detected beats (descriptive)

XQRS detections matched to reference beats within 150 ms. 1,081 of the 183,710 scored beats (959 V, 102 N, 20 S) count as misses of their class: 1,079 had no matching detection, and the edge rule dropped the detection of the other 2.

| Ensemble | Macro-F1 (N,S,V) | Macro-F1 (N,S,V,F) | N Se / +P | S Se / +P | V Se / +P | F Se / +P |
|---|---|---|---|---|---|---|
| GBM, offline (v1) | 0.683 [0.628, 0.739] | 0.512 [0.471, 0.555] | 0.982 / 0.950 | 0.235 / 0.640 | 0.776 / 0.705 | 0.000 / 0.000 |
| GBM, offline, B2 | 0.677 [0.623, 0.732] | 0.507 [0.467, 0.550] | 0.977 / 0.950 | 0.236 / 0.540 | 0.780 / 0.700 | 0.000 / 0.000 |
| GBM, causal (v1) | 0.662 [0.616, 0.712] | 0.497 [0.462, 0.534] | 0.977 / 0.947 | 0.200 / 0.458 | 0.772 / 0.722 | 0.000 / 0.000 |
| GBM, causal, B2 | 0.659 [0.612, 0.711] | 0.494 [0.459, 0.534] | 0.974 / 0.947 | 0.198 / 0.427 | 0.774 / 0.721 | 0.000 / 0.000 |
| CNN, offline (v1) | 0.620 [0.569, 0.671] | 0.465 [0.427, 0.504] | 0.980 / 0.954 | 0.137 / 0.509 | 0.792 / 0.589 | 0.000 / 0.000 |
| CNN, causal (v1, served) | 0.610 [0.550, 0.671] | 0.457 [0.412, 0.504] | 0.955 / 0.953 | 0.190 / 0.605 | 0.794 / 0.465 | 0.000 / n/a |
| CNN, causal, B2 | 0.576 [0.519, 0.635] | 0.432 [0.389, 0.477] | 0.947 / 0.953 | 0.137 / 0.531 | 0.813 / 0.426 | 0.000 / 0.000 |
| CNN, causal, B1 | 0.610 [0.551, 0.670] | 0.457 [0.413, 0.503] | 0.958 / 0.954 | 0.182 / 0.608 | 0.797 / 0.473 | 0.000 / n/a |
| CNN, causal, B1 and B2 | 0.596 [0.535, 0.660] | 0.447 [0.401, 0.496] | 0.944 / 0.955 | 0.187 / 0.574 | 0.811 / 0.423 | 0.000 / 0.000 |

The lead is a limit of this test: SVDB's `ECG1` is not known to be MLII, the lead every model was trained on. Sources: `results/stage2/svdb/scores.csv`, `h4.csv`, `per_record.csv` and `run.json`, which lists the SHA-256 of every prediction file.

### Why H4 was inconclusive (exploratory)

Added after the registered result, from the saved predictions only. The plan (`docs/SVDB_FOLLOWUP.md`) was committed before these tables were computed. It explains the result above and does not change it. Tables: `results/stage2/svdb_followup/` (MLflow `4374fead150345a2830706e5682aa81d`).

Two things changed after the first look: the beat-height measure (peak-to-peak and 5–20 Hz instead of signed amplitude) and the added label-transition table.

**B2 targets a pattern that is rare in SVDB.** B2 was built for records like DS2's 232, where S beats set the record's median interval and so look normal against it. There, the v1 reference hides 85 % of the S beats. In SVDB it hides 456 of 12,154 (3.8 %), and B2 reveals 293 of them. Only record 865 has a median that is itself an S-to-S interval, and its S runs are so long (up to 665 beats) that its S beats are not early against the last ten beats either.

**Most missed S beats were already visibly early.**

| S beats, GBM (causal) | Number | Right without B2 | Right with B2 |
|---|---|---|---|
| Not premature | 2,737 | 57 | 43 |
| Premature, visible to the v1 reference | 8,961 | 2,614 | 2,530 |
| Hidden, not revealed by B2 | 163 | 0 | 3 |
| Hidden, revealed by B2 | 293 | 0 | 60 |

Premature means an interval below 0.92 of the mean of the last ten. Two thirds of the S beats missed by the GBM (causal) are in the second row, where the reference was not the problem. B2 gained 63 hidden beats and lost a net 98 others. It also added 235 false S labels: 363 more in record 867, 128 fewer in the other records together. S F1 rose in 17 of the 66 records with at least 10 S beats, fell in 35 and did not change in 14, with no clear relation to S share or runs of S beats.

**The weakness on S beats is not specific to SVDB.** For S beats with an interval below 0.8 of the recent mean, the GBM (causal) has a sensitivity of 0.33 on SVDB and 0.38 on DS1 out-of-fold. On SVDB, those it calls N have a more normal shape than those it calls S (median correlation with the record's typical beat 0.95 against 0.90). SVDB's normal beats stay within the DS1 range on RR features (0.7 % outside its central 99 %) more than on shape features (4.9 %). Lead and patients change together, so their effects cannot be separated.

**CNN (causal) with B2.** Its lower score comes mostly from S beats (F1 0.286 to 0.212), then V beats (0.631 to 0.601). Its RR inputs are not out of range: at most 1.5 % of `rr_prev_rec` values fall outside the central 99 % of the training values, with or without B2. Of the 2,513 beats that switched to V, 41 % had an input that moved by 0.01 or less, and between matching single members the change in false V labels runs from −8,231 to +13,289. This is consistent with retraining accounting for part of the loss. N beats whose input moved by more than 0.05 switched more often (27 against 8 per 1,000), so the new input may also play a part. The registered interval covers variation between records, not between trainings.

**Missed V beats.** The V beats XQRS misses are taller than the record's normal beats (median 1.64 times) but wide, and smaller in the 5–20 Hz band XQRS uses (0.76 times, against 1.07 for the V beats it finds). Records 884 and 851 hold 620 of the 959.

These are descriptions, not tests. A different fix for S beats would need another new database.

## Size and speed

On the development laptop's CPU (`results/development/benchmark.csv`). Both are 15-member causal ensembles; a strip's time covers XQRS, features and model.

| | Causal CNN (served) | Causal GBM |
|---|---|---|
| Size | 427,740 parameters; ONNX file 1.8 MB | 9,552 trees; 16.5 MB of model files |
| Model only, one beat (median / 95th percentile) | 0.92 / 1.19 ms | 22.2 / 23.3 ms |
| 30-minute record 101 (1,854 beats) | 6.2 s | 5.2 s |
| 30-minute record 215 (3,337 beats) | 17.9 s | 16.5 s |
| Peak memory, serving record 101 | 350 MB | 203 MB |

Most of a strip's time goes into the features: the template-correlation feature compares each beat with the median of all earlier beats, so the time grows with the square of the number of beats.

## Summary figures and strips

The README shows `cards.gif` near the top, the cards scene of the project site, with the 0.948 and 0.508 above rounded to two places. It also shows plain versions of the two strips below (`strip_typical_simple.png`, `strip_232_simple.png`), with one label per beat, wrong labels marked and low-confidence beats marked "?". `banner.png` shows the 0.948, 0.508 and 0.534 above, also rounded. The detailed versions:

![The leakage gap (offline GBM): a random beat split against grouped cross-validation on the same 22 DS1 patients, then the 22 DS2 test records](../reports/figures/hero.png)

*The leakage gap (offline GBM): a random beat split against grouped cross-validation on the same 22 DS1 patients, then the 22 DS2 test records. 21 of them come from people not in training; record 202 is the same man as DS1 record 201.*

![Left: DS2 macro-F1 of the four ensembles, the served causal CNN in blue. Right: the H3 gains at k = 100; open circles were added at review and are not registered](../reports/figures/summary.png)

*Left: DS2 macro-F1 of the four ensembles, the served causal CNN in blue. Right: the H3 gains at k = 100; open circles were added at review and are not registered.*

![DS2 record 210, the typical record, as the served causal CNN labelled it in the final run](../reports/figures/strip_served_typical.png)

*The typical record: DS2 record 210, whose causal-CNN macro-F1 is closest to the median over the 22 records (210 and 233 are equally close; the lower is taken), in its 10 s with the most S beats. 14 of 15 beats are labelled correctly; 3 are low-confidence (empty set), and the S beat called V is also out of range. From the saved outputs of the final run; no new prediction.*

![DS2 record 232 as the served causal CNN labelled it in the final run](../reports/figures/strip_served_232.png)

*Record 232, which holds 75 % of DS2's S beats, in its 10 s with the most S beats (the same stretch as the offline-GBM strip above). The served model labels 13 of the 14 S beats N, 10 of them with the set {N}; the 4 beats with empty sets, including the one labelled S, are low-confidence. None is out of range.*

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
| Conformal sets, abstain curve, OOD flags, DS1 check | `results/uncertainty/` |
| H3 scores, verdicts, per record, real k, run record | `results/h3/` |
| H3 per-class breakdown (added at review) | `results/analysis/h3_breakdown.csv` |
| DS1 cross-validation, development and dataset tables | `results/cv/`, `results/development/`, `results/dataset/` |
| Stage 2 (B1, B2, noise study, SVDB label counts) | `results/stage2/`, `results/cv/stage2/` |
| SVDB test (scores, H4, per record, run record) | `results/stage2/svdb/` |
| Figures | `reports/figures/` (each shown above with its caption) |
