// BeatShift technical report. Every decimal or grouped number comes from numbers.json,
// which `python -m ecg numbers` builds from the committed results; tests/unit/test_report.py
// fails on any other. Build: .tools/typst/typst.exe compile --root . report/main.typ
// .tools/report-build/beatshift_report.pdf (git-ignored)

#let numbers = json("numbers.json")
#let num(key) = numbers.at(key).text
#let figsource(path, stage) = block(above: 0.6em, text(size: 8pt, fill: luma(80))[Source: #raw(path) (#raw("python -m ecg " + stage))])
#let source(..keys) = {
  let parts = ()
  for key in keys.pos() {
    let item = numbers.at(key)
    let run = item.at("mlflow_run_id", default: none)
    let part = if run == none { raw(item.source) } else {
      [#raw(item.source) (MLflow #raw(run.slice(0, 8)))]
    }
    if part not in parts { parts.push(part) }
  }
  block(above: 0.6em, text(size: 8pt, fill: luma(80))[Source: #parts.join(", ")])
}

#set document(title: "BeatShift: what is left of a heartbeat classifier when patients are kept apart", author: "Tejas Mogare")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.3cm), numbering: "1")
#set text(size: 11pt, lang: "en")
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.")
#show heading.where(level: 1): set block(above: 1.4em, below: 0.7em)
#show figure.caption: set text(size: 9pt)
#set table(stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none }, inset: (x: 5pt, y: 3.5pt))
#show table: set text(size: 9pt)

#align(center)[
  #text(size: 16pt, weight: "bold")[BeatShift: what is left of a heartbeat classifier \ when patients are kept apart]
  #v(0.4em)
  Tejas Mogare \
  #text(size: 9pt)[Code: #link("https://github.com/Alternateacc-1/beatshift")[github.com/Alternateacc-1/beatshift] · Site: #link("https://alternateacc-1.github.io/beatshift/")[alternateacc-1.github.io/beatshift] \
  Archive: #link("https://doi.org/10.5281/zenodo.25113221")[doi.org/10.5281/zenodo.25113221] \
  Registered plans: #link("https://doi.org/10.17605/OSF.IO/JRH3P")[doi.org/10.17605/OSF.IO/JRH3P] · Stage 2: #link("https://doi.org/10.17605/OSF.IO/FXTQJ")[doi.org/10.17605/OSF.IO/FXTQJ]]
]

#block(inset: (x: 1.2em, y: 0.2em))[
  #text(weight: "bold")[Summary.] Heartbeat classifiers trained on the MIT-BIH Arrhythmia Database often report near-perfect scores, because beats from the same people appear in training and test. This project measures what is left when people are kept apart, under an analysis plan frozen and registered before any test prediction. The same kind of gradient-boosted tree model (GBM, offline) scores a macro-F1 of #num("leaky.gbm_offline.macro_f1") on a random beat split, #num("cv.gbm_offline.macro_f1") in cross-validation grouped by record, and #num("ds2.gbm_offline.macro_f1") on the 22 test records of DS2. The small causal CNN that the project's API serves scores #num("ds2.cnn_causal.macro_f1") on DS2 and #num("incart.cnn_causal.macro_f1") on a second database (INCART). Supraventricular (S) beats remain hard and fusion (F) beats fail for every model. A hundred labelled beats from the patient raise the causal GBM by #num("h3.gbm.gain_k100"), much of it from one record. A change aimed at that record's failure was then tested on a third database (SVDB) under its own registration: inconclusive, with a difference of #num("h4.gbm_causal_rr2.diff") in macro-F1 over N, S and V. This is research software, not a medical device, and not for diagnosis.
]

= Question

The question registered on OSF was how much of the gap between optimistic and inter-patient scores comes from causal processing (a pipeline that uses no signal later than 0.45 s after a beat) and from patient or hospital shift, and how cheaply part of it can be closed. Three hypotheses were registered: H1, the causal pipeline costs macro-F1; H2, simple features transfer between databases better than a CNN; H3, a few labelled beats from the patient help. The plan fixed the data split, the models, the metric, the intervals and every decision rule before the test sets were used. A fourth hypothesis, H4, came out of the first results and was registered separately before its own test (@stage2).

= Data

*MIT-BIH Arrhythmia Database* (lead MLII, 360 Hz), split as in de Chazal et al. (2004) into DS1 for training and model selection and DS2 for testing, 22 records each; the four paced records are left out. Record 202 in DS2 comes from the same man as record 201 in DS1, so DS2 holds 21 people not in training and one who was; every DS2 result is also reported without 202. *INCART* (lead II, 257 Hz resampled to 360 Hz) gives 75 records from 32 patients at another hospital. Beats are grouped into the AAMI classes N, S, V, F and Q; Q beats are given a label but never scored.

Stage 2 adds two databases. The *MIT-BIH Supraventricular Arrhythmia Database* (SVDB, 78 half-hour records at 128 Hz, signal ECG1) is a test set rich in S beats: #num("counts.SVDB.scored") scored beats, #num("counts.SVDB.S") of them S. The *MIT-BIH Noise Stress Test Database* supplies recorded noise for a study on DS1.

#figure(
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    [Set], [N], [S], [V], [F], [Q],
    ..("DS1", "DS2", "INCART").map(s => (s, ..("N", "S", "V", "F", "Q").map(c => num("counts." + s + "." + c)))).flatten(),
  ),
  caption: [Annotated beats per class. F beats come mostly from one record on each side of the MIT-BIH split (208 in DS1, 213 in DS2).],
)
#source("counts.DS1.N")

= Methods

*Pipelines.* Each record is band-pass filtered (0.5–40 Hz). A beat window runs from 0.25 s before to 0.45 s after the R peak. The *offline* pipeline filters forwards and backwards and may use the next RR interval. The *causal* pipeline filters forwards only, scales amplitude by the previous 10 s, and uses earlier RR intervals only, so no input comes from later than 0.45 s after the beat. Both pipelines score exactly the same beats, so H1 is a paired comparison.

*Models.* A LightGBM model on six RR features and forty shape features, and a 1D CNN with four convolution blocks and a small RR branch. Each is trained in five folds of DS1 grouped by record, with a different fold used for early stopping than for scoring, and three seeds. The final predictor of each model and pipeline is the ensemble of its 15 fold models, with one temperature fitted on DS1 out-of-fold predictions.

*Metric and intervals.* The primary metric is macro-F1 over N, S, V and F; macro-F1 over N, S and V is the registered secondary metric. Intervals are 95 % percentile bootstraps over whole records (DS2) or whole patients (INCART), 10,000 resamples, shared by every model within a test set so that comparisons are paired.

*Order of work.* The plan, with the SHA-256 hashes of the 60 frozen model files, was committed and registered on OSF first. The final evaluation then ran once on DS2 and INCART, checking every hash before reading a test signal. H3 ran once afterwards as a separate registered run. Later clarifications are dated in the plan's Deviations section.

= Results

== Sharing people inflates the score

#figure(image("../reports/figures/hero.png", width: 88%), caption: [The same kind of offline GBM: a random beat split of DS1 (deliberately wrong), cross-validation grouped by record on DS1, and the 22 DS2 records.])
#figsource("reports/figures/hero.png", "readme-figures")

With a random beat split, the offline GBM scores #num("leaky.gbm_offline.macro_f1") (mean ± SD over three seeds). Keeping records apart, the same kind of model scores #num("cv.gbm_offline.macro_f1") on DS1 and #num("ds2.gbm_offline.macro_f1") on DS2. Macro-F1 is used because it gives each rare class the same weight as normal beats, which make up most of every set.

== Test sets

#let variants = (("gbm_offline", [GBM, offline]), ("gbm_causal", [GBM, causal]), ("cnn_offline", [CNN, offline]), ("cnn_causal", [CNN, causal (served)]))
#let rows = (("ds2", [DS2 (22 records)]), ("ds2_no202", [DS2 without 202]), ("ds2_no232", [DS2 without 232]), ("ds2_no213", [DS2 without 213]), ("ds2_detected", [DS2, detected peaks]), ("incart", [INCART (32 patients)]))
#figure(
  table(
    columns: 5,
    align: (left, center, center, center, center),
    [Test set], ..variants.map(m => m.at(1)),
    ..rows.map(r => (r.at(1), ..variants.map(m => num(r.at(0) + "." + m.at(0) + ".macro_f1")))).flatten(),
  ),
  caption: [Macro-F1 over N, S, V and F, with 95 % bootstrap intervals. Each cell is a 15-model ensemble.],
)
#source("ds2.gbm_offline.macro_f1")

On DS2 the CNNs score higher than the GBMs (CNN, offline #num("ds2.cnn_offline.macro_f1")\; GBM, offline #num("ds2.gbm_offline.macro_f1")), but the intervals overlap. Leaving out record 202 changes little. Using beats found by the XQRS detector instead of the reference annotations lowers every score slightly. All four ensembles score higher on INCART than on DS2; this is not evidence of better transfer, because INCART has relatively more V beats, fewer S beats, and S beats that every model finds easier.

#figure(
  table(
    columns: 4,
    align: (left, center, center, center),
    [Ensemble on DS2], [S Se / +P], [V Se / +P], [F-F1],
    ..variants.map(m => (m.at(1), num("ds2." + m.at(0) + ".S_se_ppv"), num("ds2." + m.at(0) + ".V_se_ppv"), num("ds2." + m.at(0) + ".F_f1"))).flatten(),
  ),
  caption: [Per-class sensitivity (Se) and positive predictive value (+P) on DS2.],
)
#source("ds2.gbm_offline.S_se_ppv")

#figure(image("../reports/figures/confusion_ds2.png", width: 92%), caption: [DS2 confusion matrices of the offline GBM and the offline CNN: beat counts (top) and shares of each true class (bottom).])
#figsource("reports/figures/confusion_ds2.png", "final-report")

V beats are found reliably by every model. S beats are not: the offline GBM finds few of them, and the served causal CNN misses most. F beats fail for every model. Most training F beats come from one patient (record 208) and most test F beats from another (record 213), so the models likely learned one patient's fusion beats; this was not tested.

== Registered hypotheses

#figure(
  table(
    columns: 3,
    align: (left, center, left),
    [Hypothesis], [Result \[95 % CI\]], [Verdict],
    [H1, GBM: causal minus offline, macro-F1], num("h1.gbm.macro_f1_diff"), num("h1.gbm.verdict"),
    [H1, CNN: causal minus offline, macro-F1], num("h1.cnn.macro_f1_diff"), num("h1.cnn.verdict"),
    [H2: offline GBM drop minus offline CNN drop, DS2 to INCART], num("h2.delta"), [descriptive only],
    [H3, GBM, causal: gain at k = 100 labelled beats], num("h3.gbm.gain_k100"), num("h3.gbm.verdict"),
    [H3, CNN, causal: gain at k = 100 labelled beats], num("h3.cnn.gain_k100"), num("h3.cnn.verdict"),
  ),
  caption: [The registered hypotheses and their verdicts. H2 was made descriptive by a power check on DS1 before the freeze.],
)
#source("h1.gbm.macro_f1_diff", "h2.delta", "h3.gbm.gain_k100")

*H1.* Neither model shows a loss from the causal pipeline: both intervals include zero. That does not show the pipelines are equal; the lower ends of both intervals leave losses of up to about 0.05 possible.

*H2.* The offline GBM drops by #num("h2.drop_gbm") from DS2 to INCART and the offline CNN by #num("h2.drop_cnn") (negative: both score higher on INCART). The difference has a wide interval and no verdict.

*H3.* Each DS2 record's first k labelled beats (from its first five minutes) are added to training, weighted ten times, and the record is scored on its beats after minute five. At k = 100 the causal GBM rises from #num("h3.gbm.f1_k0") to #num("h3.gbm.f1_k100") and the causal CNN from #num("h3.cnn.f1_k0") to #num("h3.cnn.f1_k100"). Both verdicts are supported, but much of the GBM's gain comes from record 232: without it the gain is #num("h3.gbm.gain_k100_no232") (added at review, not registered), and the CNN's is #num("h3.cnn.gain_k100_no232").

#figure(image("../reports/figures/h3_f1_vs_k.png", width: 82%), caption: [H3: macro-F1 on the beats after minute five against the number of labelled beats k, for DS2 and DS2 without record 232.])
#figsource("reports/figures/h3_f1_vs_k.png", "h3-figure")

== Where the models fail: record 232

Record 232 holds #num("s232.n_beats") of DS2’s #num("s_ds2.n_beats") scored S beats (#num("s232.share")). The offline GBM calls #num("s232.gbm_offline_calls_s") of them S; the offline CNN #num("s232.cnn_offline_calls_s"). An S beat normally comes early, both against the recent beats and against the record's usual interval. In record 232 most beats are S beats, so the record's median interval is itself an interval between S beats: 232’s S beats are early against the recent beats, but not against the record median. The GBM's errors are consistent with it relying on the record-normalised interval; this is a correlation, not a tested mechanism. Leaving 232 out changes the offline GBM's DS2 score more than leaving out any other record (#num("ds2_no232.gbm_offline.macro_f1") without it).

#figure(image("../reports/figures/per_record_ds2.png", width: 92%), caption: [Macro-F1 of each DS2 record for the four ensembles.])
#figsource("reports/figures/per_record_ds2.png", "final-report")

#figure(image("../reports/figures/strip_232_simple.png", width: 100%), caption: [Ten seconds of DS2 record 232 as the served causal CNN labelled it in the final run. From the saved outputs; no new prediction.])
#figsource("reports/figures/strip_232_simple.png", "readme-figures")

== Uncertainty

Split conformal prediction sets, fitted on DS1, cover #num("conformal.ds2.coverage") of DS2 beats for the served causal CNN (target 0.9), but only #num("conformal.ds2.coverage_S") of S beats; on INCART the figures are #num("conformal.incart.coverage") and #num("conformal.incart.coverage_S"). New patients and a new hospital are not exchangeable with the calibration data, so no coverage is guaranteed; the overall figure is carried by N beats.
#source("conformal.ds2.coverage")

== Comparison with the closest prior work

Alforja and Aban (medRxiv preprint, 2026) report a best DS2 macro-F1 of #num("ext.preprint_macro_f1") (record bootstrap #num("ext.preprint_interval")) for XGBoost under a similar protocol. The closest setup here, the offline GBM, gives #num("ds2.gbm_offline.macro_f1"): the preprint's value lies inside this interval.
#source("ext.preprint_macro_f1", "ds2.gbm_offline.macro_f1")

= Stage 2: one change, one new test <stage2>

Record 232 suggested a specific fault: when S beats fill a record, they set the record's median interval, and early beats stop looking early against it. Stage 2 built a feature without that fault and tested it on data the project had not used. Everything before the SVDB test used DS1 only, and no DS2 or INCART beat was scored again. Scores in this section are macro-F1 over N, S and V.

== Development on DS1

*B1, a training change for the CNN.* Curves over all 40 epochs were consistent with overfitting the training folds' records, so, by a rule fixed beforehand, the weight decay was raised once. The DS1 cross-validation score did not move (#num("cv.cnn_causal_train2.macro_f1_nsv") against #num("cv.cnn_causal.macro_f1_nsv") for the CNN, causal), but the spread over seeds is narrower.

*B2, a record reference without early beats.* The record's median interval is taken only over intervals that are not early against the last ten beats, with the cut-off fitted on the training folds. On DS1 the GBM, causal, scores #num("cv.gbm_causal_rr2.macro_f1_nsv") with B2 and #num("cv.gbm_causal.macro_f1_nsv") without.
#source("cv.gbm_causal_rr2.macro_f1_nsv", "cv.cnn_causal_train2.macro_f1_nsv")

*Noise.* The first-stage models were also scored on DS1 with recorded noise added, each beat by models that did not train on its record. Electrode motion hurts most: at 6 dB the served CNN falls from #num("noise.clean.cnn_causal.macro_f1_nsv") to #num("noise.em_6.cnn_causal.macro_f1_nsv") and the GBM, causal, from #num("noise.clean.gbm_causal.macro_f1_nsv") to #num("noise.em_6.gbm_causal.macro_f1_nsv"). The CNN was trained with mild synthetic noise and the GBM was not, so the comparison does not favour one design in general. Beat positions come from the annotations, so missed and extra beats are not counted.

#figure(image("../results/stage2/noise_curve.png", width: 100%), caption: [Macro-F1 over N, S and V on DS1 out-of-fold beats against signal-to-noise ratio, for baseline wander, electrode motion and muscle artifact.])
#figsource("results/stage2/noise_curve.png", "noise-study")

== H4: the test on SVDB

H4 said that B2 raises the score of the GBM, causal, on SVDB. The plan, the model hashes and the decision rule were frozen, committed and registered before any model was run on SVDB. The test ran once.

#let svdb_rows = (("gbm_causal", [GBM, causal]), ("gbm_causal_rr2", [GBM, causal, B2]), ("cnn_causal", [CNN, causal (served)]))
#figure(
  table(
    columns: 4,
    align: (left, center, center, center),
    [Ensemble on SVDB], [Macro-F1 (N, S, V)], [S Se / +P], [V Se / +P],
    ..svdb_rows.map(r => (r.at(1), num("svdb." + r.at(0) + ".macro_f1_nsv"), num("svdb." + r.at(0) + ".S_se_ppv"), num("svdb." + r.at(0) + ".V_se_ppv"))).flatten(),
  ),
  caption: [SVDB, reference beats, with 95 % intervals over the 78 records. Se is sensitivity, +P positive predictive value.],
)
#source("svdb.gbm_causal.macro_f1_nsv")

*H4 is #num("h4.gbm_causal_rr2.verdict").* The difference is #num("h4.gbm_causal_rr2.diff"): the interval includes zero. The gain seen on DS1 did not appear. The other comparisons were registered as descriptive; the largest is the CNN, causal, which scores lower with B2 (#num("h4.cnn_causal_rr2.diff")). The served CNN, unchanged, has its lowest macro-F1 of any test set here: it misses most S beats, and about half of the beats it calls V are not V.
#source("h4.gbm_causal_rr2.diff")

== Why it was inconclusive

This part is exploratory. It reads the saved predictions only, and its plan was committed before the tables were computed.

- *The pattern is rare.* The record reference hides #num("followup.s232_hidden_share") of the S beats in record 232, but only #num("followup.s_hidden_share") in SVDB (#num("followup.s_hidden") beats). B2 reveals #num("followup.s_revealed") of those, and the GBM then labels #num("followup.s_revealed_right") of them S.
- *Most missed S beats were already visibly early.* About two thirds of the S beats missed by the GBM, causal, are early against both references, and it still gives them another label. Small losses among the other S beats outweigh the gain: #num("followup.s_right_b2") S beats are right with B2 and #num("followup.s_right_v1") without.
- *The CNN's loss is at least partly retraining.* Many of the beats that changed label had inputs that hardly moved. The saved outputs cannot separate the two causes.

So the explanation of record 232 holds for record 232, but it is not the main reason S beats are missed on SVDB. These are descriptions, not tests; another change would need another new database.
#source("followup.s_hidden", "followup.s232_hidden_share")

= The served model

The causal CNN ensemble is exported to one ONNX graph (opset 18) holding the 15 members, their RR scalers, the temperature, the softmax and the averaging. A FastAPI service labels each beat of an uploaded ECG: class probabilities, a conformal prediction set, a low-confidence flag and an out-of-range flag. It runs on the user's own machine or in Docker without PyTorch, and continuous integration tests it and builds the image. A test checks the causal claim directly: changing the signal more than 0.45 s after a beat does not change that beat's output. The API is not hosted. The project site, #link("https://alternateacc-1.github.io/beatshift/")[alternateacc-1.github.io/beatshift], runs the same ONNX file in the reader's browser on three training strips.

= Limits

- *Few people.* 22 DS2 records (21 people not in training) and 32 INCART patients, so the intervals are wide.
- *One record decides S, one decides F.* Record 232 holds most DS2 S beats and record 213 most DS2 F beats.
- *One lead not known.* SVDB does not say which body lead ECG1 is, so lead and patients change together in that test.
- *Causal only for the classifier.* The R-peak detector uses the whole strip, and a label comes out only after the next beat; nothing was run on a live signal.
- *Development choices.* The CNN stops training after a few epochs on most folds, so it may be under-trained; the stopping rule was fixed before the freeze and kept.
- *Not a medical device.* Not for diagnosis.

= Reproducibility

Every table and figure is made by one `python -m ecg <stage>` command from the PhysioNet download, and every number in this report is read from the committed result files named under it. The final evaluation checks the SHA-256 of all 60 frozen model files and the registered plan text before it reads a test signal. The code is under the MIT licence; the data stay under their PhysioNet licence (Open Data Commons Attribution 1.0).

#set text(size: 9pt)
*References.* de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE TBME 51(7):1196–1206, 2004. · Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE EMB Magazine 20(3):45–50, 2001. · St Petersburg INCART 12-lead Arrhythmia Database, PhysioNet, doi:10.13026/C2V88N. · Greenwald SD. Improved detection and classification of arrhythmias in noise-corrupted electrocardiograms using contextual information. PhD thesis, Harvard-MIT Division of Health Sciences and Technology, 1990 (SVDB, PhysioNet, doi:10.13026/C2V30W). · Moody GB, Muldrow WE, Mark RG. A noise stress test for arrhythmia detectors. Computers in Cardiology 11:381–384, 1984 (NSTDB, PhysioNet, doi:10.13026/C2HS3T). · Moody G, Mark R. MIT-BIH Arrhythmia Database, PhysioNet, doi:10.13026/C2F305. · Pollard T, Moody BE, Lehman L, et al. PhysioNet as a global platform for biomedical research. Nature Health, 2026, doi:10.1038/s44360-026-00096-z. · Alforja EV, Aban JC. Timing and context features in machine learning classification of inter-patient ECG heartbeats on the MIT-BIH benchmark. medRxiv, 2026.
