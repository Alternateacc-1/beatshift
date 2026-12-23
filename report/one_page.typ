// One-page summary of BeatShift. Every score comes from numbers.json, as in main.typ, and
// tests/unit/test_report.py checks it. Build: typst compile --root . report/one_page.typ

#let numbers = json("numbers.json")
#let num(key) = numbers.at(key).text
// The score without its interval, for running text.
#let score(key) = num(key).split(" ").at(0)
#let accent = rgb("#1f4fa3")
#let step(title, body) = block(width: 100%, inset: (left: 8pt, y: 1pt), stroke: (left: 2pt + accent))[
  #text(weight: "bold", size: 10.5pt)[#title] \
  #text(size: 10pt)[#body]
]

#set document(title: "BeatShift: one-page summary", author: "Tejas Mogare")
#set page(paper: "a4", margin: (x: 1.9cm, top: 1.6cm, bottom: 1.4cm))
#set text(size: 10.5pt, lang: "en")
#set par(leading: 0.58em)
#show heading: set text(size: 11.5pt, fill: accent)
#show heading: set block(above: 1.1em, below: 0.55em)
#show link: set text(fill: accent)

#text(size: 19pt, weight: "bold")[BeatShift] #h(0.5em) #text(size: 10pt)[Tejas Mogare · version 1.1.0] \
#text(size: 10pt)[#link("https://github.com/Alternateacc-1/beatshift")[github.com/Alternateacc-1/beatshift] · #link("https://alternateacc-1.github.io/beatshift/")[alternateacc-1.github.io/beatshift]]

#text(size: 11.5pt)[*Heartbeat classifiers look almost perfect when tested on the people they learned from. This project measures what is left when they are not, finds where the models fail, and tests one change on new data.*]

= The main result

#grid(columns: (12fr, 11fr), gutter: 14pt, align: horizon,
  image("../reports/figures/hero.png", width: 100%),
  [
    The same kind of model (gradient-boosted trees) scores *#score("leaky.gbm_offline.macro_f1")* when beats are split at random, *#score("cv.gbm_offline.macro_f1")* when no person is on both sides, and *#num("ds2.gbm_offline.macro_f1")* on the standard test half, MIT-BIH DS2.

    The score is macro-F1 over four beat types, so rare abnormal beats count as much as normal ones. One of the 22 test records comes from a man who is also in training; without it the score is #score("ds2_no202.gbm_offline.macro_f1").
  ],
)

= From a failure to a registered test

#grid(columns: (1fr, 1fr), gutter: 9pt, row-gutter: 9pt,
  step([1\. Failure found], [One test record, 232, holds #num("s232.share") of the supraventricular (S) beats in DS2. The offline trees label #num("s232.gbm_offline_calls_s") of them S. In that record early beats are the norm, so they no longer look early.]),
  step([2\. Change built], [The record's usual interval is computed without its early beats. The change was developed on training data only.]),
  step([3\. Registered test], [The plan, the model hashes and the decision rule were registered on OSF before any model was run on a new database, SVDB (78 records, #num("counts.SVDB.S") scored S beats). It ran once.]),
  step([4\. Result: #num("h4.gbm_causal_rr2.verdict")], [Causal trees, macro-F1 over N, S and V: a difference of #num("h4.gbm_causal_rr2.diff"). The interval includes zero.]),
)
#v(3pt)
#step([5\. Explained from the saved predictions (exploratory)], [The pattern behind record 232 is rare in SVDB: it affects #num("followup.s_hidden_share") of the S beats, against #num("followup.s232_hidden_share") in record 232. About two thirds of the S beats the causal trees missed were already visibly early, so timing alone does not explain the misses.])

= What was built

- *A reproducible pipeline*: from the PhysioNet download to every table and figure, one command per stage, with automated tests on every push to main.
- *Two kinds of model*, each in an offline and a causal version: gradient-boosted trees and a small 1D CNN. The causal version uses nothing later than 0.45 s after a beat.
- *An API* (FastAPI, ONNX, Docker) that labels each beat of an ECG and marks the ones it is unsure about, and a static site that runs the same model in the browser.
- *Two registered plans* on OSF, with every deviation dated and listed.

= Limits

- *S beats stay hard.* The CNN behind the API finds #score("ds2.cnn_causal.S_se_ppv") of them on DS2 and #score("svdb.cnn_causal.S_se_ppv") on SVDB. Fusion beats fail for every model.
- *Few people*: 22 test records in DS2, 32 patients in INCART and 78 records in SVDB, so most intervals are wide.
- *Research software.* Not a medical device. Not for diagnosis.

#v(1fr)
#line(length: 17.2cm, stroke: 0.5pt + luma(170))
#text(size: 8.5pt)[
  Registered plans: #link("https://doi.org/10.17605/OSF.IO/JRH3P")[doi.org/10.17605/OSF.IO/JRH3P] and #link("https://doi.org/10.17605/OSF.IO/FXTQJ")[doi.org/10.17605/OSF.IO/FXTQJ] · Archive: #link("https://doi.org/10.5281/zenodo.25113221")[doi.org/10.5281/zenodo.25113221] \
  Brackets are 95 % bootstrap intervals over records. Data: PhysioNet (MIT-BIH Arrhythmia, INCART, MIT-BIH Supraventricular Arrhythmia and Noise Stress Test databases), Open Data Commons Attribution 1.0.
]
