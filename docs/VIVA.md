# Viva notes

Short, plain explanations of each part of the project, then likely questions with short
answers. Numbers come from the files in `results/`.

## The modules, one line each

- `data/download.py`: downloads mitdb and incartdb from PhysioNet and checks every file's SHA-256 against a manifest, so the data can never change silently.
- `data/records.py`: reads one lead of a record, chosen by name (MLII or II), never by position, because record 114 has its leads swapped. INCART is resampled from 257 to 360 Hz.
- `data/labels.py`: maps the annotation symbols to the AAMI classes N, S, V, F, Q and refuses any symbol it does not know.
- `data/splits.py`, `data/beats.py`: the de Chazal DS1/DS2 split by record, the INCART patient map, and 5 folds on DS1 grouped by record.
- `preprocess.py`: band-pass filter (forward-backward offline, forward only causal), the edge rule that drops beats too close to the start or end, R-peak snapping, the amplitude scale and the beat windows.
- `features.py`: RR-interval features and morphology features (QRS width, amplitudes, correlation with a running median template).
- `models/gbm.py`, `models/cnn.py`, `train.py`, `cv.py`: LightGBM and a small 1D CNN with an RR branch, trained fold by fold with early stopping on a different fold than the one scored.
- `calibrate.py`: one temperature per model, fitted on DS1 out-of-fold logits; the 15 members' calibrated probabilities are averaged.
- `conformal.py`: split conformal prediction (LAC); the marginal threshold q defines the prediction set and the low-confidence flag.
- `ood.py`, `ood_windows.py`: percentile bands of four simple signals (RR interval, amplitude scale, R amplitude, noise) and the out-of-range limit X; the window check looks at 100-beat runs of DS1.
- `metrics.py`, `bootstrap.py`, `evaluate.py`: per-class and macro scores, and bootstrap intervals that resample records or patients, not beats.
- `final_eval.py`: the one-time evaluation on DS2 and INCART, which refuses to run unless every frozen file matches the pre-registration.
- `rpeaks.py`, `eval_features.py`: XQRS R-peak detection and features for any list of beat positions; the API uses both.
- `export.py`: puts the 15 causal CNNs, their RR scalers, the temperature, softmax and averaging into one ONNX graph and checks it against torch.
- `api/`: the FastAPI service. `inference.py` does the work, `app.py` handles HTTP, `schemas.py` describes the response.
- `benchmark.py`: model size, latency and peak memory for the CNN and the GBM.

## What happens to an uploaded file, step by step

1. The upload is at most 20 MB (413 otherwise). A `.npy` or `.csv` file needs `fs` and `units="mV"`; a WFDB upload is one `.hea` and one `.dat`, and the lead is picked by name (MLII, then II, or the one named).
2. The strip is checked: `fs` a whole number between 100 and 1000 Hz, at most 30 minutes, no NaN, not flat (peak-to-peak at least 0.01 mV). Failures give a 422 with the reason.
3. If `fs` is not 360 Hz, the strip is resampled with the same function used for INCART.
4. XQRS finds R peaks over the whole strip.
5. `eval_features.beat_features` builds the causal windows and RR features, exactly as in the final evaluation's detected-peak rows. Beats in the first 7 s, the first and last beat, and beats on a flat or broken stretch are dropped.
6. The ONNX ensemble gives calibrated probabilities for N, S, V and F.
7. The marginal conformal set and the `low_confidence` flag are added, and the share of out-of-range beats is computed. A warning is raised only with at least 100 beats and a share above X.
8. The response lists every beat with its probabilities, plus counts, notes, the model version, the latency and the disclaimer. One JSON log line records sizes and timings, never the signal.

## Likely questions

1. **Why not a random train/test split?** Beats from one patient look alike, so a random split puts the same patient on both sides and measures memory of the patient. Our leaky random split scores far higher than the patient-wise split; that gap is the point of the project.
2. **What is DS1/DS2?** The de Chazal split of the 44 non-paced MIT-BIH records into two halves of 22 records with different patients. DS1 is for development, DS2 for the final test only.
3. **Why also INCART?** A different hospital, different equipment, lead II and a different sampling rate. It tests whether the model travels beyond MIT-BIH.
4. **What does "causal" mean here?** Everything a beat uses comes from the signal before its R peak plus 0.45 s after it: forward-only filter, scale from the previous 10 s, RR from earlier beats. A beat is classified 0.45 s after it happens. XQRS in the API still looks at the whole strip, so peak detection is not causal.
5. **Why no predictions in the first 7 s?** The forward filter needs about 5 s to settle, and the amplitude scale needs 2 s of settled signal.
6. **What is macro-F1 and why use it?** The mean of the per-class F1 scores over N, S, V and F, so the rare classes count as much as N. Accuracy would be about 90 % for a model that always says N.
7. **How good is the served model?** Causal CNN on DS2: macro-F1 0.582 [0.530, 0.600]; INCART 0.615 [0.494, 0.684]; on XQRS peaks instead of reference beats, DS2 0.574 [0.517, 0.593]. F is near zero everywhere.
8. **Why are the intervals so wide?** They resample records or patients, not beats, because beats within a patient are not independent. With 22 records, one unusual record moves the score a lot.
9. **What is temperature scaling?** Dividing the logits by one number T fitted on DS1 out-of-fold predictions, so that a predicted 0.9 is right about 90 % of the time. It changes confidence, not the predicted class.
10. **What does `low_confidence` mean?** The top calibrated probability is below 1 - q = 0.583, the threshold from conformal prediction on DS1. It marks about 6 % of DS2 beats. Most missed S beats are flagged, but about a quarter of DS2's S beats are confidently wrong, so it is not an error detector.
11. **Why can a prediction set be empty?** A class is in the set if its probability is at least 0.583. If no class reaches that, the set is empty; since 0.583 > 0.5, a set never holds two classes.
12. **Is the 90 % coverage guaranteed?** Only if new beats are exchangeable with the DS1 beats used to fit q. New patients are not, so coverage is measured, not promised: 0.913 on DS2 and 0.941 on INCART, mostly through N beats; S beats only 0.12 and 0.49.
13. **What is the out-of-range warning?** A beat is out of range if its RR interval, amplitude scale, R amplitude or noise lies outside the middle 99 % of DS1 beats. A strip with at least 100 beats is flagged if more than X = 21.9 % of them are out of range. It flags 2 of 22 DS1 records, 3 of 22 DS2 records and 14 of 75 INCART records. It is a simple check, not a validated shift detector.
14. **Why a 100-beat minimum?** X was fitted on whole 30-minute records. On DS1, 100-beat runs are flagged more often than whole records (12.9 % of runs against 2 of 22 records on reference beats, 15.1 % on XQRS beats), so shorter strips would raise more false alarms.
15. **How do you know the API preprocesses exactly like training?** It calls the same functions (tests check the identity), those files are pinned by a test to the commit of the final evaluation, and two golden DS1 snippets must give the values built through the final evaluation's own code.
16. **How do you know the ONNX file is the frozen model?** Export refuses unless all frozen model files match the SHA-256 in the pre-registration, then compares ONNX with torch (largest difference about 2e-7). The API refuses to start if the ONNX hash differs from `metadata.json`.
17. **Why ONNX and not torch in the container?** onnxruntime is small and fast on a CPU; torch would make the image much larger and is only needed for training.
18. **What did the pre-registration protect against?** Choosing models, thresholds or temperatures after seeing test results. Everything was frozen, hashed and registered before DS2 and INCART were evaluated once.
19. **Biggest failure modes?** S beats in rhythms where early beats are the norm (record 232 holds 75 % of DS2's S beats), F beats (mostly one patient per database), noise (XQRS finds "beats" in pure noise), paced rhythms (excluded from training), other leads.
20. **What would you monitor on real patients?** The out-of-range share and low-confidence rate per recording over time, the label mix against what clinicians confirm, XQRS detection counts against heart rate, latency, and every input that failed validation. Not that this model should be used on patients: it is a research demo.
21. **What would you do next?** More S-beat data from other databases, a causal R-peak detector, and a labelling workflow if patient adaptation were ever used.
22. **Why is the CNN's H3 gain so small?** Only its head (the last two layers) is fine-tuned, on 100 patient beats among about 50,800 DS1 beats. Each patient beat is weighted 10 times a DS1 beat of the same class, but that is still a small share of the training loss, and its S-F1 was already 0.564 at k = 0. The gain, +0.029 [0.001, 0.046], comes almost entirely from record 232; without it, it is +0.008 with an interval reaching 0.
23. **Why does record 232 dominate H3?** It holds 75 % of DS2's S beats, and its S beats are only early relative to the recent beats, so a model trained on other patients misses them. A few labelled beats from the patient teach the model that patient's rhythm: the GBM's macro-F1 on 232 rises by 0.71. Without 232 the GBM's gain is +0.073 [0.011, 0.114].
24. **Why is k = 500 not really 500?** The labelled beats must come from the first 5 minutes after the 7 s warm-up, and many records have fewer than 500 beats there (median 360). So k = 500 means "all labelled beats up to minute 5". The verdict was registered at k = 100, where every record gave 100 beats.
25. **Why keep the frozen temperatures after fine-tuning?** They are part of the registered model, and refitting them would need labelled data from the patient's test period, which H3 does not have. For one model a temperature never changes the predicted class, but the ensembles average softmax(logits / T) over their members, so a temperature can flip a few beats where the members are close. That is one more reason it stayed fixed: changing it would have changed predictions for a reason unrelated to the labelled beats.
