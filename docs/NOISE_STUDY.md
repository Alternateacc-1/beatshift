# Noise study plan (Stage 2, exploratory)

Written and committed before any noisy signal is built or scored. This study is descriptive: it has no hypothesis and no verdict, and nothing in it chooses a model, a feature, a threshold or a setting. It uses DS1 only. DS2 and INCART are not read.

## Question
How does each v1 model's DS1 out-of-fold score change when real recorded noise is added to the ECG, from mild (24 dB) to severe (0 dB)?

## Models
The four v1 pipelines: GBM offline, GBM causal, CNN offline and CNN causal (the served model's members). Each DS1 beat is scored only by the fold models that did not train on its record or use it for early stopping, exactly as in the v1 cross-validation (`models/cv/<model>_<pipeline>/fold<k>_seed<s>`, 3 seeds). No model is retrained. No v2 model is scored here.

## Noise
- Source: the MIT-BIH Noise Stress Test Database (NSTDB 1.0.0), its three noise records: `bw` (baseline wander), `em` (electrode motion) and `ma` (muscle artifact). They are verified against PhysioNet's SHA-256 sums and recorded in `data/manifest_stage2.json`.
- Channel: `noise1`, selected by name, for every DS1 record.
- Placement: unlike the NSTDB protocol (noise in alternating 2-minute segments after a 5-minute clean start), noise is added over the whole record, so every scored beat sees it. Each DS1 record gets its own start offset in the noise record, drawn once with seed 0 and wrapped around the end. The same offset is used at every level, for every noise type and every model.
- Levels: SNR of 24, 18, 12, 6 and 0 dB, plus the clean signal.
- SNR, following PhysioNet's `nst`: SNR = 10 log10(S / (a² N)).
  - S = P² / 8, where P is the mean peak-to-peak amplitude of the record's first 300 normal (N-class) beats, each measured from 50 ms before to 50 ms after its reference annotation on the raw MLII signal, after dropping the largest and smallest 5 %.
  - N is the square of the mean root-mean-square of the noise channel over its first 300 one-second chunks (each chunk's mean removed), after dropping the largest and smallest 5 %.
  - a is the gain applied to the noise to reach the target SNR. S is measured once per record and N once per noise type.
- The noisy signal goes through the whole v1 pipeline unchanged (`ecg.features.record_features`: filtering, peak snapping to the reference beat positions, windows and features, both pipelines). Beat positions are the reference annotations, as in the v1 cross-validation; no beat detector is run.

## Measures
- Main: pooled N, S, V macro-F1 over all scored DS1 beats, per model, noise type and level, as mean ± SD over the 3 seeds (the same pooling as the v1 CV table).
- Secondary: S-F1 and V-F1, and 4-class macro-F1, the same way.
- For the served CNN (causal): the share of beats flagged as out of range by the v1 OOD bands, per level. Descriptive only.
- Check: at the clean level the study reproduces the v1 CV numbers (GBM exactly; CNN logits within 1e-5 of the saved out-of-fold logits). If it does not, the code is fixed before any noisy result is looked at.

## Caveats written now
- The CNN was trained with augmentation: Gaussian noise at 20–30 dB SNR and baseline wander (DECISIONS, 2026-12-10). Its robustness at the clean end of this range is partly trained in. The GBM had no augmentation. A gap between them at 24 or 18 dB is therefore not evidence that one architecture is more robust in general.
- The `nst` signal power is a sine-wave approximation, so the dB scale is comparable with NSTDB-based work, not with SNRs defined from mean signal power.
- Reference beat positions remove detection errors, which noise would add in practice. Scores here are an upper bound for noisy use.
- 22 DS1 records, 3 seeds: the SD shows seed variation, not record variation. No interval is reported and no level is called a "breaking point".

## Outputs
- `results/stage2/noise_scores.csv`: one row per model, noise type and level, with mean and SD of each measure and the MLflow run ID.
- `results/stage2/noise_curve.png`: main measure against SNR, one panel per noise type, one line per model.
- The site's noise dial: the served CNN run in the browser on the three DS1 strips at each level of one noise type, with the curve from `noise_scores.csv` beside it. The strips' noisy windows are built by the same Python code.

## Command
`python -m ecg noise-study` (DS1 only; writes the outputs above; refuses to run if `results/stage2/noise_scores.csv` exists).
