# Pre-registration

**Status: FROZEN (2026-12-10).** Committed on its own before any DS2 or INCART prediction or metric was computed. This file is not edited after that commit. Deviations go in the "Deviations" section at the bottom, with the reason.

## Question
How much of the inter-patient performance gap in single-lead heartbeat classification is due to deployment constraints (causal processing) and to patient or hospital shift, and how cheaply can it be closed?

## Data and protocol
- Training and model selection: MIT-BIH DS1 (22 records), 5-fold cross-validation grouped by record. Fold file: `results/folds.json`. When fold k is scored, fold (k+1) mod 5 is used for early stopping and the other three folds train, so no reported DS1 number comes from a fold that was also used to stop training.
- Internal test (primary): the standard MIT-BIH DS2, 22 records. Record 202 comes from the same subject as training record 201, so DS2 has 21 subjects not seen in training plus one that was.
- Co-reported internal test: DS2 without 202 (21 records, no subject overlap with DS1). It appears next to DS2 in the README main table, with its own interval.
- External test: INCART, lead II, resampled to 360 Hz, 75 records from 32 patients.
- Classes: N, S, V, F (AAMI EC57). Q is reported but excluded from all scores below.
- Beat set: the first and last beat of each record, beats whose (training-widened) window could cross the record edge, and beats annotated in the first 7 s of a record are dropped, by a label-free rule applied identically to both pipelines and every database. The 7 s are the forward filter's 5 s start-up transient (measured on DS1) plus 2 s of settled signal for the causal amplitude scale. Offline and causal models are therefore scored on exactly the same beats, so H1 is a paired comparison.
- Frozen models: commit `42fafd7be16c227ba1167b624670e93e5b3752b6`, config hash `d642f99a147c` (feature settings hash `568269de019a`), seeds 0, 1, 2. The model files themselves are pinned by the hashes in "Frozen artifacts" below.

## Final predictor
- One ensemble of 15 models per model type and pipeline: the 5 CV-fold models × 3 seeds.
- One temperature T, fitted on the pooled single-model DS1 out-of-fold logits (all 3 seeds).
- Each member's logits are divided by T and passed through softmax, then the 15 probability vectors are averaged. The predicted class is the argmax.

## Frozen artifacts
Model files are not stored in git, and the commit hash only pins the code. The files used by the final evaluation are pinned here instead. The evaluation script checks every file against this list and refuses to run on a mismatch.

| Model | Pipeline | Fold | Seed | File | SHA-256 |
|---|---|---|---|---|---|
| GBM | offline | 0 | 0 | `models/cv/gbm_offline/fold0_seed0.txt` | `1b0653f29844064e58803f8fe5a011955c82f9f8664d3e3ee351798b60112c5a` |
| GBM | offline | 0 | 1 | `models/cv/gbm_offline/fold0_seed1.txt` | `4730cf80fa354c1ad94e6bf5a9073151b2ca80d51a6925c31c834d8cf1b55745` |
| GBM | offline | 0 | 2 | `models/cv/gbm_offline/fold0_seed2.txt` | `05187c20b99ac68d2aeb989934599edf1cd1fa7cbd943d18afc1d8a11ec2bf1e` |
| GBM | offline | 1 | 0 | `models/cv/gbm_offline/fold1_seed0.txt` | `a997f6c4c203a0e5523a77787c7c5655d294fc490695dcaf9beb73ff1414c713` |
| GBM | offline | 1 | 1 | `models/cv/gbm_offline/fold1_seed1.txt` | `31f15ed54ab31b061f19b8174f7ff6d06e4850e491042830a855ee691a2784c2` |
| GBM | offline | 1 | 2 | `models/cv/gbm_offline/fold1_seed2.txt` | `011986cb1fe4023520d2775ebabf8fc87abd65d35d2db26e0137b263ee2df8a0` |
| GBM | offline | 2 | 0 | `models/cv/gbm_offline/fold2_seed0.txt` | `59956d51e318b988202648b4a850c7916182053bb53b174e7d6475afa381d6e3` |
| GBM | offline | 2 | 1 | `models/cv/gbm_offline/fold2_seed1.txt` | `f0d9eac87ee959ce93b008444a0afabed6f6a30ecc05112ef0d79ba9e2e2e237` |
| GBM | offline | 2 | 2 | `models/cv/gbm_offline/fold2_seed2.txt` | `8dd0ecc1fe2ee47f1f6114af0c1f0706b20c713fb26d0b5ec1deb876356dde27` |
| GBM | offline | 3 | 0 | `models/cv/gbm_offline/fold3_seed0.txt` | `e0ba2e90d53e236dd4785e2fc799c475d1597a73bb0cd59bfdcec66fac10bd1e` |
| GBM | offline | 3 | 1 | `models/cv/gbm_offline/fold3_seed1.txt` | `163022e386b9c1ac7a32ff8e59e68ea9f220f14f405360494a131581585987fd` |
| GBM | offline | 3 | 2 | `models/cv/gbm_offline/fold3_seed2.txt` | `95dbe5c93c008d73d50473900b987476ec701ff255deba15d5900c5de72756cf` |
| GBM | offline | 4 | 0 | `models/cv/gbm_offline/fold4_seed0.txt` | `9bbbceac989e9073c86a94622245f691111624cb427a71391730a5a99dcbba77` |
| GBM | offline | 4 | 1 | `models/cv/gbm_offline/fold4_seed1.txt` | `a317bc38e65ed9c5703377d3692793a4e5fdde985b5d09f71bc0713f2b43f6e8` |
| GBM | offline | 4 | 2 | `models/cv/gbm_offline/fold4_seed2.txt` | `747e166de91681ada2d73c766bd1611da66e462daf22058813c02051104743f6` |
| GBM | causal | 0 | 0 | `models/cv/gbm_causal/fold0_seed0.txt` | `a2551eb14a083287db85e140520cea576504974d1c67abc0a840a0c91b972746` |
| GBM | causal | 0 | 1 | `models/cv/gbm_causal/fold0_seed1.txt` | `e04dd03934ca9294a41ddf3862c144597a8f047fb34ce1b9088b3738988f51aa` |
| GBM | causal | 0 | 2 | `models/cv/gbm_causal/fold0_seed2.txt` | `4a73873fc4f2226e621780080035dc08b34318b2fff6cbc84874ed700d8b1b37` |
| GBM | causal | 1 | 0 | `models/cv/gbm_causal/fold1_seed0.txt` | `0d84ad65ef3df9cf76e184af6c02a37446bbcda0c9428a1c1439ffa748c8349f` |
| GBM | causal | 1 | 1 | `models/cv/gbm_causal/fold1_seed1.txt` | `93e5757a907afc1d0d5e75ecfddf8ce655073c7ce7c6329465fa0f5be66ebd22` |
| GBM | causal | 1 | 2 | `models/cv/gbm_causal/fold1_seed2.txt` | `4aa4ce8d5bb48b2e65dbb496ff21517858d58c0617cbc96fe528af5798d33ae3` |
| GBM | causal | 2 | 0 | `models/cv/gbm_causal/fold2_seed0.txt` | `fd4a94b10a1b11046b827cb78a8897dd36268626b323ea493730214fdbdb5831` |
| GBM | causal | 2 | 1 | `models/cv/gbm_causal/fold2_seed1.txt` | `e286180d027cbb639aa5911dc2c75e4ae064531f61bb3a6a30f642e2eb0e6f77` |
| GBM | causal | 2 | 2 | `models/cv/gbm_causal/fold2_seed2.txt` | `087b2efba59822a3ea1f6a54ff345b9f79873d3a4eb43e2143faca999b536962` |
| GBM | causal | 3 | 0 | `models/cv/gbm_causal/fold3_seed0.txt` | `66fabda974e899ff78c4bf586d6b5052e19a1379e5ead25e71f9ca0914e51979` |
| GBM | causal | 3 | 1 | `models/cv/gbm_causal/fold3_seed1.txt` | `e0c81fa3d820fd2816d80ad9762bfe66049dca95806764b45f6fa7791f8ff723` |
| GBM | causal | 3 | 2 | `models/cv/gbm_causal/fold3_seed2.txt` | `cbd73917b34a51d007b44b99f840d4ecb1d3e238bf63e5094a010e890fbc4795` |
| GBM | causal | 4 | 0 | `models/cv/gbm_causal/fold4_seed0.txt` | `cdf23c69a419f93a93ae0b3bed1ec651a246c0103434714cbc79499eda19aa09` |
| GBM | causal | 4 | 1 | `models/cv/gbm_causal/fold4_seed1.txt` | `6a45ad95d5de64d2879dc87702768c62cbbdb15a4a15b2cf1652f2f98ed9b983` |
| GBM | causal | 4 | 2 | `models/cv/gbm_causal/fold4_seed2.txt` | `4a4b0c4bae2a9a444c3829277d7834fdadc08031f533b666085d2245a5a83e78` |
| CNN | offline | 0 | 0 | `models/cv/cnn_offline/fold0_seed0.pt` | `57b3d6aeeed8ac50b2a964437c5a261a455c3bcef7b79bb34200116333bb7def` |
| CNN | offline | 0 | 1 | `models/cv/cnn_offline/fold0_seed1.pt` | `051eae7500e6453d4e3225540fb86ec70cc24c16870aea56e5aec7eb398cbada` |
| CNN | offline | 0 | 2 | `models/cv/cnn_offline/fold0_seed2.pt` | `3ecd2e61ca05539dfbd1278a17992995931475fbd7e2cb3824fd2800b10f4664` |
| CNN | offline | 1 | 0 | `models/cv/cnn_offline/fold1_seed0.pt` | `640d561a5a46196a5307abae7b9b83275fd690d49ef09d67bff0cba97683cb73` |
| CNN | offline | 1 | 1 | `models/cv/cnn_offline/fold1_seed1.pt` | `adbe97e9e827d6ea2f4f2491eb86850fe948838632015d7d9d0fa5180f5861e6` |
| CNN | offline | 1 | 2 | `models/cv/cnn_offline/fold1_seed2.pt` | `5b8da27b08b2b271ceef18460189bfce9af24f4df50690a74a54b5343172c960` |
| CNN | offline | 2 | 0 | `models/cv/cnn_offline/fold2_seed0.pt` | `37e23780086a597ad446a5f7887c6aad3aad6c5f2a86b9f984adb073e5250f92` |
| CNN | offline | 2 | 1 | `models/cv/cnn_offline/fold2_seed1.pt` | `6e80931ddb065b6e6c172c79d41152458c46951ed173855b4f64200031f9836c` |
| CNN | offline | 2 | 2 | `models/cv/cnn_offline/fold2_seed2.pt` | `10dbf7db740fa9de7c13160537838a9a639e2ee3a61eaa0d87838ce5ea2e4256` |
| CNN | offline | 3 | 0 | `models/cv/cnn_offline/fold3_seed0.pt` | `d7795790c1d065a126470948e97ad7f0a1e0de3d51966fdbc2786d5a6a4678ab` |
| CNN | offline | 3 | 1 | `models/cv/cnn_offline/fold3_seed1.pt` | `6bcdb8557c653ea7519b1b45652f35ce02817cd24e9cb1f3a1baa84b7463865e` |
| CNN | offline | 3 | 2 | `models/cv/cnn_offline/fold3_seed2.pt` | `ebcde43cfac566a42ffcb79780618f37bacb54dbd3b2ed641e96e190c3263980` |
| CNN | offline | 4 | 0 | `models/cv/cnn_offline/fold4_seed0.pt` | `4c0d0a3de40bd25656a12fcc8cbce84ce8ea387bd8768693eda7d32b8d389510` |
| CNN | offline | 4 | 1 | `models/cv/cnn_offline/fold4_seed1.pt` | `961c4c69e9a1c4a2f871d85c4c24fde7720721e435fc0158171f0ef5491d3292` |
| CNN | offline | 4 | 2 | `models/cv/cnn_offline/fold4_seed2.pt` | `6f40e3a27f89334a4dae497048baa7de1175eaa0a478ce37337a84198caaf77c` |
| CNN | causal | 0 | 0 | `models/cv/cnn_causal/fold0_seed0.pt` | `aa2fa6a7d44167d6e8fa088274a6faea0b9ae5af7103eadf90cb26ccfe2de88e` |
| CNN | causal | 0 | 1 | `models/cv/cnn_causal/fold0_seed1.pt` | `62e90c92fa6d6824ec2e362bce9f5305ccb0f0495a938d74cd8c8537eec85e40` |
| CNN | causal | 0 | 2 | `models/cv/cnn_causal/fold0_seed2.pt` | `5b1caec481e921011303c6ca1a942b91e6be6c2cecd3a9a8c531faa0a4213bc2` |
| CNN | causal | 1 | 0 | `models/cv/cnn_causal/fold1_seed0.pt` | `923567d2f84dc3ebba6639880525af2ded6a50fc0dfc044db7b0a9f1fe891541` |
| CNN | causal | 1 | 1 | `models/cv/cnn_causal/fold1_seed1.pt` | `96dfb8ea7e772c8ed8ed85576dd45a508f9ec8bcfaae04a9a3d6c484ef29ef5d` |
| CNN | causal | 1 | 2 | `models/cv/cnn_causal/fold1_seed2.pt` | `3f7eb3cebf8992ce0124bcdc147b311c3cbe341051efbc3afc3609f7f7cbf77a` |
| CNN | causal | 2 | 0 | `models/cv/cnn_causal/fold2_seed0.pt` | `d09027848264ffc5af356d09602a4131955ea0c083c923228027420a5fe94610` |
| CNN | causal | 2 | 1 | `models/cv/cnn_causal/fold2_seed1.pt` | `5ecdf9fbc7ac64840337eaecb69129564900a0fe90bfed688debcc4ca8cee7bd` |
| CNN | causal | 2 | 2 | `models/cv/cnn_causal/fold2_seed2.pt` | `6b2468dea965a864cf2ccc11b86c7d53fd8ede05df09e7ecf7dee6d9ba758421` |
| CNN | causal | 3 | 0 | `models/cv/cnn_causal/fold3_seed0.pt` | `4f26c7c3498fc83b2be0858bbf5b02879af06aeb98df4ed0281dee674eb6b9d3` |
| CNN | causal | 3 | 1 | `models/cv/cnn_causal/fold3_seed1.pt` | `e1da67ca1eb284d96b8a120bbc609221680b0d06ea12fa1a064e0434c5938b02` |
| CNN | causal | 3 | 2 | `models/cv/cnn_causal/fold3_seed2.pt` | `597d7a2c45543e3974a3fe78f1b54f8f451681cc3f3e04a2205cc2012e35f834` |
| CNN | causal | 4 | 0 | `models/cv/cnn_causal/fold4_seed0.pt` | `f45b4a1cbd01c953756e0203d77cb1fdc5ca8aa799c55090dd8e20b7818b68c8` |
| CNN | causal | 4 | 1 | `models/cv/cnn_causal/fold4_seed1.pt` | `7bad11644e14bc81b79b4a4fb87f1bdfdc96e85d31df6627fd28e45c45b8cc2a` |
| CNN | causal | 4 | 2 | `models/cv/cnn_causal/fold4_seed2.pt` | `b9a9414897d37d8d2b42bf93e645881ba4cf8f9d4d53833c6bd2af8540e3566e` |

(60 files. Each GBM `.txt` file has a `.json` file next to it with its provenance; the CNN `.pt` files carry it inside.)

DS1-fitted values used in phases 5–7 (conformal thresholds, OOD bands and the record threshold X) are stored in `results/conformal_thresholds.json` and `results/ood_bands.json` at the frozen commit, and are copied into "Uncertainty and distribution shift" below.

Fitted temperatures (from the pooled single-model DS1 out-of-fold logits):

| Model | Pipeline | Temperature T |
|---|---|---|
| GBM | offline | 1.534171100228295 |
| GBM | causal | 1.2631700209356227 |
| CNN | offline | 1.0127290264387383 |
| CNN | causal | 1.0129056802112861 |

## Primary metric
Macro-F1 over N, S, V and F, pooled over all beats in the test set, from the final predictor above.

The DS1 cross-validation headline uses the same definition: macro-F1 pooled over all out-of-fold beats, computed per seed.

## Secondary metric
Macro-F1 over N, S and V. F beats are concentrated in one record on each side (89.9% in record 208 in DS1, 373 of 415 beats; 93% in record 213 in DS2), so F-F1 mostly measures a single patient.

## Uncertainty
- 95% percentile bootstrap intervals, 10,000 resamples.
- Resampling unit: record for DS2, patient for INCART.
- Differences between models use a paired bootstrap (the same resampled records for both models).
- Every reported DS2 and INCART value comes from the single 15-model ensemble. The spread across the 3 seeds is reported from DS1 cross-validation only (mean ± SD of the pooled out-of-fold macro-F1 over seeds).

## Hypotheses and decision rules

**H1 – cost of causality.**
- Comparison: the causal pipeline (forward-only zero-state filter, previous-RR features only, past-only normalisation: amplitude scale = MAD of the filtered signal over [max(5 s, peak − 10 s), peak), median-beat correlation against the running median of earlier beats) against the offline pipeline, for both the GBM and the CNN on DS2.
- The causal pipeline still uses 0.45 s of signal after each R peak (the end of the beat window), so "causal" means "usable in real time with a 0.45 s delay".
- Prediction: causal macro-F1 is lower, and most of the loss is in S-class F1.
- Supported if: the 95% interval of (causal − offline) macro-F1 lies entirely below 0 for that model. The S-class part is supported if the interval of the S-F1 difference also lies below 0 and its point estimate is the largest in magnitude among the four classes.

**H2 – simple features transfer better.**
- Comparison: offline GBM against offline CNN.
- Prediction: the drop in macro-F1 from DS2 to INCART is smaller for the GBM.
- Statistic: Δ = (F1_DS2 − F1_INCART)_GBM − (F1_DS2 − F1_INCART)_CNN. GBM and CNN are paired within each database; DS2 (records) and INCART (patients) are resampled independently.
- Power check (done in phase 3, on DS1 out-of-fold predictions only): Wp = width of the 95% paired record-bootstrap interval of (GBM − CNN) macro-F1. Δ combines two independent terms of this kind, so its expected width is about √2 · Wp.
  - Result: Wp = 0.0765, √2 · Wp = 0.1082 (DS1 offline GBM 0.5062 vs CNN 0.4806, difference 0.0256, 95% interval [−0.0132, 0.0634]; 22 records, 10,000 resamples, seed 0; `results/h2_power.csv`).
  - If √2 · Wp > 0.10, H2 is reported as **descriptive only**: Δ and its interval are shown, with no supported / not supported verdict. Decision: **descriptive**.
- If judged, supported if: the 95% interval of Δ lies entirely below 0.

**H3 – a few labelled beats help** (phase 6, run after phases 4–5; registered now; conditional).
- If phase 6 is not run, H3 is reported as "not run", not dropped.
- Pipeline: causal, for both models. One verdict per model (GBM, CNN).
- Labelled beats: for each DS2 record, the candidates are its scored beats (N, S, V, F; never Q) annotated from 7 s up to minute 5, in time order. The first k candidates are labelled, k ∈ {0, 20, 50, 100, 250, 500}. If a record has fewer than k candidates, all of them are used, and the real k is reported per record (median and range for each nominal k).
- Test beats: the record's scored beats (Q excluded) annotated after minute 5. They are identical for every k.
- Weighting (both models): class weights 1/√count computed on the combined training set (all DS1 scored beats plus the labelled patient beats), then each patient beat's weight is multiplied by 10.
- GBM: for each record and k, retrain on all DS1 scored beats plus the k labelled beats, with the frozen hyperparameters, a fixed 91 boosting rounds (the median best iteration of the 15 causal CV fold models; range 30–456) and no early stopping, for 3 seeds (0, 1, 2) combined with the ensemble rule. F1_0 comes from the same procedure with k = 0 (all DS1, 91 rounds, 3 seeds), not from the frozen 15-member ensemble, so F1_k − F1_0 measures only the patient beats.
- CNN: for each record and k, each of the 15 frozen causal members keeps its convolutional and RR branches fixed (BatchNorm in evaluation mode, the member's own RR scaler) and only its head (the two linear layers after the concatenation) is fine-tuned on all DS1 scored beats plus the k labelled beats: AdamW, learning rate 1e-3, weight decay 1e-4, batch 256, 20 epochs, no early stopping, no augmentation (central 252-sample window), seeded with the member's training seed. The 15 fine-tuned members are combined with the ensemble rule. F1_0 comes from the same fine-tuning with k = 0.
- Temperature: retrained GBMs and fine-tuned CNN members keep the frozen temperature of their model type (causal pipeline); it is not refitted.
- Reported quantity: the absolute gain F1_k − F1_0 (macro-F1, and S-F1 alongside) with its paired record-bootstrap interval (the same resampled records for k and 0). No "share of the gap closed" ratio is reported, because the leaky score comes from a different set of beats.
- Supported if: at k = 100, the 95% interval of F1_100 − F1_0 lies above 0.

## Number of verdicts and multiplicity
- Six supported / not-supported verdicts are possible: H1 for the GBM and for the CNN, each with its S-class part (four), and H3 for the GBM and for the CNN (two). H2 is descriptive (power check above), so it gives no verdict.
- No correction for multiple comparisons. Each verdict uses its own 95% interval, and the six are reported as separate results, not combined into one claim. Everything outside H1–H3 is descriptive.

## Secondary analyses (descriptive, no claims)
- DS2 without record 232 and without 213.
- DS2 with detected R peaks (XQRS, 150 ms matching tolerance).
- Per-record table and leave-one-record-out sensitivity.
- Calibration: ECE and a reliability diagram on DS2 and INCART.
- Balanced accuracy and MCC for every row.
- Comparison with published results (indicative only; protocols differ).

## Uncertainty and distribution shift (phase 7; registered now; descriptive, no verdicts)
All values below were fitted on DS1 only, before any DS2 or INCART prediction existed. The DS1 summaries are in-sample (fitted and described on the same beats) and only show what the rules do.

**Conformal prediction.**
- Score: LAC, s(x, c) = 1 − p(c | x), on the temperature-scaled ensemble probabilities. Class c is in a beat's prediction set when s(x, c) ≤ q_c.
- Calibration set: DS1 out-of-fold predictions only (50,789 scored beats). Per beat, the three seeds' temperature-scaled probabilities are averaged with the ensemble rule. On DS2 and INCART each beat is scored by all 15 members, so the calibration set is close to, but not identical with, the final predictor.
- Target coverage 1 − α = 0.90. A threshold is the ⌈(n + 1)(1 − α)⌉-th smallest calibration score of the beats it is fitted on.
- Model: causal CNN ensemble (primary); offline CNN ensemble co-reported.
- Method: marginal LAC is primary: one threshold for all classes defines the prediction sets and the low-confidence flag. Mondrian LAC (one threshold per class) is secondary and reported in full. Reason (decided on the DS1 values below): Mondrian reaches 90% coverage of S and F only by putting S and F in most sets, which would make nearly every beat low-confidence. Marginal sets carry no per-class guarantee, and the S and F coverage is reported to show this.
- DS1 thresholds (`results/conformal_thresholds.json`):

| Pipeline | Method | q_N | q_S | q_V | q_F |
|---|---|---|---|---|---|
| causal | marginal | 0.4169 | 0.4169 | 0.4169 | 0.4169 |
| causal | Mondrian | 0.3231 | 0.9987 | 0.7777 | 0.9931 |
| offline | marginal | 0.2942 | 0.2942 | 0.2942 | 0.2942 |
| offline | Mondrian | 0.2158 | 0.9981 | 0.6814 | 0.9946 |

- DS1 sets, in-sample (`results/conformal_ds1.csv`):

| Pipeline | Method | Coverage | N | S | V | F | Mean size | Empty | Singleton | Multi |
|---|---|---|---|---|---|---|---|---|---|---|
| causal | marginal | 0.900 | 0.939 | 0.152 | 0.718 | 0.000 | 0.94 | 0.057 | 0.943 | 0.000 |
| causal | Mondrian | 0.900 | 0.900 | 0.901 | 0.900 | 0.903 | 2.38 | 0.000 | 0.076 | 0.924 |
| offline | marginal | 0.900 | 0.940 | 0.105 | 0.709 | 0.000 | 0.93 | 0.069 | 0.931 | 0.000 |
| offline | Mondrian | 0.900 | 0.900 | 0.901 | 0.900 | 0.903 | 2.45 | 0.000 | 0.094 | 0.906 |

  The CNN gives true S and F beats little probability across patients (median LAC score 0.93 for S and 0.98 for F, causal), so Mondrian reaches 90% per-class coverage only by putting S in 88% and F in 54% of all sets. Marginal LAC keeps sets small but has no per-class guarantee (S 15%, F 0%).
- Reported on DS2, DS2 without 202, and INCART, for both methods: marginal and per-class coverage (an empty set counts as a miss), mean set size, the shares of empty, singleton and multi-class sets, coverage per record (DS2) and per patient (INCART) with its spread, record- or patient-bootstrap intervals, and an abstain curve (macro-F1 on beats with a singleton set against the share of beats abstained on).
- Why descriptive: exchangeability between DS1 and new patients or a new hospital does not hold, so a drop in coverage is expected, and there is no threshold for an acceptable drop that could be justified in advance.

**Low-confidence flag (phases 5 and 7).**
- A beat is `low_confidence` when its marginal LAC prediction set does not hold exactly one class. Empty sets count as low-confidence and, for coverage, as misses.
- With one threshold for all classes a set can never hold two classes (q < 0.5), so this is the same as a top calibrated probability below 1 − q (0.583 for the causal CNN). On DS1 (causal, in-sample) it flags 5.7% of beats; the Mondrian sets would flag 92.4%.

**OOD flag.**
- Per-beat signals from the causal pipeline: `causal_rr_prev` (s), the causal amplitude scale (MAD of the filtered signal over [max(5 s, peak − 10 s), peak), mV), `causal_r_amp` (in units of that scale) and a noise index (MAD of the first difference of the causal window, leaving out R peak ± 100 ms, in units of the scale).
- Bands: 0.5th and 99.5th percentiles of each signal over all 50,797 kept DS1 beats (no labels used):

| Signal | Low | High |
|---|---|---|
| causal_rr_prev (s) | 0.3500 | 1.4194 |
| causal scale (mV) | 0.0264 | 0.2902 |
| causal_r_amp | −16.54 | 48.60 |
| noise index | 0.0201 | 0.2271 |

- A beat is out of range if any signal lies outside its band. A record is flagged if its share of out-of-range beats exceeds X.
- X = 0.2193: the 95th percentile (numpy linear interpolation) of the 22 DS1 records' shares, each measured against bands fitted on the other 21 records. With 22 values the 95th percentile falls between the second- and third-largest share, so X is coarse and is set by two records. On DS1 this flags 2 of 22 records: 205 (amplitude scale out of range in 93% of beats) and 207 (noise index out of range in 18%).
- Reported: flag rates on DS1 (leave-one-record-out), DS2, DS2 without 202 and INCART (per record; for INCART also per patient); the INCART − DS2 difference in record flag rate with a bootstrap interval (DS2 records and INCART patients resampled independently); the beat-level out-of-range share per database; macro-F1 on flagged and unflagged records, descriptive only (few flagged records are expected).

**Exact fitted values** (copied from the files at the frozen commit; the tables above are rounded).

`results/conformal_thresholds.json` (SHA-256 `9b59015af66f6891501e0ffdcdc6eb5d2552cbd195d8847805cd395b74c0c6d6`):
```json
{
 "cnn_causal": {
  "mondrian": {
   "N": 0.3231231725304955,
   "S": 0.9987190840705974,
   "V": 0.777710962888234,
   "F": 0.9930838534438072
  },
  "marginal": {
   "N": 0.4168758593813279,
   "S": 0.4168758593813279,
   "V": 0.4168758593813279,
   "F": 0.4168758593813279
  }
 },
 "cnn_offline": {
  "mondrian": {
   "N": 0.21584669992491368,
   "S": 0.9981222507651215,
   "V": 0.6814378091421769,
   "F": 0.9945743281768725
  },
  "marginal": {
   "N": 0.2942132721894106,
   "S": 0.2942132721894106,
   "V": 0.2942132721894106,
   "F": 0.2942132721894106
  }
 }
}
```

`results/ood_bands.json` (SHA-256 `74e9efbdc112627ff2980fe24f7305818290415dee0865ad0a1262dd2e854cda`):
```json
{
 "evaluation": "DS1 only: bands from all DS1 beats, X from leave-one-record-out shares",
 "bands": {
  "causal_rr_prev": {
   "low": 0.35,
   "high": 1.4194444444444445
  },
  "causal_scale_mv": {
   "low": 0.02641466073648996,
   "high": 0.29015686456971007
  },
  "causal_r_amp": {
   "low": -16.53712485108074,
   "high": 48.60051293539394
  },
  "noise_index": {
   "low": 0.02011643435806036,
   "high": 0.22714286357164234
  }
 },
 "record_threshold_x": 0.21933445863777962,
 "n_records": 22,
 "n_beats": 50797
}
```

## What will not be done
- No tuning of any kind (features, architecture, thresholds, temperature) after DS2 or INCART numbers are seen.
- No re-running of the final evaluation with changed settings. If a bug is found afterwards, it is fixed, the evaluation is re-run once with `--force`, and both runs are reported under Deviations.

## Deviations

### 2026-12-11: clarifications written before the final evaluation
Written and committed before any DS2 or INCART prediction or metric was computed. They settle details that the sections above leave open. None of them changes a model, a fitted value, a hypothesis or a decision rule. The evaluation code is newer than the frozen-model commit, but the frozen modules (preprocessing, features, data, models, training, calibration) are unchanged, the config hash is still `d642f99a147c`, and every model file is checked against the table above before any DS2 or INCART signal is read.

1. **Sensitivity rows.** "DS2 without record 232 and without 213" means two rows: DS2 without 232 and DS2 without 213 (21 records each). No row leaves out both.
2. **Which models.** Every DS2 and INCART row is reported for all four variants (GBM and CNN, offline and causal), with intervals. H1 is judged on the full 22-record DS2 only. H2 uses the full DS2 and INCART, with the offline models. All other rows are descriptive.
3. **Detected R peaks (DS2 only).**
   - Detector: `wfdb.processing.xqrs_detect` (wfdb 6.2.0) with its default settings, on the raw MLII signal at 360 Hz, over the whole record. XQRS filters the whole record forwards and backwards, so these rows are not causal, even for the causal pipeline.
   - Matching: one-to-one; a detection and a reference beat match when they are at most 150 ms (54 samples) apart. This uses `wfdb.processing.compare_annotations` with a window of 55 samples, because it matches only strictly inside the window.
   - Detections go through the same steps as reference beats: RR features from the detected positions (all detections), the same edge rule applied to the detected positions, the same peak snapping, windows and features, and rule 6 below.
   - Scored beats: exactly the beats scored in the primary DS2 row. Each takes the prediction of the detection matched to it. A beat is missed when no detection matches it, or when its matched detection was dropped by the edge rule or by rule 6. A missed beat is a false negative of its true class: it counts in that class's support and in no class's predictions.
   - Extra detections (kept, and matched to no reference beat) are not part of any F1. They are reported per record: their number, their rate per 1,000 reference beats, and their predicted classes.
   - Detections matched to a Q beat, or to a reference beat outside the scored set, are left out and counted.
4. **Bootstrap draws.** DS2 rows resample records; INCART resamples patients, with all records of a patient kept together. Each test set has one set of 10,000 draws, shared by every model and every metric on that set, so every comparison within a set is paired. The DS2 rows use seed 0 and INCART uses seed 1, so the DS2 and INCART terms of H2 are drawn independently.
5. **Classes missing from a resample.** The same rule as in the phase 3 power check, from `metrics.py`, unchanged. In each resample, per-class F1 is 2TP / (2TP + FP + FN) from the summed confusion matrix. A class with no true beats in the resample has no F1 there, even if it was predicted, and macro-F1 is the mean over the classes that are present. For example, 26 of the 388 annotated DS2 F beats are outside record 213, so a resample without 213 usually still has F beats; if it has none, its macro-F1 is the mean over N, S and V. A per-class statistic, such as the S-F1 difference in H1, is undefined in a resample where that class is missing. Each interval is taken over the resamples where its statistic is defined, and the number of undefined resamples is reported with it. For H2, a resample is undefined if any of its four terms is. (The power check had no undefined resamples.)
6. **Unusable amplitude scale.** On DS2 and INCART, a beat is dropped before features and prediction when its amplitude scale (offline: the record's MAD; causal: the MAD over the beat's own past range) is zero or not finite, or when its widened window holds a non-finite value. The rule uses only the signal. It is applied for both pipelines at once, so offline and causal stay on the same beats, and it is done in the final-evaluation code; the frozen preprocessing is not changed. As for the other drops, RR features are computed from all annotated beats first. Dropped beats are counted per database and class, as their own reason, in the edge-drop table of the final evaluation. A small but positive scale is not dropped; the OOD flag covers that case.
7. **Pre-flight.** Before the evaluation, the final-evaluation code runs once on DS2 and INCART without its model step (a test checks that no model file is opened). It reads the signals, detects the peaks, builds the features and applies the rules above. It reports only counts that need no labels: beats dropped per record and reason (reference peaks), and non-finite feature values per column (reference and detected peaks). No model is loaded, and no prediction, detection score or metric is computed. Its only purpose is to find a crash before the single run. If it shows a problem that these rules do not cover, a new dated entry is written here before the run.
8. **A stop before any metric.** The evaluation computes and saves every prediction before it computes any metric, and nothing about performance is printed, logged or written before that point (enforced by the code structure and a test). If the run stops before its first metric is computed, the cause is fixed and committed, and the run is started again; this counts as the same single run, and the stop and its cause are recorded here. A stop after that point counts as a run, and a rerun follows "What will not be done" above.
9. **Calibration.** ECE (15 equal-width confidence bins) and reliability diagrams come from the ensemble probabilities, for all four variants, on DS2 and INCART.
10. **Per-record table and leave-one-record-out.** The per-record table covers the 22 DS2 records. Leave-one-record-out is the DS2 macro-F1 with each record left out in turn, for all four variants, as point values.
11. **Q beats.** Q beats are predicted like other beats but never scored; their number and predicted classes are reported.
12. **The S part of H1.** The S part of H1 is supported only if H1 itself is supported for that model (its macro-F1 interval lies entirely below 0), the interval of the S-F1 difference also lies below 0, and the S point estimate is the largest in magnitude among the four classes. Reason: the prediction ("most of the loss is in S-class F1") assumes there is a loss, and "also lies below 0" in the H1 rule refers back to the macro-F1 interval. The S-F1 difference and its interval are reported either way. This reading was chosen before any DS2 or INCART prediction or metric, and it can only make the S part harder to support.

### 2026-12-11: clarifications written before the phase 7 analysis
Written and committed after the final evaluation (MLflow run `dd86afc98d3948dd8ed9a01483ec23ed`) and before any conformal or OOD number was computed on DS2 or INCART. They settle details that "Uncertainty and distribution shift" leaves open. None of them changes a threshold, a band or a model.

13. **Uncertainty and distribution shift (phase 7).**
    - **Inputs.** Phase 7 uses only the saved outputs of the final run (the DS2 and INCART beat tables and per-member logits), each checked against its SHA-256 in `results/final/run.json`, plus `results/conformal_thresholds.json` and `results/ood_bands.json`, each checked against its SHA-256 above. Probabilities are the temperature-scaled 15-member ensembles of the final run, with the temperatures in `run.json`. Nothing is refitted and nothing is newly predicted.
    - **Beats.** Conformal numbers use the scored beats (N, S, V, F); Q beats are left out, as in the DS1 numbers. OOD shares use all kept beats, Q included, because the bands were fitted on all kept DS1 beats.
    - **Not included.** Detected-peak beats are not part of phase 7 (not registered).
    - **Intervals.** 95% percentile intervals from the bootstrap draws of point 4: each row draws with its set's seed (DS2 rows seed 0, resampling records; INCART seed 1, resampling patients), 10,000 draws. A per-class coverage is undefined in a resample with no beats of that class; it is handled as in point 5, and the number of undefined resamples is reported.
    - **Spread.** Coverage per record (DS2) and per patient (INCART) is summarised by its median, interquartile range, minimum and maximum, with a dot plot.
    - **Abstain curve.** For each beat, the top ensemble probability is compared with a cutoff; beats below it are abstained on. The curve shows the share abstained against macro-F1 on the remaining beats (rule of point 5), for cutoffs from 0.25 to 0.99 in steps of 0.01, for the causal and offline CNN on DS2, DS2 without 202 and INCART. The registered point is the cutoff 1 − q of marginal LAC, where the kept beats are exactly those with a single-class set. Only that point carries the conformal coverage guarantee, and only for data exchangeable with DS1, which DS2 and INCART are not. The other points are descriptive, and the figure says so. Intervals are reported at the registered point only.
    - **OOD flags.** A record is flagged when its share of out-of-range beats exceeds X. An INCART patient is flagged when the share over all beats of that patient's records exceeds X. In each draw, a set's record flag rate is the share of the drawn records that are flagged (for INCART, all records of the drawn patients). The INCART − DS2 difference uses the DS2 draws (seed 0) and the INCART draws (seed 1), which are independent. The DS1 rate is the leave-one-record-out rate already in `results/ood_ds1_records.csv`.
    - **Flagged and unflagged records.** Macro-F1 is computed for the causal and offline CNN on the pooled beats of flagged records and of unflagged records, per set, without intervals. If a set has no flagged record, the row says so.

### 2026-12-11: a DS2 record used in two API smoke tests (phase 5)
While testing the serving API, after the final evaluation, the served causal CNN was run twice on DS2 record 100 (its first 30 s, then its first 60 s). The plan had named record 100 as the test snippet, and its DS2 membership was missed. The predicted labels were printed (all N). They were not compared with reference labels, no metric was computed, nothing was saved, and nothing was chosen or changed as a result. The final evaluation (commit `9d083c0`) had already run with the frozen models, so no reported number is affected. API tests and the benchmark use DS1 records 101, 201 and 215 only.

### 2026-12-11: H3 clarifications written before any H3 number
Written and committed before any H3 prediction or metric was computed. They settle details that the H3 section leaves open. None of them changes a model, a fitted value, a hypothesis or the H3 decision rule.

1. **Inputs.** H3 uses the saved final-run DS2 reference outputs (`ds2_beats.parquet` and the row-aligned `ds2_causal_windows.npy`), each checked against its SHA-256 in `results/final/run.json`, plus the phase 3 DS1 beat tables. The frozen model files and temperatures are checked against their registered SHA-256 values first. No DS2 signal is read again and INCART is not used. Outputs go to `results/h3/`.
2. **Candidates and test beats.** Q beats are removed first, from the table and the windows alike. The saved table holds one kept set for both pipelines, and the code asserts that every remaining beat has sample ≥ 2,520 (7 s at 360 Hz). Candidates are the beats with sample < 108,000 (5 min), in time order; test beats are those with sample ≥ 108,000, the same for every k. If a record has fewer candidates than k, all of them are used, and the real k is reported (median and range for each nominal k).
3. **Weights.** `per_class_weights` is computed on the combined set (all DS1 scored beats plus the labelled patient beats, unweighted counts) and scaled to mean 1 over that set, as in phase 3. Each patient beat's weight is then multiplied by 10, with no renormalisation. The GBM uses them as LightGBM sample weights. The CNN uses the per-beat cross-entropy with batch loss Σ wᵢℓᵢ / Σ wᵢ, the weighted mean that `nn.CrossEntropyLoss(weight=…)` uses in phase 3, extended to per-beat weights.
4. **GBM.** For each record and real k: frozen causal hyperparameters (`gbm_params`, deterministic, `num_threads` 4), the phase 3 causal feature columns, 91 rounds, no validation set and no early stopping, seeds 0, 1 and 2, combined with the ensemble rule at the frozen GBM causal temperature. k = 0 is one fit per seed, shared by all records. A training set that recurs (same record, same real k) is fitted once.
5. **CNN.** Each of the 15 frozen causal members starts from its own frozen head weights. The waveform and RR branches stay frozen in evaluation mode. RR features are standardised with the member's own scaler. Windows are the central 252 samples (`preprocess.central_crop`), with no augmentation. The 80 head inputs (waveform mean and RR-branch output, concatenated before the head's dropout) are computed once per beat on the CPU and reused for every epoch; the head's dropout stays active in training. A DS1 test checks, on the CPU, that the head applied to these inputs gives the same logits as the full model (tolerance 1e-6). Training runs on the CPU with torch fixed at 4 threads: AdamW, learning rate 1e-3 with cosine annealing over the 20 epochs, weight decay 1e-4, batch 256, 20 epochs, no early stopping. Shuffle order and dropout are seeded with the member's training seed. The 15 members are combined with the ensemble rule at the frozen CNN causal temperature. k = 0 is one fine-tune per member, shared by all records.
6. **Scoring gate.** The predictions of both models for every record and k are computed and saved first. Scoring starts only once all of them exist. A run record with their SHA-256 values is written before the first metric, and H3 refuses to run again once `results/h3/` holds anything.
7. **Reporting.** Macro-F1 (N, S, V, F) and S-F1 are pooled over the test beats of the 22 records, for both models and every k. Each is reported as F1_k with its interval and as F1_k − F1_0 with a paired interval, both from the DS2 bootstrap draws of point 4 (seed 0, 10,000 draws, resampling records, the same draws for every k). The verdict uses only the standard 22-record DS2, k = 100 and macro-F1, as registered. S-F1 is reported alongside, with no verdict. Descriptive only: the same results on DS2 without 202 (its subject's record 201 is in DS1), and per-record gains at every k, with each record's test-beat counts per class. F1_0 comes from the retrained and fine-tuned models on beats after minute 5, so it is not the H1 number.
8. **Dry run.** Before any DS2 computation, the same code ran on DS1 records 101, 201 and 215. Each was held out in turn, with k ∈ {0, 100}. For the GBM the record was left out of training. For the CNN only the head fine-tuning left it out, because the frozen members were trained on folds that include these records. The dry run only checked that the code runs; its numbers choose nothing and are not reported as results.
9. **Scope.** Both models and all k are run. If time forces a cut, it is decided and recorded here before scoring starts, never after an H3 number is seen.

### 2026-12-21: Stage 2, new models prompted by the DS2 error analysis
Written and committed before any Stage 2 model was trained. It changes no registered model, fitted value, hypothesis, decision rule or reported number.

1. **Why this entry exists.** The analysis of the final run (`results/analysis/`) showed that most DS2 S beats are in record 232, and that the GBM's errors there go with the record-normalised RR feature (`rr_prev_rec`), whose reference is itself an interval between S beats. This led to the RR-reference change below. "What will not be done" rules out tuning after DS2 or INCART numbers are seen. So nothing registered is tuned: the v1 models, their numbers and their verdicts stay as they are, and Stage 2 builds new, separately named v2 models.
2. **What the v2 models may use.** Every v2 choice is made on DS1 cross-validation only. No v2 model is ever scored on DS2 or INCART, and no DS2 or INCART number is computed again. The value 0.9, which appears in the DS2 analysis tables (`s_by_rr_bin_ds2.csv`, `s_rr_ds2.csv`), is not used as a cut-off.
3. **B2, RR reference.** `rr_prev_rec` divides the previous RR interval by a reference built only from earlier intervals whose ratio to the mean of the last 10 intervals (`rr_prev_local`) is at least c: a running median in the causal pipeline, the record median of such intervals in the offline pipeline. c is chosen by Youden's J between DS1 N and S beats, on the three training folds of each cross-validation round (the lowest value on ties). Each fold model stores its own c in its provenance and uses it at test time. The value fitted on all 22 DS1 records is reported but not used.
4. **B1, CNN training.** In v1 the CNN's best stop-fold epoch is 1 to 8 for every fold and seed except scored fold 3 (9 to 19), whose stop fold has no F beat. A diagnostic run (DS1 only, one seed, five folds, both pipelines) logs per epoch the training loss, the learning rate, the stop fold's weighted cross-entropy, its per-class F1, and its 4-class and N, S, V macro-F1. The scored fold is never looked at. Rule fixed now: (a) if stop-fold N, S, V macro-F1 keeps rising after the 4-class peak, stop on stop-fold N, S, V macro-F1; (b) else, if stop-fold weighted cross-entropy keeps improving after the macro-F1 peak while macro-F1 is noisy, stop on stop-fold weighted cross-entropy; (c) else, if every stop measure peaks early while training loss keeps falling, raise AdamW weight decay from 1e-4 to 1e-2, the one regularisation change. The chosen change is scored on DS1 cross-validation and reported as measured, whether or not it helps. No further attempt is made.
5. **v2 ensembles.** Same folds, seeds, ensemble rule and stop rule as v1 unless point 4 changes the stop rule; temperatures refitted on each model's own DS1 out-of-fold predictions. Five ensembles: GBM causal with B2, GBM offline with B2, CNN causal with B2, CNN causal with B1, CNN causal with B1 and B2. Each is tested whatever its DS1 result, unless it fails a check unrelated to performance (non-finite outputs, a training loss that does not fall, a failed determinism test). v2 models carry no conformal sets.
6. **Their only test.** The MIT-BIH Supraventricular Arrhythmia Database (SVDB), scored once, under a separate OSF registration made and linked to this one before any SVDB prediction. Before that registration only SVDB's files, headers and beat-label counts are read.
7. **Noise study.** A descriptive DS1 study of the v1 models under added NSTDB noise, with its own plan committed before any noisy run. Exploratory, no verdict.
8. **Unchanged.** The API keeps serving the v1 causal CNN, and every v1 number in RESULTS.md stands.
