# Why H4 was inconclusive: exploratory follow-up plan

Written and committed after the registered SVDB result (H4 inconclusive, `docs/RESULTS.md`) and before anything below is computed. It is exploratory: no hypothesis, no verdict, no p-values. It explains the registered result; it cannot change it.

## Limits set now
- Only saved outputs are used: the SVDB reference and detected beats, their drop reasons and the saved member logits (`results/stage2/svdb/`, checked against the SHA-256 in `run.json`), plus SVDB annotations and signals for descriptive tables.
- No model is run, fitted or scored on anything new. No variant is tried. Counts and per-record S F1 come from the saved predictions of the registered ensembles.
- For comparison: DS1 features, labels and saved out-of-fold predictions, and the annotations and saved features of DS2 record 232. No DS2 score is computed.
- No frozen file, registered number or existing RESULTS.md section changes.
- Nothing here is a reason to test again on SVDB. A better fix would need another new database.

## Already seen
The registered tables, and three things looked at with them: the GBM, causal labels 2,671 S beats correctly without B2 and 2,636 with it; 1,866 beats get a different label; record 865 (1,818 S beats) has 2 correct either way. XQRS misses are 959 V, 102 N and 20 S.

## Definitions
- RR columns are the v1 ones. `local` is `rr_prev_local`, `rec` is `rr_prev_rec`, causal pipeline unless said otherwise.
- B2 `rec` depends on the member's cut-off c. Shares are computed for each of the five fold cut-offs and averaged. Tables with one value per beat use the median cut-off, c = 0.9222.
- **Premature:** `local` < c. **Clearly premature:** `local` < 0.8 (the bin of the DS2 error analysis). Bins: below 0.8, 0.8 to 0.9, 0.9 to 1.0, 1.0 and above.
- **Hidden S beat:** premature, but v1 `rec` >= c, so the record reference hides it. **Revealed by B2:** hidden, and B2 `rec` < c. These are the only S beats the B2 idea is aimed at.
- **S-to-S median:** more than half of the record's intervals within 2 % of its median interval have an S beat at both ends.
- **Moved:** |B2 `rec` - v1 `rec`| above 0.01; **clearly moved:** above 0.05.
- Per-record S F1 is compared only in records with at least 10 S beats.

## Questions, the guess for each, and what is computed
1. **Does SVDB contain the pattern of DS2 record 232?** Guess: rarely. Per record: S share, S-to-S median or not, share of S beats that are hidden, and revealed. The same for the DS1 records and for DS2 record 232.
2. **How much did B2 change `rec`?** Guess: little. Share of beats moved and clearly moved, per record and per class; the same on DS1.
3. **Are the missed S beats premature?** Guess: many are not, and no RR reference can reach those. For the GBMs with and without B2: `local` and `rec` (v1 and B2) of S beats labelled right and wrong, and S sensitivity per `local` bin.
4. **Where did B2 help or hurt the causal GBM?** Per record: S F1 with and without B2, against S share, longest run of S beats, share of S beats in runs of three or more, share of N beats below c (irregular rhythm), share of beats moved, and any rhythm annotations. Rank correlations, as description only.
5. **Why did B2 hurt the causal CNN?** Guess: RR inputs outside the DS1 training range. Share of standardised RR inputs outside each fold's training range, v1 and B2; which beats switched to V, by true class, record and how far `rec` moved; and the same count for each pair of members. If beats whose inputs hardly moved switch as often as the others, the cause is the retrained weights, not the new input values.
6. **Why are most XQRS misses V beats?** Per missed and found V beat: distance to the nearest detection, interval before the beat, amplitude and width against the record's N beats, and the record.
7. **How much of the S weakness is not RR?** Guess: some is shape or lead. S sensitivity of the GBM, causal in the same `local` bins on DS1 out-of-fold and on SVDB; clearly premature S beats called N against those called S, by shape features; and how far SVDB's N beats sit outside the DS1 range, RR features against shape features. The lead and the patients change together, so this cannot separate them.

Any other explanation found on the way is reported as found on the way.

## Output
`python -m ecg svdb-followup` writes the tables to `results/stage2/svdb_followup/`.
