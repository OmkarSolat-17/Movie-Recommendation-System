# WP4/WP5 seven-model outer-validation comparison

> Controlled validation comparison only: no hyperparameter search, model selection,
> train-plus-validation refit, or official test scoring was performed.
> This is separate from the earlier M1.2 selection/final-test experiment; no direct
> cross-experiment metric comparison is asserted.

## Split and data provenance

- Source commit: `dd0bd458640ea81facb29e18d8549bd0ebdae352`
- Run started (UTC): `2026-12-20T14:16:14.298300+00:00`
- Run completed (UTC): `2026-12-20T14:16:25.478458+00:00`
- Outer-training interactions/users: 69,090 / 943
- Outer-validation interactions/users: 15,455 / 943
- Training-row SHA-256: `a6dcef47e38207cb22fe7d1f527d6d88324842eb5e81568efe2c693990487e7a`
- Validation-row SHA-256: `78173fe03a43e33b3d16a0c01828af9f16791087543f1e348310ec94f64f85cd`
- Static catalog: 1,682 items; `u.item` SHA-256 `553841ebc7de3a0fd0d6b62a204ea30c1e651aacfb2814c7a6584ac52f2c5701`
- Split: existing per-user chronological 70/15/15 targets; timestamp, then movie ID ascending.
- Test-rating policy: only IDs/timestamps were used to determine per-user boundaries; test rating values were not converted, returned, fingerprinted, fitted on, or scored.

## Cohort and candidates

- Ranking cohort: 905 users with at least one validation rating ≥ 4; macro metrics use this same cohort.
- Candidate count per cohort user (min / median / max): 1,167 / 1,636.0 / 1,669.
- Exact candidate counts per ranking user are recorded in JSON (`ranking_cohort.candidate_counts_per_user`).
- Candidate set fingerprint: `632974b026cfc175f6b45ff0cdd81495ea3154c405cc836c2aa1e4f5acde6f4c`.
- Candidate rule: full static u.item catalog minus items seen by that user in outer training.
- Recommendation order: each model's catalog score descending; exact ties use ascending movie ID (Explicit MF uses its unclipped raw score).

## Results

| Model | Configuration | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | Ranking users |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| global_mean | `factors=20, seed=42, alpha=0.7` | 1.15994167 | 0.96148192 | 0.02198895 | 0.02590296 | 0.02846104 | 905 |
| item_mean | `factors=20, seed=42, alpha=0.7` | 1.05584413 | 0.84519370 | 0.00022099 | 0.00039527 | 0.00032957 | 905 |
| popularity | `factors=20, seed=42, alpha=0.7` | — | — | 0.05359116 | 0.07318933 | 0.07298102 | 905 |
| svd | `factors=20, seed=42, alpha=0.7` | 2.48467374 | 2.22040664 | 0.00475138 | 0.00306910 | 0.00935270 | 905 |
| content | `factors=20, seed=42, alpha=0.7` | 1.47728790 | 1.20626183 | 0.01480663 | 0.01819769 | 0.02034962 | 905 |
| hybrid | `factors=20, seed=42, alpha=0.7` | 2.07745167 | 1.82215650 | 0.00309392 | 0.00234568 | 0.00613437 | 905 |
| explicit_mf | `n_factors=10, learning_rate=0.002, lambda_bias=0.01, lambda_factor=0.1, seed=42, init_std=0.01, epochs=1` | 1.10094970 | 0.90489640 | 0.05226519 | 0.05886018 | 0.07084927 | 905 |

Popularity is a count score, so RMSE/MAE are unavailable rather than zero.
All six legacy kinds use their existing defaults. Explicit MF uses the frozen WP3 configuration above and exactly one epoch; validation did not change its settings.

## Provenance note

Batch 1's WP2/WP3 reports and timestamps were preserved unchanged. The historical JSON records execution-time runner SHA-256 eac94ad95a8816195231671daf9393ce621b0cbea0af9cc1308e5b4bb921995c; the preserved committed post-report runner hashes to 17399f4901168f53aea73dbb8c62d1b38f908cc8475f9fd58e2fca19b3b25e16. The execution-time hash does not match any retained Git blob, so that exact runner snapshot cannot be recovered. No attempt was made to reconstruct the historical runner or correct its timestamps.

The exact runner used for this comparison is committed at the source commit above; source-file SHA-256 values and runtime versions are in the JSON record.
