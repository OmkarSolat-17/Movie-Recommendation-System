# WP2/WP3 MovieLens 100K inner-fold tuning record

- Run started: `2026-12-20T13:25:50.825549+00:00`
- Source/base commit: `029f6b6e55acad749492c685258b8c46f2275212`
- Working tree dirty at run: `True`
- Status: **completed_full_search_and_outer_training_refit**

## Outer-training-only data provenance

- Dataset: MovieLens 100K (`u.data` + static `u.item` catalog).
- Outer training rows: 69,090; users: 943; items seen in outer training: 1,574.
- Outer-training-only fingerprint: `a6dcef47e38207cb22fe7d1f527d6d88324842eb5e81568efe2c693990487e7a`.
- Whole `u.data` source SHA-256 (integrity metadata only): `06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490`.
- `u.item` SHA-256: `553841ebc7de3a0fd0d6b62a204ea30c1e651aacfb2814c7a6584ac52f2c5701`; catalog-ID fingerprint: `de347435d851a12e524e73908506fad97b6b40fe6c23cc7be15f2438e38a2449`.
- The existing 70/15/15 chronological outer split was reconstructed from `u.data` user/movie/timestamp fields. The rating field was parsed only for selected outer-training rows; held-out rating values were not used or passed to tuning. No official outer validation/test metrics were computed.

## WP2 folds and ranking cohorts

Timestamp ties use ascending movie ID; exact `(user_id, timestamp, movie_id)` ties fail. Per-user targets are earliest 60%, 70%, and 80%, followed by the next 15%; later rows are excluded. Small-history rounding is recorded in the JSON alongside every user's exact boundary keys.

| Fold | Train target | Train rows | Validation rows | Excluded later | Train users | Validation users | Ranking cohort | Candidate count min / median / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train_60_next_15 | 60% | 41,065 | 10,825 | 17,200 | 943 | 943 | 883 | 1373 / 1653.0 / 1675 |
| train_70_next_15 | 70% | 47,921 | 10,825 | 10,344 | 943 | 943 | 884 | 1322 / 1648.5 / 1673 |
| train_80_next_15 | 80% | 54,892 | 10,825 | 3,373 | 943 | 943 | 892 | 1270 / 1645.0 / 1672 |

Eligible user ID lists and full per-user train/validation/excluded boundaries are in the JSON record. The cohort requires at least one validation rating ≥4 and at least one fold-training-unseen catalog item; no empty cohort was silently dropped.

## WP3 grid and checkpoint/selection rules

- Grid: 24 settings; factors `(10, 20, 40)`, learning rates `(0.002, 0.005)`, bias regularization `(0.01, 0.05)`, factor regularization `(0.02, 0.1)`.
- Seed `42`, max `50` epochs, patience `5`, WP1 default initialization standard deviation `0.01`.
- Each epoch is evaluated on that fold's validation data. Best checkpoint: highest NDCG@10, then lower validation RMSE on an exact NDCG tie; an exact tie on both keeps the earlier epoch. Stop after five epochs without a new lexicographic best.
- Configuration selection: highest mean fold NDCG@10, lowest sample standard deviation (`ddof=1`), lowest mean fold RMSE, fewer factors, then ascending canonical `(factors, learning rate, lambda_bias, lambda_factor)` order. Comparisons use unrounded values; aggregate values are shown to 12 decimals in Markdown and JSON retains full precision.
- Final fit epoch count: median of the selected configuration's three fold-best epochs; the final fit uses complete outer training only and is not scored on outer validation/test.

## Actual-data preflight and gates

- Preflight fold: `train_60_next_15`; all three factor counts were warmed up and measured on actual MovieLens data.
- Peak process RSS: 0.1439 GiB / 1.0000 GiB limit (154,533,888 bytes).
- Estimated total runtime including setup, preflight, all 72 fits, final refit, and 20% safety margin: 44.67 minutes / 60.00 minutes limit.
- Runtime gate: **PASS**; memory gate: **PASS**; overall: **PASS**.

| Factors | Epochs | Warm-up train (s) | Median post-warm-up train (s) | Median validation (s) | Parameter arrays (bytes) | Objective first → last | Best NDCG@10 / RMSE / epoch |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 6 | 0.3799 | 0.4276 | 0.0839 | 210,760 | 20543.265537 → 17634.455801 | 0.073535 / 1.013075 / 1 |
| 20 | 6 | 0.4618 | 0.3860 | 0.0776 | 402,360 | 20516.233301 → 17619.744256 | 0.075102 / 1.013142 / 1 |
| 40 | 6 | 0.4476 | 0.4645 | 0.0866 | 785,560 | 20573.291908 → 17628.406166 | 0.071695 / 1.013235 / 1 |

### Preflight epoch curves

Each row gives `epoch: NDCG@10 / RMSE / training objective` in the order observed; per-epoch timings are in the JSON record.

| Factors | Epoch curve (NDCG@10 / RMSE / objective) |
|---:|---|
| 10 | 1: 0.07354 / 1.01307 / 20543.26554; 2: 0.07136 / 0.99116 / 19218.66121; 3: 0.05863 / 0.98022 / 18539.81628; 4: 0.05602 / 0.97341 / 18132.68867; 5: 0.04771 / 0.96926 / 17851.67762; 6: 0.05101 / 0.96680 / 17634.45580 |
| 20 | 1: 0.07510 / 1.01314 / 20516.23330; 2: 0.06998 / 0.99107 / 19189.99417; 3: 0.05860 / 0.97974 / 18529.94811; 4: 0.05716 / 0.97350 / 18134.89150; 5: 0.05306 / 0.96938 / 17844.44123; 6: 0.04841 / 0.96680 / 17619.74426 |
| 40 | 1: 0.07169 / 1.01323 / 20573.29191; 2: 0.07135 / 0.99081 / 19202.04983; 3: 0.06520 / 0.97996 / 18532.90410; 4: 0.05374 / 0.97499 / 18115.53020; 5: 0.05067 / 0.96956 / 17833.09123; 6: 0.05201 / 0.96824 / 17628.40617 |

## Full 24-configuration, three-fold search (72 fits)

| Factors | LR | λbias | λfactor | Fold 60% NDCG / RMSE / epoch | Fold 70% NDCG / RMSE / epoch | Fold 80% NDCG / RMSE / epoch | Mean NDCG | Sample SD | Mean RMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.002 | 0.01 | 0.02 | 0.078776974 / 1.020454109 / 2 | 0.071628852 / 1.061117893 / 1 | 0.075308408 / 1.047451375 / 1 | 0.075238078057 | 0.003574580202 | 1.043007792352 |
| 10 **SELECTED** | 0.002 | 0.01 | 0.10 | 0.078776974 / 1.020454107 / 2 | 0.071628852 / 1.061117893 / 1 | 0.075308408 / 1.047451375 / 1 | 0.075238078057 | 0.003574580202 | 1.043007791931 |
| 10 | 0.002 | 0.05 | 0.02 | 0.078776974 / 1.020457260 / 2 | 0.071628852 / 1.061119274 / 1 | 0.075308408 / 1.047453032 / 1 | 0.075238078057 | 0.003574580202 | 1.043009855221 |
| 10 | 0.002 | 0.05 | 0.10 | 0.078776974 / 1.020457259 / 2 | 0.071628852 / 1.061119273 / 1 | 0.075308408 / 1.047453032 / 1 | 0.075238078057 | 0.003574580202 | 1.043009854800 |
| 10 | 0.005 | 0.01 | 0.02 | 0.073535372 / 1.013074801 / 1 | 0.067423125 / 1.029839133 / 1 | 0.068533284 / 1.011504544 / 1 | 0.069830593434 | 0.003256094642 | 1.018139493021 |
| 10 | 0.005 | 0.01 | 0.10 | 0.073535372 / 1.013074799 / 1 | 0.067423125 / 1.029839132 / 1 | 0.068533284 / 1.011504546 / 1 | 0.069830593434 | 0.003256094642 | 1.018139492406 |
| 10 | 0.005 | 0.05 | 0.02 | 0.073535372 / 1.013078665 / 1 | 0.067423125 / 1.029843442 / 1 | 0.068533284 / 1.011509648 / 1 | 0.069830593434 | 0.003256094642 | 1.018143918465 |
| 10 | 0.005 | 0.05 | 0.10 | 0.073535372 / 1.013078663 / 1 | 0.067423125 / 1.029843441 / 1 | 0.068533284 / 1.011509650 / 1 | 0.069830593434 | 0.003256094642 | 1.018143917850 |
| 20 | 0.002 | 0.01 | 0.02 | 0.078579519 / 1.042422313 / 1 | 0.071452363 / 1.035154813 / 2 | 0.074852238 / 1.046559116 / 1 | 0.074961373554 | 0.003564830971 | 1.041378747283 |
| 20 | 0.002 | 0.01 | 0.10 | 0.078579519 / 1.042422312 / 1 | 0.071452363 / 1.035154811 / 2 | 0.074852238 / 1.046559116 / 1 | 0.074961373554 | 0.003564830971 | 1.041378746390 |
| 20 | 0.002 | 0.05 | 0.02 | 0.078579519 / 1.042423569 / 1 | 0.071452363 / 1.035158278 / 2 | 0.074852238 / 1.046560774 / 1 | 0.074961373554 | 0.003564830971 | 1.041380873745 |
| 20 | 0.002 | 0.05 | 0.10 | 0.078579519 / 1.042423568 / 1 | 0.071452363 / 1.035158276 / 2 | 0.074852238 / 1.046560774 / 1 | 0.074961373554 | 0.003564830971 | 1.041380872851 |
| 20 | 0.005 | 0.01 | 0.02 | 0.075102203 / 1.013141689 / 1 | 0.064769736 / 1.027666497 / 1 | 0.070055623 / 1.010221331 / 1 | 0.069975854252 | 0.005166695532 | 1.017009839149 |
| 20 | 0.005 | 0.01 | 0.10 | 0.075102203 / 1.013141687 / 1 | 0.064769736 / 1.027666493 / 1 | 0.070055623 / 1.010221331 / 1 | 0.069975854252 | 0.005166695532 | 1.017009837292 |
| 20 | 0.005 | 0.05 | 0.02 | 0.075102203 / 1.013145544 / 1 | 0.064769736 / 1.027670776 / 1 | 0.070076986 / 1.010226373 / 1 | 0.069982975094 | 0.005166875159 | 1.017014230860 |
| 20 | 0.005 | 0.05 | 0.10 | 0.075102203 / 1.013145542 / 1 | 0.064769736 / 1.027670772 / 1 | 0.070076986 / 1.010226373 / 1 | 0.069982975094 | 0.005166875159 | 1.017014229004 |
| 40 | 0.002 | 0.01 | 0.02 | 0.075358253 / 1.043063572 / 1 | 0.072046861 / 1.058292788 / 1 | 0.078206749 / 1.047036090 / 1 | 0.075203954428 | 0.003082841523 | 1.049464149841 |
| 40 | 0.002 | 0.01 | 0.10 | 0.075358253 / 1.043063572 / 1 | 0.072046861 / 1.058292787 / 1 | 0.078206749 / 1.047036085 / 1 | 0.075203954428 | 0.003082841523 | 1.049464147793 |
| 40 | 0.002 | 0.05 | 0.02 | 0.075358253 / 1.043064869 / 1 | 0.072046861 / 1.058294258 / 1 | 0.078206749 / 1.047037730 / 1 | 0.075203954428 | 0.003082841523 | 1.049465618878 |
| 40 | 0.002 | 0.05 | 0.10 | 0.075358253 / 1.043064869 / 1 | 0.072046861 / 1.058294256 / 1 | 0.078206749 / 1.047037725 / 1 | 0.075203954428 | 0.003082841523 | 1.049465616830 |
| 40 | 0.005 | 0.01 | 0.02 | 0.071694638 / 1.013234505 / 1 | 0.068028051 / 1.026002246 / 1 | 0.072280139 / 1.011303185 / 1 | 0.070667609157 | 0.002304594017 | 1.016846645195 |
| 40 | 0.005 | 0.01 | 0.10 | 0.071694638 / 1.013234506 / 1 | 0.068028051 / 1.026002241 / 1 | 0.072280139 / 1.011303171 / 1 | 0.070667609157 | 0.002304594017 | 1.016846639442 |
| 40 | 0.005 | 0.05 | 0.02 | 0.071694638 / 1.013238641 / 1 | 0.068028051 / 1.026006656 / 1 | 0.072280139 / 1.011308060 / 1 | 0.070667609157 | 0.002304594017 | 1.016851119285 |
| 40 | 0.005 | 0.05 | 0.10 | 0.071694638 / 1.013238642 / 1 | 0.068028051 / 1.026006652 / 1 | 0.072280139 / 1.011308047 / 1 | 0.070667609157 | 0.002304594017 | 1.016851113533 |

### Frozen settings for later integration

- Selected: factors `10`, learning rate `0.002`, bias regularization `0.01`, factor regularization `0.1`, seed `42`, initialization std `0.01`.
- Three-fold mean NDCG@10 `0.075238078057`, sample SD `0.003574580202`, mean fold RMSE `1.043007791931`.
- Fold-best epochs `[2, 1, 1]`; median/final-fit epochs `1`.
- Final full-outer-training fit: `1` epochs; training objective `36455.248687`; elapsed `0.83` s. No outer validation/test score was computed.

Completed 72/72 configuration/fold fits. Total elapsed including setup/preflight/search/final fit: 4.72 minutes.

## Reproducibility

- Re-run command: `python scripts/run_wp2_wp3.py --data-dir /tmp/mrs-ml100k-m1/ml-100k` (the JSON and Markdown outputs use the documented default paths).
- Exact source-file hashes, environment versions, fold/cohort details, per-epoch preflight curves, all fold metrics (if run), and gate calculations are in the sibling JSON record.
- The recorded source commit is the parent/base commit visible at execution; `source_file_sha256` identifies the exact source files used for the run. Any post-run report-only repair and its corrected script hash are noted below.
- No changes were made to the default CLI or the six existing recommender algorithms.

- Superseded run (excluded from all results): An initial full exploratory run used binary floating-point floor for the 70% prefix; two histories of 90 and 180 interactions were each one row short. The fold code was corrected to exact integer rational floor/ceiling arithmetic, then the actual-data preflight, all three ranking-cohort checks, all 72 configuration/fold fits, selection, and the final outer-training refit were repeated. This record contains only the corrected run; no metrics from the discarded run were used.
- Post-run report-only change: After the corrected run completed, aggregate metrics in the Markdown table were increased to 12 decimal places so exact metric tie-breaks are visible, a rerun command was recorded, the discarded rounding run was documented, and missing-RSS rendering was made explicit. JSON retains full precision; no split, model, metric, tuning, or fit code changed.
- Current report-script SHA-256: `17399f4901168f53aea73dbb8c62d1b38f908cc8475f9fd58e2fca19b3b25e16`; the hash captured at experiment execution remains unchanged in the JSON.