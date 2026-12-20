# Local validation record

> **Addendum (WP4/WP5):** the public model registry has an opt-in seventh candidate,
> `explicit_mf`. Existing six-model CLI defaults and the old `svd` implementation
> remain unchanged. Use `--include-explicit-mf` to add this fixed candidate to the
> two-way comparison or validation selection. Its configuration and observed-only
> objective are documented in [Explicit MF](explicit-mf.md).

Executed on 2026-10-23 with Python 3.11.2 and the pinned dependencies in
`requirements-dev.lock`. These are local results, not a claim that hosted CI passed.

| Command | Observed result |
| --- | --- |
| `ruff check .` | All checks passed |
| `ruff format --check .` | 11 files already formatted |
| `pytest -q` | 22 passed in 1.08s |
| `movie-recommender --help` | Exit 0; CLI options displayed |
| `python -m pip check` | No broken requirements found |
| Synthetic CLI experiment below | Exit 0; all six models produced finite results |

## Synthetic end-to-end smoke test

```bash
python examples/make_demo.py
movie-recommender --data-dir data/demo --k 3 --user-id 101
```

8 users, 12 movies, 48 interactions; 32 training and 16 held out using the default
per-user temporal split. Four test users have a relevant held-out item. Results
below are rounded to six decimal places; the CLI writes full precision JSON with
input hashes and package versions.

| Model | RMSE | MAE | Precision@3 | Recall@3 | NDCG@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global mean | 1.463421 | 1.261719 | 0.333333 | 0.750000 | 0.545395 |
| Item mean | 2.100760 | 1.895833 | 0.000000 | 0.000000 | 0.000000 |
| Popularity | — | — | 0.083333 | 0.250000 | 0.125000 |
| SVD | 2.263846 | 1.750000 | 0.333333 | 0.750000 | 0.545395 |
| Content | 2.025271 | 1.719443 | 0.416667 | 1.000000 | 0.815465 |
| Hybrid | 1.771445 | 1.352351 | 0.416667 | 1.000000 | 0.815465 |

**These are synthetic functional checks, not MovieLens accuracy evidence.** The
hybrid does not beat global mean on RMSE even on this toy fixture. No real
MovieLens benchmark was run in this environment. Python 3.12 is configured for
hosted CI but was not executed locally. Real-data performance, scalability and
production recommendation quality remain unverified.

## Shareable-report follow-up (2026-10-24)

Executed locally with Python 3.11 and the pinned dependencies:

- `pytest -q`: **34 passed in 1.12s**.
- `ruff check .`: all checks passed.
- `ruff format --check .`: 17 files already formatted.
- `python -m pip check`: no broken requirements.
- `git diff --check`: passed.
- Synthetic generation and CLI with `--markdown docs/demo-report.md`: exit 0;
  produced the checked-in example report from 32 training / 16 test interactions.

Reporting tests check missing versus zero metrics, external-title escaping, and
Markdown generation through the real CLI. No new MovieLens benchmark or local
Python 3.12 run was performed for this follow-up. Hosted CI results are separate.

## Milestone 1.2 staged verification (2026-12-18)

The following were focused local checks at individual implementation stages, not
the final full-regression result:

| Stage | Focused command/result |
| --- | --- |
| Evaluation API | `pytest -q tests/test_pipeline.py`: 23 passed |
| Selection and refit | `pytest -q tests/test_selection.py`: 6 passed |
| CLI integration | Four focused test modules: 32 passed; CLI `--help` exited 0 |
| Report rendering | `pytest -q tests/test_reporting.py tests/test_cli_selection.py`: 4 passed |

Ruff lint and format checks passed at each stage. The focused tests use synthetic
fixtures; those checks alone are not a real MovieLens benchmark.

## Milestone 1.2 final regression and MovieLens 100K experiment (2026-12-18)

Local environment: Python 3.13.18, NumPy 2.4.6, pandas 2.3.3, and
scikit-learn 1.9.1. The installed requirements passed `python -m pip check`.

| Final check | Observed result |
| --- | --- |
| `pytest -q` | **85 passed in 1.50s** |
| `ruff check .` | All checks passed |
| `ruff format --check .` | 21 files already formatted |
| `PYTHONPATH=src python -m movie_recommender.cli --help` | Exit 0; both workflows/options displayed |
| `git diff --check` | Passed during final review |

### MovieLens 100K validation-selection run

Command:

```bash
PYTHONPATH=src python -m movie_recommender.cli \
  --data-dir /tmp/mrs-ml100k-m1/ml-100k \
  --select-on-validation \
  --output /tmp/mrs-m12-selection.json \
  --markdown /tmp/mrs-m12-selection.md
```

The input files matched the previously recorded MovieLens 100K hashes:

- `u.data`: `06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490`
- `u.item`: `553841ebc7de3a0fd0d6b62a204ea30c1e651aacfb2814c7a6584ac52f2c5701`

The per-user chronological split produced 100,000 interactions:

| Partition | Interactions | Share | Users represented |
| --- | ---: | ---: | ---: |
| Train | 69,090 | 69.090% | 943 |
| Validation | 15,455 | 15.455% | 943 |
| Test | 15,455 | 15.455% | 943 |

All six default configurations were fitted on train and compared on validation
using NDCG@10 with relevance threshold 4. The validation ranking cohort contained
905 users.

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | Ranking users |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| global_mean | 1.159942 | 0.961482 | 0.021989 | 0.025903 | 0.028461 | 905 |
| item_mean | 1.055844 | 0.845194 | 0.000221 | 0.000395 | 0.000330 | 905 |
| popularity | — | — | 0.053591 | 0.073189 | **0.072981** | 905 |
| svd | 2.484674 | 2.220407 | 0.004751 | 0.003069 | 0.009353 | 905 |
| content | 1.477288 | 1.206262 | 0.014807 | 0.018198 | 0.020350 | 905 |
| hybrid | 2.077452 | 1.822157 | 0.003094 | 0.002346 | 0.006134 | 905 |

The frozen winner was **popularity** with unrounded validation NDCG@10
`0.072981021983447344`. Its stored configuration was `factors=20`, `seed=42`,
`alpha=0.7` (the popularity scorer does not use rating-error metrics). After
refitting that configuration on train + validation, the one final test evaluation
reported:

- Test interactions/users: **15,455 / 943**; ranking cohort: **895 users**
- Precision@10: **0.06256983240223464**
- Recall@10: **0.07841569373821278**
- NDCG@10: **0.08363798184122044**
- RMSE/MAE: unavailable for popularity counts, not zero

No competing candidate was evaluated on test for selection. These are offline
MovieLens 100K measurements, not evidence of production recommendation quality.
The CI Python 3.11/3.12 matrix and hosted CI were not run locally for this change.
The temporary validation environment did not have the installed `movie-recommender`
console-script wrapper, so CLI help and the experiment were run through
`python -m movie_recommender.cli`; the packaged console-script installation path was
not independently exercised here. No dependency installation was performed.

## WP4/WP5 source verification

Before the controlled outer-validation run, the implementation passed these local
checks:

- `PYTHONPATH=src pytest -q`: **126 passed in 1.67s**.
- `ruff check .`: all checks passed (Ruff 0.17.2).
- `ruff format --check .`: 33 files already formatted.
- `git diff --check`: passed.
- `python -m pip check`: no broken requirements.

Ruff was installed into the session's Python environment from the existing locked
dev requirement because the executable was not present; `pyproject.toml` and
`requirements-dev.lock` remain unchanged. The controlled seven-model result is
recorded in the [WP4/WP5 outer-validation report](experiments/wp4-wp5-outer-validation.md)
and its JSON companion.
