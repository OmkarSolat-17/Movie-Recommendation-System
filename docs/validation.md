# Local validation record

This is a cumulative ledger: each dated section records only the checks and environment
for that point in time. Later entries do not imply earlier checks or experiments were
rerun.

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

## Batch 8 — Release hardening (2026-12-18)

This is a separate verification for Batch 8. The dated results above remain historical
and were not rerun. No MovieLens input data (`u.data`/`u.item`) or official test
ratings were accessed, neither historical experiment was run, and no dependencies
were installed or upgraded. Focused and full-suite tests used only synthetic fixtures
for runner/output-safety and CLI coverage.

Environment: Linux `6.1.190+-x86_64` with glibc 2.41; Python 3.13.18; NumPy 2.3.5;
pandas 2.2.3; scikit-learn 1.6.1; pytest 9.0.3; Ruff 0.17.2. This was the pre-existing
workspace environment, not a recreation of `requirements-dev.lock` (which pins NumPy
2.4.6, pandas 2.3.3, scikit-learn 1.9.1, pytest 8.4.2, and other versions). In
particular, pytest 9.0.3 is outside the declared `dev` extra range (`pytest<9`). No
claim is made that the locked environment was installed; `pip check` below applies to
the packages present in this workspace.

### Checks executed for Batch 8

| Command or verification | Observed result |
| --- | --- |
| Focused output-safety, Git-provenance, pipeline, reporting, and outer-runner tests | `PYTHONPATH=src python -m pytest tests/test_experiment_output_safety.py tests/test_cli_provenance.py tests/test_pipeline.py tests/test_reporting.py tests/test_outer_validation_runner.py -q`: **75 passed in 1.39s** |
| Full local suite, run once at the end | `PYTHONPATH=src python -m pytest -q`: **181 passed in 2.22s** |
| `ruff check .` | All checks passed |
| `ruff format --check .` | 37 files already formatted |
| `python -m pip check` | No broken requirements found |
| `git diff --check` | Passed after cleanup |
| Ignored-output verification | Both default `artifacts/experiments/` paths matched `.gitignore`; `git ls-files -- artifacts` returned no tracked files |
| Historical report integrity | All four SHA-256 hashes matched the values captured before Batch 8 edits; see the list below |

Preserved historical artifact hashes:

- `docs/experiments/wp2-wp3-movielens100k.json` — `d484fdf304e69fb064ef2c90b1979e12e02a77dae4ddaec5c7cabc644476a1db`
- `docs/experiments/wp2-wp3-movielens100k.md` — `129b4d6c6f1bb94baaf039f1cbb4f660ef6c90717496a136d270450d36a1dfab`
- `docs/experiments/wp4-wp5-outer-validation.json` — `2659929d3c5f932556e4833e345abac5c4515361699b55245b085a7eb0e6f021`
- `docs/experiments/wp4-wp5-outer-validation.md` — `4c31281ea52d66b096593f773b4ef35c3f7d6ee38d6224c023bbbcb2398fc57c`

### Inspected but not run

The checked-in `.github/workflows/ci.yml` configures hosted CI on Ubuntu with Python
3.11 and 3.12, installs the locked development requirements and editable package, then
runs Ruff, formatting, pytest, and `movie-recommender --help`. The workflow was
inspected only: hosted CI, its Python 3.11/3.12 jobs, dependency installation, and the
standalone console-script help command were not run for Batch 8. No MovieLens runner
preflight, tuning, outer-validation experiment, real-data benchmark, or test-rating
evaluation was performed.

## Batch 9 — API reliability & build reproducibility (2026-12-18)

This verification covers public `Recommender` API validation and package-build
reproducibility. The API regression tests use small synthetic DataFrames; no
MovieLens data or official test ratings were accessed, and no historical experiment
was rerun. The four archived experiment reports remain unchanged (their baseline
hashes are listed in the Batch 8 section above).

### Changes

- `Recommender.fit` now reports invalid DataFrame types and missing required columns,
  rejects empty inputs, duplicate columns/interactions/catalog IDs, non-finite or
  non-integer IDs, ratings outside finite `[1, 5]`, and training movie IDs missing
  from the catalog. Content/hybrid additionally require nonmissing string genres.
  The model API deliberately does not require unused timestamps or titles; zero and
  negative integer IDs remain valid.
- Public score, predict, and recommendation calls validate query IDs and fitted state.
  Pre-fit calls fail with `RuntimeError`; incomplete state, inconsistent indexes, and
  missing seen-item state fail clearly. Validation runs before replacing an existing
  fit, while a failure during fitting cannot leave a usable partial model.
- The six default formulas, opt-in Explicit MF integration, cold-start semantics,
  scoring/prediction behavior, recommendation ordering, and tie-breaking are covered
  by the regression suite and were not changed.
- The PEP 517 backend requirement is pinned to `setuptools==84.2.1` in
  `pyproject.toml` and repeated in `requirements-dev.lock`. README installation/API
  guidance was aligned with the 3.11+ metadata and the 3.11/3.12 CI matrix; CI now
  runs `python -m pip check` after editable installation.

### Checks executed

| Command or verification | Observed result |
| --- | --- |
| Focused API, pipeline, and Explicit MF integration tests | `PYTHONPATH=src python -m pytest tests/test_models_api_validation.py tests/test_pipeline.py tests/test_explicit_mf_integration.py -q`: **137 passed in 1.64s** |
| Full suite, run once after implementation changes | `PYTHONPATH=src python -m pytest -q`: **263 passed in 2.80s** |
| `ruff check .` | All checks passed |
| `ruff format --check .` | **38 files already formatted** |
| `python -m pip check` | No broken requirements found in the pre-existing local environment |
| Local wheel build | `python -m pip wheel --no-deps --no-build-isolation --wheel-dir /tmp/mrs-b9-wheel .` built `movie_recommendation_system-0.2.0-py3-none-any.whl`; its metadata says `Requires-Python: >=3.11`. This used the already-installed setuptools 84.2.1 and installed no packages. The temporary wheel/build metadata were not retained in the repository. |
| CLI entry-point help | `PYTHONPATH=src python -m movie_recommender.cli --help`: passed |
| Build-pin / Python declaration / CI / README coherence | Static check passed: build backend pin matches the lock; metadata declares `>=3.11`; hosted matrix is 3.11/3.12 |
| `git diff --check` | Passed |
| Historical report integrity | All four SHA-256 values match the baseline list above |

### Environment and limitations

The pre-existing local workspace environment is Python 3.13.18 with setuptools 84.2.1;
its installed runtime/test packages do not match `requirements-dev.lock`. `pip check`
therefore describes only that local environment. The wheel build validates packaging
metadata with the pinned local backend; it is not a Python-version compatibility
claim. The editable-install command and installed `movie-recommender` console-script
wrapper were not exercised locally; no package installations were performed. No
Python 3.11/3.12 environment or hosted GitHub Actions job was run. The project metadata
remains `requires-python = ">=3.11"`; only the checked-in CI matrix currently tests
3.11 and 3.12, and no 3.13 compatibility claim is made.
