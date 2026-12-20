<h1 align="center">🎬 Movie Recommendation System</h1>

<p align="center">
  <img src="https://github.com/OmkarSolat-17/Movie-Recommendation-System/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Tests-Passing-2EA44F?style=flat-square&logo=pytest" alt="Tests">
  <img src="https://img.shields.io/badge/Models-7%20%281%20opt--in%29-blueviolet?style=flat-square" alt="Models (six defaults plus optional Explicit MF)">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=flat-square" alt="License">
  <img src="https://img.shields.io/badge/Metrics-RMSE%20%7C%20NDCG%40K%20%7C%20P%40K-orange?style=flat-square" alt="Metrics">
</p>

<p align="center">
  <b>Compare 6 default recommendation algorithms, with an optional Explicit MF model.</b><br>
  SVD · TF-IDF · Hybrid · Popularity · Item Mean · Global Mean · Explicit MF (opt-in)<br>
  <sub>Reproducible. CPU-only. No data download needed to try the demo.</sub>
</p>

<p align="center">
  <a href="#-quick-start"><img src="https://img.shields.io/badge/⚡_Quick_Start-0A66C2?style=for-the-badge" alt="Quick Start"></a>
  <a href="#-results"><img src="https://img.shields.io/badge/📊_See_Results-2EA44F?style=for-the-badge" alt="Results"></a>
  <a href="#-how-it-works"><img src="https://img.shields.io/badge/🔍_How_It_Works-FFA116?style=for-the-badge" alt="How It Works"></a>
</p>

---

## 📊 Results

> ⚠️ These are **synthetic smoke-test results** — not a real benchmark. This historical table covers the six default models only; the opt-in Explicit MF model is not included. Run with MovieLens 100K for meaningful numbers. The point is that the listed models are evaluated identically, on the same split, with no data leakage.

| Model | RMSE | MAE | Precision@3 | Recall@3 | NDCG@3 |
|:------|----:|----:|------------:|---------:|-------:|
| Global Mean | 1.463 | 1.262 | 0.333 | 0.750 | 0.545 |
| Item Mean | 2.101 | 1.896 | 0.000 | 0.000 | 0.000 |
| Popularity | — | — | 0.083 | 0.250 | 0.125 |
| SVD | 2.264 | 1.750 | 0.333 | 0.750 | 0.545 |
| Content | 2.025 | 1.719 | 0.417 | 1.000 | 0.815 |
| **Hybrid** | **1.771** | **1.352** | **0.417** | **1.000** | **0.815** |

<sub>Missing values (—) are not zero. Popularity counts have no rating error. Full report: [docs/demo-report.md](docs/demo-report.md)</sub>

---

## 🔍 How It Works

```
┌──────────────────────────────────────────────────────────────────┐
│                   Movie Recommendation Pipeline                   │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌───────────┐    ┌──────────────┐    ┌───────────────────┐     │
│  │ MovieLens │───▶│  data.py     │───▶│  Temporal Split   │     │
│  │   100K    │    │  Validation   │    │  Train / Test     │     │
│  └───────────┘    └──────────────┘    └────────┬──────────┘     │
│                                                │                 │
│               ┌────────────────────────────────┼───────┐        │
│               ▼                                ▼       ▼        │
│  ┌──────────────┐  ┌───────────┐  ┌──────┐  ┌────────┐         │
│  │  Global Mean │  │ Item Mean │  │ SVD  │  │Content │         │
│  └──────┬───────┘  └─────┬─────┘  └──┬───┘  └───┬────┘         │
│         │                │           │           │              │
│         └────────────────┴─────┬─────┴───────────┘              │
│                                ▼                                 │
│                     ┌───────────────────┐                       │
│                     │   Hybrid Model    │                       │
│                     │ α·SVD + (1-α)·CT │                       │
│                     └────────┬──────────┘                       │
│                              ▼                                   │
│                ┌───────────────────────────┐                    │
│                │     evaluation.py         │                    │
│                │  RMSE · MAE · P@K · NDCG  │                    │
│                └─────────────┬─────────────┘                    │
│                              ▼                                   │
│                ┌───────────────────────────┐                    │
│                │      reporting.py         │                    │
│                │    JSON + Markdown        │                    │
│                └───────────────────────────┘                    │
└──────────────────────────────────────────────────────────────────┘
```

**The Pipeline in 5 Steps:**

1. 📥 **Load & Validate** — Parse MovieLens `u.data` and `u.item`, reject malformed entries, validate genre flags
2. ✂️ **Split** — The default is a two-way temporal or seeded-random split. Opt-in selection uses chronological train/validation/test partitions.
3. 🧠 **Fit** — The default fits all six legacy models on train; `--include-explicit-mf` adds the fixed seventh model. Selection mode compares six or seven candidates on train/validation, freezes the winner, then refits only it on train + validation.
4. 📊 **Evaluate** — The default compares six or, with the opt-in, seven models on its holdout. Selection mode evaluates the chosen candidate set on validation and the frozen winner only on test.
5. 📝 **Report** — Export JSON (full precision) + Markdown; selection reports keep validation comparisons and the single final test result separate.

---

## 🚀 Quick Start

Python **3.11 or newer**. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.lock
python -m pip install --no-deps -e .
pytest -q                          # Run tests
```

### Run the Demo (No Data Download Needed)

```bash
python examples/make_demo.py --output data/demo
movie-recommender --data-dir data/demo --k 3 --user-id 101 \
  --markdown artifacts/demo.md
```

This generates a tiny, deterministic **synthetic smoke test**. The CLI prints JSON and writes `artifacts/results.json`. Repeating a run with the same environment, data, and arguments produces the same report.

### Run with MovieLens 100K

Download [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) and extract it. Point to the directory containing `u.data` and `u.item`:

```bash
movie-recommender --data-dir data/ml-100k --split temporal \
  --test-fraction 0.2 --seed 42 --factors 20 --alpha 0.7 \
  --k 10 --relevance-threshold 4 --user-id 2 \
  --output artifacts/movielens.json

# Legacy entry point:
python main.py --data-dir data/ml-100k
```

### Include Explicit MF (opt-in)

Existing runs continue to compare the same six default models. Add the frozen
Explicit MF recommender to a comparison with:

```bash
movie-recommender --data-dir data/ml-100k --include-explicit-mf \
  --output artifacts/seven-models.json --markdown artifacts/seven-models.md
```

The same flag includes Explicit MF in validation-based model selection when paired
with `--select-on-validation`. Its parameters stay frozen (10 factors, learning rate
0.002, bias regularization 0.01, factor regularization 0.1, seed 42, initialization
standard deviation 0.01, one epoch); the legacy `--factors` and `--alpha` flags do
not retune it. See [the model note](docs/explicit-mf.md) for the objective, score and
prediction behavior, cold starts, limitations, and controlled-run command.

### Opt in to validation-based model selection

The original two-way CLI remains the default. To compare the six existing default
configurations on validation and reserve test for the selected model, run:

```bash
movie-recommender --data-dir data/ml-100k --select-on-validation \
  --validation-fraction 0.15 --test-fraction 0.15 \
  --output artifacts/selection.json --markdown artifacts/selection.md
```

This mode fixes selection to raw NDCG@10 with relevance threshold 4. It uses the
existing defaults (`factors=20`, `seed=42`, `alpha=0.7`); model-configuration,
metric, threshold, and split-strategy overrides that would change the protocol are
rejected. The split fractions are per-user targets, so actual aggregate proportions
can differ; the JSON/Markdown report records the realized counts and proportions.

---

## 🧠 Models

The default two-way run evaluates the six legacy models on the same holdout;
`--include-explicit-mf` adds Explicit MF. Selection mode compares the six default
candidates or seven when that flag is set, then evaluates only the frozen winner on
test. Both workflows use the same full-catalog candidate policy:

| Model | Approach | Rating Error? |
|:------|:---------|:------------:|
| **Global Mean** | Training global rating mean | ✅ |
| **Item Mean** | Training mean per movie, global fallback | ✅ |
| **Popularity** | Training interaction count per movie | ❌ (counts ≠ ratings) |
| **SVD** | Truncated SVD of zero-filled training matrix, clipped to [1, 5] | ✅ |
| **Content** | Cosine similarity of rating-weighted user genre profile × movie TF-IDF | ✅ |
| **Hybrid** | `α × SVD + (1-α) × Content` (default α = 0.7) | ✅ |
| **Explicit MF (opt-in)** | Observed-only bias + latent-factor model; frozen one-epoch config | ✅ |

**Key design decisions:**
- IDs are dictionary-mapped independently for users and movies — never inferred with `id - 1`
- Non-contiguous IDs and shuffled catalog order are supported
- Legacy-model unknown users fall back to training item means and unknown items to the global mean; Explicit MF uses its learned bias-only cold-start fallback (see [the model note](docs/explicit-mf.md))
- Training-seen items are always excluded from recommendations
- Score ties use ascending movie ID

---

## 📐 Evaluation Protocol

### Splitting

The default CLI preserves the existing **two-way** behavior: per-user temporal
holdout, or seeded random holdout when requested. `--select-on-validation` opts into
the implemented `split_train_validation_test()` chronological split. Its default
validation and test targets are 0.15 each (70/15/15 targets overall); partitions
are rounded per user, and short-history rules can change the realized aggregate
shares. The report records actual interaction counts and proportions. This is a
per-user temporal split, **not** a global cutoff.

### Validation-based model selection (opt-in)

The selection workflow follows **Load → Split → Train → Validate → Select → Freeze →
Refit → Test → Report**:

1. Fit each of the six existing models on train only, using current defaults
   (`factors=20`, `seed=42`, `alpha=0.7`); no grid search or model changes.
2. Evaluate all six on validation with full-catalog candidates and fixed binary
   macro NDCG@10, where a held-out rating of at least 4 is relevant.
3. Select using the unrounded validation NDCG@10. Exact ties go to the
   lexicographically smallest model identifier. If validation has no user with a
   relevant item, fail clearly without selecting a fallback.
4. Freeze model identity, configuration, score, metric, threshold, tie-break rule,
   and candidate policy in the JSON report.
5. Refit only that frozen configuration on train + validation, then evaluate it
   once on untouched test. No competing test scores are used for comparisons.

`--k`, model parameters, threshold, and split strategy are fixed to the approved
protocol in selection mode. The `--validation-fraction` and `--test-fraction`
options control per-user split targets; changing them does not expose test scores to
selection.

### Fitting and candidate catalog

For validation comparisons, all rating-derived state is fit from train only. The
selected model's final fit uses train + validation. Test interactions are never
passed to fitting or selection. Genre TF-IDF uses the supplied catalog metadata;
that metadata is treated as **static and available at fit time**, including for
movies whose interactions occur later. This is a transductive/static-catalog
assumption, not a global as-of catalog simulation.

Recommendations rank the full supplied catalog minus items the user has seen in the
model's fitting partition. Thus validation candidates exclude train-seen items;
final test candidates exclude train+validation-seen items. There is no negative
sampling. The evaluator rejects overlap between the relevant fit history and the
partition being evaluated.

### Rating and ranking metrics

RMSE and MAE use only observed held-out pairs and the actual named model's
predictions. Popularity counts have no rating error. For ranking, held-out ratings
at or above the relevance threshold are relevant (default 4; fixed at 4 in
selection mode). Precision@K, Recall@K, and binary NDCG@K are macro-averaged over
users with at least one relevant held-out item.

- **Precision** divides by K even if fewer candidates exist
- **Recall** divides by the user's held-out relevant count
- **Ideal DCG** uses `min(K, relevant_count)`
- Users without relevant items are excluded from ranking averages and counted
  separately from the eligible `ranking_users` cohort

---

## ⚠️ Interpretation & Limitations

- Per-user temporal splitting is **not** a global time cutoff — another user's later training activity can precede a particular user's test event. Use a global cutoff for deployment-time studies.
- Zero-filled SVD treats missing ratings as zero — a transparent baseline, not observed-only matrix factorization.
- Content score scaling is heuristic, not calibrated.
- Dense user-item score matrices are used for MovieLens 100K-scale experiments — not intended for million-user production catalogs.
- Unobserved items are not known negatives. Offline ranking scores reflect exposure bias.
- The opt-in workflow selects among the six default model kinds; it does **not** tune factors, alpha, or thresholds. Defaults have not been optimized. Any future tuning must happen on validation, with the test partition kept untouched.
- **No quality improvement over baselines is asserted.**

---

## 📂 Repository Layout

```
src/movie_recommender/
  data.py          # MovieLens input validation and interaction splits
  models.py        # Explicit ID maps and six train-only scorers
  evaluation.py    # Partition-labeled errors and full-catalog ranking metrics
  selection.py     # Validation-only selection, freeze, and train+validation refit
  cli.py           # Legacy comparison and opt-in validation-selection workflows
  reporting.py     # Separate validation and selected-test Markdown summaries

examples/
  make_demo.py     # Generates synthetic smoke-test data

docs/
  walkthrough.md   # Step-by-step guided walkthrough
  demo-report.md   # Actual generated example report
  validation.md    # Locally executed checks and their scope

tests/
  conftest.py      # Shared fixtures
  test_pipeline.py # Split, model, evaluation, and legacy CLI tests
  test_selection.py # Selection, freeze/refit, ties, edge cases, and leakage guards
  test_cli_selection.py # Three-way CLI ordering and report separation
  test_genre_validation.py  # Genre flag validation tests
  test_reporting.py         # Markdown reporting tests

main.py            # Thin backwards-compatible CLI launcher
.github/workflows/ci.yml
pyproject.toml
requirements-dev.lock
```

---

## 🛠️ Development & Checks

```bash
ruff check .
ruff format --check .
pytest -q
movie-recommender --help
```

CI runs these commands on **Python 3.11 and 3.12** without downloading data. Tests cover:

- ✅ Split disjointness and determinism
- ✅ Held-out-rating invariance
- ✅ Non-contiguous IDs
- ✅ Catalog alignment
- ✅ Unseen-item ranking
- ✅ Cold starts and tiny matrices
- ✅ Malformed data rejection
- ✅ Hand-calculated metric verification
- ✅ Latin-1 loading
- ✅ Repeatable legacy two-way CLI output
- ✅ Validation-only selection, deterministic ties, and empty-cohort failure
- ✅ Test-rating invariance, train-only candidate fits, and train+validation refit
- ✅ Final test evaluation ordering and validation/test report separation

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidance and [docs/validation.md](docs/validation.md) for locally executed checks.

---

## 📚 Further Reading

- [📖 Guided Walkthrough](docs/walkthrough.md) — how to interpret and share results responsibly
- [📊 Demo Report](docs/demo-report.md) — actual generated example with reproducibility info
- [✅ Validation Notes](docs/validation.md) — what tests cover and their scope

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  <sub>Built with ❤️ by <a href="https://github.com/OmkarSolat-17">Omkar Solat</a> · B.Tech CSE (AI/ML)</sub>
</p>
