<h1 align="center">🎬 Movie Recommendation System</h1>

<p align="center">
  <img src="https://github.com/OmkarSolat-17/Movie-Recommendation-System/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Models-7%20%281%20opt--in%29-blueviolet?style=flat-square" alt="Models (six defaults plus optional Explicit MF)">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=flat-square" alt="License">
  <img src="https://img.shields.io/badge/Metrics-RMSE%20%7C%20NDCG%40K%20%7C%20P%40K-orange?style=flat-square" alt="Metrics">
</p>

<p align="center">
  <b>Seven model types: six default recommenders plus optional Explicit MF.</b><br>
  SVD · Content (TF-IDF) · Hybrid · Popularity · Item Mean · Global Mean · Explicit MF (opt-in)<br>
  <sub>Seeded, CPU-only workflows. No dataset download needed for the synthetic demo.</sub>
</p>

<p align="center">
  <a href="#-quick-start"><img src="https://img.shields.io/badge/⚡_Quick_Start-0A66C2?style=for-the-badge" alt="Quick Start"></a>
  <a href="#-results"><img src="https://img.shields.io/badge/📊_See_Results-2EA44F?style=for-the-badge" alt="Results"></a>
  <a href="#-how-it-works"><img src="https://img.shields.io/badge/🔍_How_It_Works-FFA116?style=for-the-badge" alt="How It Works"></a>
</p>

---

## 📊 Results

> ⚠️ These are **synthetic smoke-test results**, not a real benchmark or evidence of recommendation quality. The table covers the six default CLI models; the opt-in Explicit MF model is not included. Use MovieLens 100K only for a larger offline evaluation, and interpret its results within the recorded split and candidate protocol—not as production evidence. Separate historical MovieLens reports under [`docs/experiments/`](docs/experiments/) have their own provenance and protocols; they are not comparable to this toy table by default.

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

`pyproject.toml` declares Python **3.11 or newer**; the CI matrix currently tests 3.11 and 3.12, not every newer release. Runtime dependency ranges live in `pyproject.toml`; `requirements-dev.lock` pins the test/lint environment used by CI. The PEP 517 build backend is pinned separately to `setuptools==84.2.1` in `pyproject.toml` and repeated in the lock file. No separate `requirements.txt` is maintained. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.lock
python -m pip install --no-deps -e .
python -m pip check
ruff check .
ruff format --check .
pytest -q
movie-recommender --help
```

### Run the Demo (No Data Download Needed)

```bash
python examples/make_demo.py --output data/demo
movie-recommender --data-dir data/demo --k 3 --user-id 101 \
  --markdown artifacts/demo.md
```

This generates a tiny, deterministic **synthetic smoke test**. The CLI prints JSON
and writes `artifacts/results.json`. Repeating a run with the same environment, code
revision and working-tree state, data, and arguments produces the same report when
Git metadata is available.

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

The original two-way CLI remains the default. To compare the six default model
kinds on validation and reserve test for the selected model, run:

```bash
movie-recommender --data-dir data/ml-100k --select-on-validation \
  --validation-fraction 0.15 --test-fraction 0.15 \
  --output artifacts/selection.json --markdown artifacts/selection.md
```

Add `--include-explicit-mf` to compare all seven kinds; Explicit MF stays on its
frozen configuration and is not retuned by the legacy `--factors` or `--alpha` flags.

This mode fixes selection to raw NDCG@10 with relevance threshold 4. It uses the
existing defaults (`factors=20`, `seed=42`, `alpha=0.7`); model-configuration,
metric, threshold, and split-strategy overrides that would change the protocol are
rejected. The split fractions are per-user targets, so actual aggregate proportions
can differ; the JSON/Markdown report records the realized counts and proportions.

---

## 🧠 Models

Seven model kinds are implemented. The CLI's default two-way run evaluates the six
legacy kinds; `--include-explicit-mf` opts into the seventh. Validation selection uses
the same six-or-seven candidate set, then evaluates only the frozen winner on test.
The Python API constructor `Recommender()` defaults to `hybrid`; this is distinct
from the CLI's six-model default. All comparison workflows use the same full-catalog
candidate policy:

| Kind | Model | CLI availability | Approach | Rating Error? |
|:-----|:------|:-----------------|:---------|:------------:|
| `global_mean` | **Global Mean** | Default | Training global rating mean | ✅ |
| `item_mean` | **Item Mean** | Default | Training mean per movie, global fallback | ✅ |
| `popularity` | **Popularity** | Default | Training interaction count per movie | ❌ (counts ≠ ratings) |
| `svd` | **SVD** | Default | Truncated SVD of zero-filled training matrix, clipped to [1, 5] | ✅ |
| `content` | **Content** | Default | Rating-weighted user genre profile × movie TF-IDF | ✅ |
| `hybrid` | **Hybrid** | Default | `α × SVD + (1-α) × Content` (default α = 0.7) | ✅ |
| `explicit_mf` | **Explicit MF** | Opt-in | Observed-only bias + latent-factor model; frozen one-epoch config | ✅ |

**Key design decisions:**
- `Recommender.fit` accepts nonempty DataFrames. Ratings need `user_id`, `movie_id`, and
  `rating`; the catalog needs `movie_id`, plus nonmissing string `genres` for
  content/hybrid. IDs must be finite integers (including zero and negatives), and
  ratings finite values in `[1, 5]`; timestamps and titles are not consumed by the
  model API.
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

1. Fit the six legacy kinds on train only, using current defaults (`factors=20`,
   `seed=42`, `alpha=0.7`). `--include-explicit-mf` adds the frozen seventh candidate;
   no grid search or model changes occur.
2. Evaluate every enabled candidate on validation with full-catalog candidates and
   fixed binary macro NDCG@10, where a held-out rating of at least 4 is relevant.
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
- The legacy SVD, Content, and Hybrid fits build dense user×movie matrices; SVD retains a reconstruction and Content retains full user×movie content scores (Hybrid retains both). Recommendation still scores the full catalog and fully sorts unseen candidates on each nonempty request. Buffer reuse reduces some temporaries but not these asymptotic costs; this is not a million-user production system. Explicit MF avoids the dense zero-filled user×movie fit matrix but still scores and sorts the full catalog whenever unseen candidates remain.
- Unobserved items are not known negatives. Offline ranking scores reflect exposure bias.
- Validation selection compares the six default model kinds, or seven with `--include-explicit-mf`; it does **not** tune factors, alpha, or thresholds. Defaults have not been optimized. Any future tuning must happen on validation, with the test partition kept untouched.
- **No quality improvement over baselines is asserted.**

### Archived experiments and safe reruns

The committed reports in [`docs/experiments/`](docs/experiments/) are preserved
historical records. Both experiment runners now default to the Git-ignored
`artifacts/experiments/` directory and refuse to write under `docs/experiments/` or
overwrite an existing output; choose fresh output names for each run. The WP2/WP3
record discloses that its execution tree was dirty and that the exact runner snapshot
cannot be recovered. Archived timestamps are retained as recorded; verify their
chronology before citing those results. These records should not be treated as
fully reproducible benchmarks without resolving their stated provenance limitations.

---

## 📂 Repository Layout

```
src/movie_recommender/
  cli.py             # Two-way comparison and opt-in validation-selection workflows
  data.py            # Input validation and two-/three-way interaction splits
  evaluation.py      # Partition-labeled errors and full-catalog ranking metrics
  explicit_mf.py     # Observed-only explicit-feedback matrix factorization
  models.py          # Six legacy kinds, ID maps, and shared recommender API
  reporting.py       # JSON/Markdown reports with partition separation
  selection.py       # Validation-only selection, freeze, and refit
  tuning.py          # Inner-fold Explicit MF tuning and checkpoint selection

examples/
  make_demo.py       # Generates synthetic smoke-test data

scripts/
  run_wp2_wp3.py                    # WP2/WP3 tuning; ignored outputs, no replacement
  run_wp4_wp5_outer_validation.py   # Controlled outer validation; safe output paths

docs/
  demo-report.md     # Synthetic generated example report
  explicit-mf.md     # Opt-in model configuration and limitations
  experiments/       # Archived WP2/WP3 and WP4/WP5 reports with provenance
  validation.md      # Chronological local-check and experiment record
  walkthrough.md     # Installation, demo, and interpretation guide

tests/
  conftest.py        # Shared synthetic fixtures
  test_*.py          # Synthetic regression and leakage-protection suite

main.py              # Backwards-compatible CLI launcher
.github/workflows/ci.yml
pyproject.toml        # Runtime dependency ranges and package metadata
requirements-dev.lock # Pinned test/lint environment used by CI
CONTRIBUTING.md
LICENSE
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
- [✅ Validation Notes](docs/validation.md) — chronological local checks and their scope
- [📚 Historical Experiment Records](docs/experiments/) — archived WP2/WP3 and WP4/WP5 reports; read each report's provenance and protocol before comparing results

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  <sub>Built with ❤️ by <a href="https://github.com/OmkarSolat-17">Omkar Solat</a> · B.Tech CSE (AI/ML)</sub>
</p>
