<h1 align="center">🎬 Movie Recommendation System</h1>

<p align="center">
  <b>An evaluation-first study of seven recommenders on MovieLens 100K.</b><br>
  Leakage-aware temporal splits · tuned matrix factorization · frozen, single-shot test scoring
</p>

<p align="center">
  <a href="https://github.com/OmkarSolat-17/Movie-Recommendation-System/actions/workflows/ci.yml"><img src="https://github.com/OmkarSolat-17/Movie-Recommendation-System/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11 and 3.12">
  <img src="https://img.shields.io/badge/Models-7%20(1%20opt--in)-blueviolet?style=flat-square" alt="Seven models, one opt-in">
  <img src="https://img.shields.io/badge/Dataset-MovieLens%20100K-orange?style=flat-square" alt="MovieLens 100K">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=flat-square" alt="MIT License">
</p>

<p align="center">
  <a href="#-key-finding"><img src="https://img.shields.io/badge/📊_Key_Finding-6366F1?style=for-the-badge" alt="Key finding"></a>
  <a href="#-architecture"><img src="https://img.shields.io/badge/🏗️_Architecture-0EA5E9?style=for-the-badge" alt="Architecture"></a>
  <a href="#-evaluation-protocol"><img src="https://img.shields.io/badge/🔬_Protocol-FFA116?style=for-the-badge" alt="Protocol"></a>
  <a href="#-quick-start"><img src="https://img.shields.io/badge/⚡_Quick_Start-2EA44F?style=for-the-badge" alt="Quick start"></a>
  <a href="#-limitations"><img src="https://img.shields.io/badge/⚠️_Limitations-D73A49?style=for-the-badge" alt="Limitations"></a>
</p>

---

## Contents

- [Key finding](#-key-finding)
- [Architecture](#-architecture)
- [Data model](#-data-model)
- [Pipeline](#-pipeline)
- [Evaluation protocol](#-evaluation-protocol)
- [Validation-based selection](#-validation-based-selection)
- [Models](#-models)
- [Experiments and tuning](#-experiments-and-tuning)
- [Quick start](#-quick-start)
- [Explore in the terminal](#-explore-in-the-terminal)
- [CLI reference](#-cli-reference)
- [Testing and quality](#-testing-and-quality)
- [Reproducibility](#-reproducibility)
- [Limitations](#-limitations)
- [Repository layout](#-repository-layout)
- [Documentation](#-documentation)
- [Contributing and license](#-contributing-and-license)

---

## 📊 Key Finding

On MovieLens 100K, **a popularity baseline beats every personalized model** I built under this protocol. Explicit matrix factorization comes closest; SVD and the Hybrid model perform poorly.

The evaluation is designed so that a result like this can't be inflated by leakage, test-set peeking, or selection after the fact.

**Validation (905 users, NDCG@10, relevance = rating ≥ 4)**

| Model | NDCG@10 | Precision@10 | Recall@10 | RMSE |
|:------|--------:|-------------:|----------:|-----:|
| **Popularity** | **0.0730** | **0.0536** | 0.0732 | n/a |
| Explicit MF (opt-in) | 0.0708 | 0.0523 | 0.0589 | 1.101 |
| Global Mean | 0.0285 | 0.0220 | 0.0259 | 1.160 |
| Content (TF-IDF) | 0.0203 | 0.0148 | 0.0182 | 1.477 |
| SVD | 0.0094 | 0.0048 | 0.0031 | 2.485 |
| Hybrid | 0.0061 | 0.0031 | 0.0023 | 2.077 |
| Item Mean | 0.0003 | 0.0002 | 0.0004 | 1.056 |

```mermaid
xychart-beta
    title "Validation NDCG@10 (905 users)"
    x-axis ["Popularity", "Explicit MF", "Global Mean", "Content", "SVD", "Hybrid", "Item Mean"]
    y-axis "NDCG@10" 0 --> 0.08
    bar [0.0730, 0.0708, 0.0285, 0.0203, 0.0094, 0.0061, 0.0003]
```

**Held-out test (single evaluation).** Popularity was selected on validation, refit on train + validation, and scored once on test (895 users):

- NDCG@10 **0.0836** · Precision@10 **0.0626** · Recall@10 **0.0784**

Explicit MF was not scored on test. Its validation result is the only number for it.

### What this means

- A recommender has to beat a popularity baseline to be worth shipping. None of the personalized models did here.
- The Explicit MF gap to popularity is small (0.0708 vs 0.0730 NDCG@10). A longer training schedule might close it; I haven't tested that.
- The Hybrid model's RMSE is worse than a global-mean predictor. Its rating predictions are unreliable on this data, even where its ranking is not useless.

<sub>Popularity has no rating-error metrics, so RMSE is unavailable rather than zero. Full records: [`wp4-wp5-outer-validation.md`](docs/experiments/wp4-wp5-outer-validation.md) and [`wp2-wp3-movielens100k.md`](docs/experiments/wp2-wp3-movielens100k.md).</sub>

---

## 🏗️ Architecture

The package is split into layers. Data and models are independent of evaluation, and reporting is the only layer that writes files.

```mermaid
flowchart TB
    subgraph Inputs
        A1[("u.data<br/>ratings")]
        A2[("u.item<br/>catalog + genres")]
        A3[("demo data<br/>examples/make_demo.py")]
    end

    subgraph Core["src/movie_recommender"]
        B1["data.py<br/>load + validate"]
        B2["models.py<br/>six default recommenders"]
        B3["explicit_mf.py<br/>opt-in matrix factorization"]
        B4["evaluation.py<br/>RMSE · MAE · P@K · R@K · NDCG@K"]
        B5["selection.py<br/>validation-based selection"]
        B6["tuning.py<br/>inner-fold grid search"]
        B7["experiment_outputs.py<br/>provenance + hashes"]
        B8["reporting.py<br/>JSON + Markdown"]
        B9["cli.py<br/>movie-recommender command"]
    end

    subgraph Outputs
        C1[("results.json")]
        C2[("report.md")]
        C3[("docs/experiments/*")]
    end

    A1 --> B1
    A2 --> B1
    A3 --> B1
    B1 --> B9
    B9 --> B2
    B9 --> B3
    B9 --> B5
    B5 --> B6
    B2 --> B4
    B3 --> B4
    B5 --> B4
    B4 --> B7
    B7 --> B8
    B8 --> C1
    B8 --> C2
    B6 --> C3
```

| Module | Responsibility |
|:-------|:---------------|
| `data.py` | Parses `u.data` and `u.item`, rejects malformed rows, validates genre flags |
| `models.py` | Global Mean, Item Mean, Popularity, SVD, Content, Hybrid |
| `explicit_mf.py` | Observed-only bias + latent-factor model trained by SGD |
| `evaluation.py` | Rating-error and ranking metrics with full-catalog candidates |
| `selection.py` | Validation comparison, frozen winner, refit on train + validation, one test score |
| `tuning.py` | Nested inner-fold grid search for Explicit MF |
| `experiment_outputs.py` | Input hashes, fingerprints, runtime versions |
| `reporting.py` | Writes JSON (full precision) and Markdown reports |
| `cli.py` | The `movie-recommender` entry point |
| `explore_cli.py` | Read-only `movie-explore` terminal browser |

---

## 🗂️ Data model

MovieLens 100K ships as two tab-separated files. The project treats the catalog as static metadata and the ratings as the only source of user-item interactions.

```mermaid
erDiagram
    USER ||--o{ RATING : "gives"
    MOVIE ||--o{ RATING : "receives"
    MOVIE ||--|{ MOVIE_GENRE : "has"
    GENRE ||--o{ MOVIE_GENRE : "tags"

    USER {
        int user_id PK "dictionary-mapped, never id - 1"
    }
    MOVIE {
        int movie_id PK
        string title
        date release_date
    }
    RATING {
        int user_id FK
        int movie_id FK
        int rating "1 to 5"
        int timestamp "unix seconds"
    }
    GENRE {
        string name PK "19 flags in u.item"
    }
    MOVIE_GENRE {
        int movie_id FK
        string genre FK
    }
```

Notes on the model:

- `RATING` is the only table used for fitting and splitting. Its `timestamp` drives the temporal split.
- `MOVIE` and `MOVIE_GENRE` come from `u.item` and are treated as static catalog metadata (see [Limitations](#-limitations)).
- IDs are mapped through dictionaries for users and movies independently. Non-contiguous and shuffled IDs are supported.

---

## ⚙️ Pipeline

```mermaid
flowchart LR
    L["1 · Load & validate"] --> S["2 · Split<br/>per-user temporal"]
    S --> F["3 · Fit<br/>on train"]
    F --> E["4 · Evaluate<br/>on holdout"]
    E --> R["5 · Report<br/>JSON + Markdown"]

    style L fill:#6366F1,color:#fff
    style S fill:#8B5CF6,color:#fff
    style F fill:#A371F7,color:#fff
    style E fill:#F59E0B,color:#fff
    style R fill:#22C55E,color:#fff
```

1. **Load and validate.** Parse `u.data` and `u.item`, reject malformed entries, check genre flags.
2. **Split.** The default is a two-way per-user temporal or seeded-random holdout. Selection mode uses chronological train / validation / test partitions.
3. **Fit.** The default fits the six legacy models on train. `--include-explicit-mf` adds the seventh model. Selection mode fits all candidates on train, then refits only the winner on train + validation.
4. **Evaluate.** Metrics are computed with full-catalog candidates, excluding items seen in the fitting partition.
5. **Report.** Results are written as JSON (full precision) and Markdown. Selection reports keep validation comparisons separate from the single final test result.

---

## 🔬 Evaluation protocol

The evaluation is the core of this project. Each step prevents a specific kind of overstatement.

| Principle | What it prevents | How it is enforced |
|:----------|:-----------------|:-------------------|
| Per-user temporal split | Training on the future | Each user's history is sorted by timestamp, then movie ID |
| Full-catalog candidates | Inflated ranking metrics from sampled negatives | Every catalog item not seen in training is a candidate |
| Tuning on validation only | Tuning on the test set | Grid search uses nested inner folds of the outer training data |
| Frozen selection | Choosing a winner after seeing test | Winner is chosen on validation, configuration recorded in the report |
| Single test evaluation | Shopping across candidates on test | Only the frozen winner is scored on test |
| Provenance | Irreproducible numbers | Input hashes, fingerprints, and versions written to JSON |

### Split geometry

Each user's ratings are sorted by timestamp, then movie ID. The 70 / 15 / 15 targets are applied per user, so every user has some training history and some held-out future interactions.

```mermaid
flowchart LR
    subgraph U["One user's history, oldest → newest"]
        direction LR
        T["Train<br/>~70%"] --> V["Validation<br/>~15%"] --> X["Test<br/>~15%"]
    end
    T -.fit.-> M1["Models fit here"]
    V -.select.-> M2["Winner chosen here"]
    X -.score once.-> M3["Frozen winner only"]
```

Short histories are rounded per user. The realized aggregate shares are recorded in the report.

---

## 🧭 Validation-based selection

Selection is opt-in with `--select-on-validation`. It follows a strict order, so test data never influences a choice.

```mermaid
flowchart TD
    A([Load + split]) --> B["Fit six default candidates on train<br/>(+ Explicit MF with --include-explicit-mf)"]
    B --> C["Evaluate every candidate on validation<br/>binary macro NDCG@10, threshold 4"]
    C --> D{"Any validation user<br/>with a relevant item?"}
    D -- no --> X1([Fail clearly. No fallback.])
    D -- yes --> E["Select highest unrounded NDCG@10<br/>ties → smallest model id"]
    E --> F["Freeze model, config, metric,<br/>threshold, tie rule, candidate policy"]
    F --> G["Refit frozen config on train + validation"]
    G --> H["Score once on test"]
    H --> I([Write JSON + Markdown report])

    style H fill:#D73A49,color:#fff
    style X1 fill:#6e7781,color:#fff
```

Two rules make this safe:

- No competing candidate is ever evaluated on test. The test number belongs to one model only.
- `--k`, model parameters, threshold, and split strategy are fixed in this mode. Overrides that would change the protocol are rejected.

---

## 🧠 Models

| Kind | Model | Default CLI | Approach |
|:-----|:------|:-----------:|:---------|
| `global_mean` | Global Mean | ✅ | Mean training rating for every prediction |
| `item_mean` | Item Mean | ✅ | Mean rating per movie, global fallback |
| `popularity` | Popularity | ✅ | Training interaction count per movie (counts, not ratings) |
| `svd` | SVD | ✅ | Truncated SVD of the zero-filled training matrix, clipped to [1, 5] |
| `content` | Content | ✅ | Rating-weighted user genre profile × movie TF-IDF genre vector |
| `hybrid` | Hybrid | ✅ | `α · SVD + (1 − α) · Content` (default α = 0.7) |
| `explicit_mf` | Explicit MF | opt-in | Observed-only bias + latent-factor model, SGD, frozen one-epoch config |

### How the Hybrid model combines scores

```mermaid
flowchart LR
    U["user_id, movie_id"] --> S["SVD score"]
    U --> C["Content score<br/>genre profile · TF-IDF"]
    S --> W["α · SVD"]
    C --> V["(1 − α) · Content<br/>α = 0.7"]
    W --> SUM(("+"))
    V --> SUM
    SUM --> O["Hybrid score<br/>ranked, seen items removed"]
```

### Explicit MF training loop

```mermaid
flowchart TD
    I["Initialize biases = 0<br/>factors ~ N(0, 0.01)"] --> P["For each observed rating<br/>in shuffled order (seed 42)"]
    P --> Q["Predict: μ + b_u + b_i + p_u · q_i"]
    Q --> R["Error = rating − prediction"]
    R --> U2["SGD update with L2 penalties<br/>λ_bias = 0.01 · λ_factor = 0.1"]
    U2 --> M{"Epochs done?<br/>(frozen: 1)"}
    M -- no --> P
    M -- yes --> O2([Frozen model])
```

Explicit MF only ever sees observed ratings. Its cold-start behavior (unknown users and movies) uses the learned biases, documented in [`docs/explicit-mf.md`](docs/explicit-mf.md).

Design details shared by all models:

- Movies seen in training are always excluded from recommendations.
- Score ties break by ascending movie ID.
- Legacy models fall back to item means (unknown user) and the global mean (unknown item).

---

## 🧪 Experiments and tuning

Two documented experiments sit under [`docs/experiments/`]. They use different protocols and should not be compared directly.

```mermaid
flowchart LR
    subgraph WP23["WP2 / WP3 · Tuning"]
        T1["Inner folds at 60%, 70%, 80%<br/>of outer training"] --> T2["24 configs × 3 folds<br/>= 72 fits"]
        T2 --> T3["Select by mean NDCG@10,<br/>then SD, RMSE, fewer factors"]
        T3 --> T4["Refit on full outer training<br/>(1 epoch)"]
    end

    subgraph WP45["WP4 / WP5 · Outer validation"]
        V1["Frozen Explicit MF config"] --> V2["Train on outer training"]
        V2 --> V3["Compare all seven models<br/>on outer validation"]
        V3 --> V4["No test scoring, no re-tuning"]
    end

    T4 --> V1
```

The grid for WP3 covered factors ∈ {10, 20, 40}, learning rate ∈ {0.002, 0.005}, bias regularization ∈ {0.01, 0.05}, and factor regularization ∈ {0.02, 0.1}. The selected configuration was 10 factors, learning rate 0.002, bias regularization 0.01, factor regularization 0.1, with a best epoch of 1 in most folds.

---

## ⚡ Quick start

Requires Python 3.11 or newer. CI tests 3.11 and 3.12.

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

### Smoke test (no download)

A tiny deterministic synthetic dataset checks that the pipeline runs end to end. It is **not** evidence of recommendation quality.

```bash
python examples/make_demo.py --output data/demo
movie-recommender --data-dir data/demo --k 3 --user-id 101 \
  --markdown artifacts/demo.md
```

### Reproduce on MovieLens 100K

Download [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) and extract it so that `u.data` and `u.item` sit in `data/ml-100k/`.

```bash
# Two-way comparison of the six default models
movie-recommender --data-dir data/ml-100k --split temporal \
  --test-fraction 0.2 --seed 42 --factors 20 --alpha 0.7 \
  --k 10 --relevance-threshold 4 --output artifacts/movielens.json

# Validation-based selection, one final test evaluation
movie-recommender --data-dir data/ml-100k --select-on-validation \
  --validation-fraction 0.15 --test-fraction 0.15 \
  --output artifacts/selection.json --markdown artifacts/selection.md

# Add the opt-in Explicit MF model
movie-recommender --data-dir data/ml-100k --include-explicit-mf \
  --output artifacts/seven-models.json --markdown artifacts/seven-models.md
```

---

## 🧭 Explore in the terminal

`movie-explore` is a read-only companion to `movie-recommender`; it does not change the
existing comparison command. `models`, `method`, and `lab` need no dataset. Catalog
commands require the directory containing MovieLens `u.item`; `recommend` also requires
`u.data`, verifies the outer-training SHA-256 against the archived report, and fits only
on the matching outer-training partition. Recommendations default to Popularity; `--model`
can select any of the seven kinds. The Lab reads the archived outer-validation JSON; it does
not fit models or recompute the table. Bootstrap results use 95% percentile intervals
from 10,000 resamples of the 905 ranking users (seed 42). For NDCG@10, the Explicit MF
minus Popularity difference is −0.0021 (interval [−0.0092, +0.0047]), which includes zero;
they are statistically indistinguishable on this metric. The Precision@10 comparison
between them also shows no clear difference; its interval includes zero. For Recall@10,
Explicit MF minus Popularity is −0.0143 (interval [−0.0242, −0.0049]), indicating higher
recall for Popularity. Against models other than Explicit MF, Popularity is higher on all
three metrics, with intervals excluding zero. These intervals reflect sampling variation
of this one validation cohort only; they do not cover other splits, seeds, or new users.

```bash
movie-explore models
movie-explore method
movie-explore lab

# After downloading MovieLens 100K and extracting it to data/ml-100k:
movie-explore search "toy story" --data-dir data/ml-100k
movie-explore genre "Action" --data-dir data/ml-100k
movie-explore movie 1 --data-dir data/ml-100k
# Use a user ID present in the outer-training partition; default model: popularity.
movie-explore recommend --user 101 --k 10 --data-dir data/ml-100k
```

Add `--json` to any command for machine-readable output. Search and genre results default
to 10 movies and use `--limit` (1–50); recommendations default to 10 and use `--k` (1–50).
The `models` command documents cold-user and cold-item fallbacks and marks Popularity as
the default for `recommend`. The recommendation command rejects users absent from outer
training, so cold-user fallbacks are not used there. Its candidates exclude only movies
seen in outer training; they can include movies the user rated in the held-out period.
Held-out data is not used to filter recommendations. Movie rows show only catalog fields
already available to the project: movie ID, title, and genres.

To try the catalog and recommendation commands without downloading MovieLens, generate
the tiny synthetic smoke-test fixture:

```bash
python examples/make_demo.py --output data/demo
movie-explore search "synthetic" --data-dir data/demo
movie-explore genre "Action" --data-dir data/demo
movie-explore movie 10 --data-dir data/demo
```

The synthetic titles are test fixtures, not real movies or recommendation-quality
results. Synthetic catalog commands work as shown, but recommendation deliberately rejects
a synthetic ratings file when its outer-training SHA-256 differs from the archived report.
Example output from the synthetic search command:

```console
$ movie-explore search synthetic --data-dir data/demo --limit 3
Title search: 'synthetic' (12 matches; showing 3; limit 3)
ID	Title	Genres
10	Synthetic movie 0	Action
17	Synthetic movie 1	Adventure
24	Synthetic movie 2	Animation
```

Read [the terminal explorer note](docs/terminal-explorer.md) for command semantics and
limitations.

---

## 🖥️ CLI reference

| Flag | Default | Purpose |
|:-----|:-------:|:--------|
| `--data-dir` | required | Folder containing `u.data` and `u.item` |
| `--split` | `temporal` | `temporal` or `random` for the two-way holdout |
| `--test-fraction` | `0.2` | Two-way holdout share (per user) |
| `--validation-fraction` | `0.15` | Selection mode only |
| `--select-on-validation` | off | Enables validation-based selection |
| `--include-explicit-mf` | off | Adds the seventh model |
| `--factors` | `20` | Legacy SVD factors (does not retune Explicit MF) |
| `--alpha` | `0.7` | Hybrid weight (does not retune Explicit MF) |
| `--k` | `10` | Cutoff for ranking metrics |
| `--relevance-threshold` | `4` | Ratings at or above this count as relevant |
| `--user-id` | none | Print recommendations for one user |
| `--seed` | `42` | Reproducibility seed |
| `--output` | none | JSON output path (full precision) |
| `--markdown` | none | Markdown report path |

Selection mode fixes `--k`, the threshold, and the model parameters to the approved protocol. Run `movie-recommender --help` for the authoritative list.

---

## 🧪 Testing and quality

- `pytest -q`: unit and integration tests for the loader, splits, selection, Explicit MF, reporting, and CLI provenance.
- `ruff check .` and `ruff format --check .`: lint and formatting.
- CI runs the same checks on Python 3.11 and 3.12 for every push and pull request.

```mermaid
flowchart LR
    P["push / PR"] --> M{{"Matrix"}}
    M --> A["Python 3.11"]
    M --> B["Python 3.12"]
    A --> K["pip install lock file"] --> Q["ruff check + format"] --> T["pytest -q"] --> H["movie-recommender --help"]
    B --> K2["pip install lock file"] --> Q2["ruff check + format"] --> T2["pytest -q"] --> H2["movie-recommender --help"]
```

---

## 🔁 Reproducibility

- Every JSON output records input file hashes (`u.data`, `u.item`), data fingerprints for the outer-training and validation partitions, and runtime versions.
- Re-running with the same code revision, data, and arguments produces the same report when Git metadata is available.
- The WP2/WP3 and WP4/WP5 scripts live in [`scripts/`](scripts/). Their exact commands, source hashes, and environment versions are in the sibling JSON records under [`docs/experiments/`](docs/experiments/).
- [`docs/validation.md`](docs/validation.md) is a dated ledger of what was run, when, and in which environment. Entries are cumulative, and later entries do not imply earlier ones were rerun.

---

## ⚠️ Limitations

- **Explicit MF trains for one epoch.** The tuning search picked a configuration whose best validation epoch was 1 in most folds, so the final model is effectively a single SGD pass. A longer or better-regularized schedule might close the gap to popularity. Not tested yet.
- **Explicit MF has no test score.** Only the selected validation winner is scored on test. A test number for Explicit MF needs a new, pre-registered run.
- **SVD and Hybrid are weak here.** SVD runs on a zero-filled matrix, which treats missing ratings as zero rather than unknown. That hurts both ranking and RMSE.
- **Static catalog assumption.** Genre TF-IDF uses the full catalog metadata at fit time, including movies that first appear in the test period. This is a known transductive shortcut and is documented in the protocol.
- **One dataset.** MovieLens 100K is small and old. Results may not transfer to larger, newer, or implicit-feedback data.
- **Offline metrics only.** Nothing here measures user satisfaction, diversity, novelty, or fairness.

---

## 📁 Repository layout

```
Movie-Recommendation-System/
├── src/movie_recommender/     models, data, splits, evaluation, selection, tuning, reporting, CLI
├── tests/                     pytest suite
├── scripts/                   WP2/WP3 tuning and WP4/WP5 outer-validation runners
├── docs/
│   ├── walkthrough.md         step-by-step guide
│   ├── validation.md          dated validation ledger
│   ├── explicit-mf.md         Explicit MF mofault | Truncated SVD of zero-filled training matrix, clipped to [1, 5] | ✅ |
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
