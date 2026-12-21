# From a clean checkout to an inspectable recommendation experiment

> **WP4/WP5 update:** six existing models remain the CLI default. A frozen
> Explicit MF recommender is available as an opt-in with `--include-explicit-mf`;
> the model, one-epoch configuration, cold starts, and limitations are described in
> [explicit-mf.md](explicit-mf.md). The separate controlled outer-validation runner
> and provenance rules are documented there and in its generated report.

This walkthrough is designed for classmates and developers who want to inspect
an offline recommender, not just see a claimed accuracy number.

## 1. Install in an isolated environment

```bash
git clone https://github.com/OmkarSolat-17/Movie-Recommendation-System.git
cd Movie-Recommendation-System
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.lock
python -m pip install --no-deps -e .
```

Package metadata requires Python 3.11 or newer; the CI matrix currently tests 3.11
and 3.12, not every newer release. Installation downloads dependencies; the synthetic
experiment itself needs no internet access, API key, GPU or dataset download.

## 2. Run the synthetic example

```bash
python examples/make_demo.py --output data/demo
movie-recommender --data-dir data/demo --k 3 --user-id 101 \
  --output artifacts/demo.json --markdown artifacts/demo.md
```

Open `artifacts/demo.md` in a Markdown viewer. The full machine-readable report
remains in `artifacts/demo.json`. Both are generated from the same evaluation;
Markdown rounds metrics to six decimal places. See the checked-in
[example report](demo-report.md), produced by an actual local run.

The generator produces 8 users, 12 movies and 48 ratings with deliberately
non-contiguous IDs. The default split leaves 32 training and 16 test interactions.
Recommendations use original movie IDs and synthetic titles. Only four test users
have relevant held-out items, so ranking metrics average over four users, not eight.

## 3. Read the result critically

- Compare global mean and item mean before interpreting more complex models.
- In this toy run global mean has RMSE 1.463421, while hybrid has 1.771445:
  complexity does not automatically improve rating prediction.
- Hybrid's NDCG@3 of 0.815465 is **not a MovieLens benchmark**. It is a smoke-test
  measurement on a tiny artificial dataset and says nothing about real users.
- Popularity has no RMSE because its scores are counts rather than rating predictions.
  A dash is an unavailable metric, not a zero error.
- Inspect recommendation IDs against training-seen IDs. The tests verify their
  exclusion and that changing held-out ratings cannot change fitted predictions.

## 4. Evaluate real data separately

Follow the README's MovieLens 100K download instructions and dataset terms, then run:

```bash
movie-recommender --data-dir data/ml-100k --k 10 --user-id 2 \
  --output artifacts/movielens.json --markdown artifacts/movielens.md
```

Keep the JSON alongside the Markdown: it records package versions, input hashes,
configuration and unrounded measurements. Do not replace the synthetic example's
label with “MovieLens” unless those results actually came from MovieLens inputs.
No real-data experiment was executed for this walkthrough.

### Use the opt-in validation-selection workflow

To select one of the six existing default models without comparing candidates on
test, run:

```bash
movie-recommender --data-dir data/ml-100k --select-on-validation \
  --validation-fraction 0.15 --test-fraction 0.15 \
  --output artifacts/selection.json --markdown artifacts/selection.md
```

Add `--include-explicit-mf` to include the frozen seventh candidate; the six legacy
models remain the default candidate set.

The run fits all candidates on train, selects by unrounded validation NDCG@10 at
relevance threshold 4, freezes the winner/configuration and refits that winner on
train + validation before one final test evaluation. The report has separate
validation-comparison and selected-model test sections. It also records realized
partition counts and proportions: per-user rounding and short histories mean these
may differ from the target fractions. A validation set with no relevant user fails
rather than choosing a fallback. Do not alter selection choices after inspecting
test metrics.

Per-user temporal splitting is not a global deployment-time cutoff. Candidate
ranking uses the full supplied catalog minus items seen during fitting, and assumes
catalog metadata is static and available at fit time. Dense matrices are intended
for small experiments; the README explains metric denominators and further
limitations.

## 5. Reproduce the checks and offer useful feedback

```bash
pytest -q
ruff check .
ruff format --check .
```

Useful feedback includes an installation failure with Python/OS versions, an ID
alignment counterexample, a metric calculation discrepancy, or a concrete protocol
improvement. Share a minimal synthetic example rather than redistributing data.

## Optional community post draft

Adapt this only after running the commands yourself. Follow the community's
self-promotion rules and do not repeatedly post or ask for reciprocal stars.

> I built a small, CPU-only movie-recommendation experiment suite to learn how to
> evaluate recommendations without feeding held-out ratings into the model.
> It compares six default models and offers a frozen Explicit MF model as an opt-in;
> reports include rating error and full-catalog ranking metrics where applicable.
> There's an offline synthetic demo, a readable example report, and regression tests
> for non-contiguous IDs and train/test separation. The toy results are not a claim
> of real-world accuracy; I would especially welcome feedback on the evaluation
> protocol and first-time installation experience.
>
> Repository: https://github.com/OmkarSolat-17/Movie-Recommendation-System

Publishing this draft is up to you; no community post has been sent automatically.
Stars should be an independent reader decision, not a purchase, exchange or a test requirement.
