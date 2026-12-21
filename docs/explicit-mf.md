# Explicit-feedback matrix factorization

`explicit_mf` is a seventh, optional recommender kind. It is separate from the
existing zero-filled `svd` baseline: it fits only observed training ratings and
does not alter the SVD implementation.

## Model and objective

For an observed user/movie pair, the raw estimate is

\[
\hat r_{ui} = \mu + b_u + b_i + p_u^\top q_i,
\]

where \(\mu\) is the mean of the ratings supplied to `fit`, \(b_u,b_i\) are user
and item biases, and \(p_u,q_i\) are latent-factor vectors. The training objective
is

\[
L = \frac12 \sum_{(u,i)\in\Omega_{train}} (r_{ui}-\hat r_{ui})^2
  + \frac{\lambda_b}{2}\left(\sum_u b_u^2 + \sum_i b_i^2\right)
  + \frac{\lambda_f}{2}\left(\sum_u \|p_u\|^2 + \sum_i \|q_i\|^2\right).
\]

Only observed rows supplied to the fit are included in the data-loss sum; missing
user/movie pairs are not treated as zero ratings or explicit negatives. Biases start
at zero and factors are initialized from a seeded normal distribution. Each epoch
samples the same number of observed rows as the training-set size, uniformly with
replacement. The regularization term for an active user or item parameter is divided
by that parameter's training interaction count, making the expected stochastic
gradient match the stated objective divided by the number of observed rows.

## Scores, predictions, and cold starts

- `score(user_id, movie_id)` returns the **raw, unclipped** estimate used for ranking.
- `predict(user_id, movie_id)` clips the raw estimate to the MovieLens rating range
  `[1, 5]`.
- `recommend()` ranks the full supplied catalog, excludes items seen in the model's
  fit partition, sorts by raw score descending, and breaks exact score ties by
  ascending movie ID.
- Unknown users receive the global training mean plus a known item's learned bias.
  Unknown items receive the global mean plus a known user's learned bias. Unknown
  users and items do not get random or fabricated latent factors. If both are
  unknown, the fallback is the training mean.

The catalog is static metadata supplied to the recommender; this is not a
time-varying catalog reconstruction. Full-catalog recommendations are transductive
with respect to that supplied catalog.

## Frozen WP3 configuration

The public `explicit_mf` recommender uses the selected WP3 configuration without
further tuning:

| Setting | Value |
| --- | ---: |
| Factors | 10 |
| Learning rate | 0.002 |
| Bias regularization | 0.01 |
| Factor regularization | 0.1 |
| Seed | 42 |
| Initialization standard deviation | 0.01 |
| Epochs | 1 |

The epoch count is fixed at one for integration use, matching the median of the
three fold-best epochs recorded in WP3. The generic `--factors` and `--alpha` flags
continue to govern the legacy models; they do not change this frozen configuration.
When explicitly included in CLI reports, the complete Explicit MF configuration is
written to JSON and Markdown.

## Running

The existing six-model CLI behavior remains the default. Add the fixed Explicit MF
model to the comparison with `--include-explicit-mf`:

```bash
movie-recommender --data-dir data/ml-100k --include-explicit-mf \
  --output artifacts/explicit-mf-comparison.json \
  --markdown artifacts/explicit-mf-comparison.md
```

The opt-in can also add Explicit MF as a candidate to the existing validation-based
model-selection workflow:

```bash
movie-recommender --data-dir data/ml-100k --select-on-validation \
  --include-explicit-mf --output artifacts/explicit-mf-selection.json
```

The separate WP2/WP3 tuning runner is an optional, potentially long operation—not
a smoke test. If you intentionally run it with locally supplied MovieLens 100K data,
use fresh ignored output paths:

```bash
PYTHONPATH=src python scripts/run_wp2_wp3.py \
  --data-dir data/ml-100k \
  --json-out artifacts/experiments/wp2-wp3-rerun.json \
  --markdown-out artifacts/experiments/wp2-wp3-rerun.md
```

The one-time WP4/WP5 outer-validation comparison is a distinct, fixed comparison
with no refit or test evaluation. After the controlled run, its recorded outputs are
[`wp4-wp5-outer-validation.md`](experiments/wp4-wp5-outer-validation.md) and
[`wp4-wp5-outer-validation.json`](experiments/wp4-wp5-outer-validation.json). Its safe runner is:

```bash
PYTHONPATH=src python scripts/run_wp4_wp5_outer_validation.py \
  --data-dir data/ml-100k \
  --json-output artifacts/experiments/wp4-wp5-rerun.json \
  --markdown-output artifacts/experiments/wp4-wp5-rerun.md
```

Both experiment runners default to the Git-ignored `artifacts/experiments/` directory.
They refuse paths under the archived `docs/experiments/` directory and refuse to
replace existing outputs; choose fresh output names for each run. The checked-in
WP2/WP3 and WP4/WP5 reports remain preserved as historical records.

That runner fits every model on outer training and scores the same outer-validation
partition. It reconstructs split membership from ID/timestamp metadata, converts
ratings only for training and validation rows, and does not read test rating values
into a model, metric, fingerprint, or report.

## Interpretation and limitations

- The frozen one-epoch model is not a new tuning result; outer validation is not used
to alter its hyperparameters, epochs, or logic.
- This is an explicit-feedback rating model, while the legacy popularity model is a
  count scorer and has no meaningful RMSE/MAE.
- Unobserved items are not known negatives. Full-catalog ranking is subject to
  exposure bias and the static-catalog assumption above.
- The current per-user temporal split is not one global deployment-time cutoff.
- One epoch and one selected configuration do not establish a quality improvement or
  production readiness. Results are offline measurements on MovieLens 100K only.
- The existing SVD uses a different zero-filled matrix formulation; its numbers
  should not be interpreted as a like-for-like implementation comparison with
  observed-only Explicit MF.
