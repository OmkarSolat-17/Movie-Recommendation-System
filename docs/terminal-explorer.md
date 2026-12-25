# Terminal explorer

`movie-explore` is a read-only companion to `movie-recommender`. It uses Python's
standard `argparse` interface and emits human-readable text or JSON via `--json`.
The existing `movie-recommender` command and its evaluation behavior are unchanged.

## Commands

- `models` describes the seven supported model kinds. Popularity is the default for
  `recommend` and is a training interaction count, not a predicted rating; its RMSE does
  not apply. Explicit MF is marked as opt-in.
- `method` summarizes the existing split and evaluation protocol. It does not run an
  experiment or alter archived results.
- `lab` reads only
  `docs/experiments/wp4-wp5-outer-validation.json`, labels it as outer validation, and
  reports no test results. This is a fixed comparison, not model selection. It displays
  archived RMSE and MAE (both `n/a` for Popularity), plus per-model validation-user and
  validation-interaction counts. The two largest archived NDCG@10 point estimates are
  Popularity (0.07298) and Explicit MF (0.07085), a difference of about 0.0021. This is a
  descriptive difference only; the explorer makes no significance claim until bootstrap
  output is reviewed.
- `search TEXT --data-dir DIR` performs case-insensitive substring matching on movie
  titles.
- `genre NAME --data-dir DIR` accepts one of the canonical genres, case-insensitively.
- `movie ID --data-dir DIR` shows the requested movie's ID, title, and genre names.
- `recommend --user USER_ID --k K --data-dir DIR` fits the selected model (default:
  `popularity`) on the existing chronological outer-training partition only. The shared
  data loader rebuilds that split from user, movie, and timestamp metadata, then parses
  rating values only for rows assigned to outer training. Its outer-training SHA-256 must
  match the archived report before recommendations are produced. The command requires a
  user with outer-training interactions. Candidates exclude only items seen in outer
  training, so results can include movies the user rated in the held-out period; held-out
  data is not used to filter recommendations. `--k` defaults to 10 and accepts values from
  1 through 50; use `--model` to choose any of the seven model kinds.

The catalog commands require MovieLens `u.item`; recommendations require `u.data` as
well. Search and genre use `--limit` and recommendation uses `--k`; each is bounded from
1 through 50. The `models` output documents the Recommender's cold-user and cold-item
fallbacks. `movie-explore recommend` rejects users absent from outer training, so the
cold-user fallback is not reachable through that CLI. Movie and recommendation result
rows include only catalog IDs, titles, and genre names; they do not display ratings,
ranking scores, user demographics, posters, or inferred metadata. `--json` changes
formatting, not the underlying records.

The explorer has no network, web, or metadata-service functionality. The archived Lab
report remains the only source for its stored evaluation table. Recommendation text and
JSON include the held-out-period candidate note described above. Synthetic fixtures are
used for CLI tests; their training digest is matched to a temporary test report for the
success case, while a mismatch is tested separately. Real MovieLens files are not included
in the repository.
