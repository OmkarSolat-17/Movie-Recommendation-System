# Terminal explorer

`movie-explore` is a read-only companion to `movie-recommender`. It uses Python's
standard `argparse` interface and emits human-readable text or JSON via `--json`.
The existing `movie-recommender` command and its evaluation behavior are unchanged.

## Commands

- `models` describes the seven supported model kinds. Popularity is a training
  interaction count, not a predicted rating; its RMSE does not apply. Explicit MF is
  marked as opt-in.
- `method` summarizes the existing split and evaluation protocol. It does not run an
  experiment or alter archived results.
- `lab` reads only
  `docs/experiments/wp4-wp5-outer-validation.json`, labels it as outer validation, and
  reports no test results. This is a fixed comparison, not model selection. Popularity's
  stored RMSE is displayed as `n/a`.
- `search TEXT --data-dir DIR` performs case-insensitive substring matching on movie
  titles.
- `genre NAME --data-dir DIR` accepts one of the canonical genres, case-insensitively.
- `movie ID --data-dir DIR` shows the requested movie's ID, title, and genre names.
- `recommend USER_ID --data-dir DIR` fits the selected model (default: `hybrid`) on the
  existing chronological outer-training partition only. The shared data loader rebuilds
  that split from user, movie, and timestamp metadata, then parses rating values only for
  rows assigned to outer training. The command requires a user with outer-training
  interactions and relies on `Recommender.recommend()` to exclude movies already seen in
  that fitting partition. Use `--model` to choose any of the seven model kinds and
  `--limit` for the maximum number of results.

The catalog commands require MovieLens `u.item`; recommendations require `u.data` as
well. Search, genre, and recommendation result limits are bounded from 1 through 50.
Movie and recommendation result rows include only catalog IDs, titles, and genre names;
they do not display ratings, ranking scores, user demographics, posters, or inferred
metadata. `--json` changes formatting, not the underlying records.

The explorer has no network, web, or metadata-service functionality. The archived Lab
report remains the only source for its stored evaluation table. Small synthetic fixtures
are used for CLI tests; real MovieLens files are not included in the repository.
