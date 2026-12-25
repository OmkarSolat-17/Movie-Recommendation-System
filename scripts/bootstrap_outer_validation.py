"""Bootstrap uncertainty for the fixed outer-validation ranking comparison.

Uses only outer-training (fit) and outer-validation (evaluation) ratings. Held-out
test ratings are never loaded. Point estimates are checked against the archived
report before any interval is written, so a mismatch fails the run instead of
producing intervals for a different experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from movie_recommender.data import (
    load_movielens_catalog,
    load_movielens_outer_train_validation,
)
from movie_recommender.evaluation import per_user_ranking_metrics
from movie_recommender.models import MODEL_KINDS, Recommender

RANKING_K = 10
RELEVANCE_THRESHOLD = 4
ARCHIVE = REPOSITORY_ROOT / "docs" / "experiments" / "wp4-wp5-outer-validation.json"
DEFAULT_OUTPUT = (
    REPOSITORY_ROOT / "docs" / "experiments" / "wp4-wp5-outer-validation-bootstrap.json"
)
METRICS = ("precision", "recall", "ndcg")
PARITY_TOLERANCE = 1e-9


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _percentile_interval(samples: np.ndarray) -> list[float]:
    low, high = np.percentile(samples, [2.5, 97.5])
    return [float(low), float(high)]


def run(data_dir: Path, output: Path, resamples: int, seed: int) -> dict:
    u_data = data_dir / "u.data"
    u_item = data_dir / "u.item"
    if not u_data.is_file() or not u_item.is_file():
        raise FileNotFoundError("Expected u.data and u.item under --data-dir")

    archive = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    train, validation, fingerprints = load_movielens_outer_train_validation(u_data)
    if fingerprints["outer_training_sha256"] != archive["data"]["outer_training_sha256"]:
        raise RuntimeError("Outer-training SHA-256 differs from the archived report; stopping")
    movies = load_movielens_catalog(data_dir)

    per_model = {}
    user_order = None
    for kind in MODEL_KINDS:
        model = Recommender(kind).fit(train, movies)
        rows = sorted(
            per_user_ranking_metrics(
                model, validation, k=RANKING_K, relevance_threshold=RELEVANCE_THRESHOLD
            )
        )
        users = [row[0] for row in rows]
        if user_order is None:
            user_order = users
        elif users != user_order:
            raise RuntimeError(f"{kind} has a different ranking cohort")
        per_model[kind] = np.array([row[1:] for row in rows], dtype=float)

    n_users = len(user_order)
    if n_users != archive["ranking_cohort"]["ranking_users"]:
        raise RuntimeError("Ranking cohort size differs from the archived report")

    # Parity: point estimates must reproduce the archived aggregates exactly.
    for kind, matrix in per_model.items():
        archived = archive["models"][kind]["metrics"]
        for column, name in enumerate(METRICS):
            key = f"{name}@{RANKING_K}"
            value = float(matrix[:, column].mean())
            if abs(value - archived[key]) > PARITY_TOLERANCE:
                raise RuntimeError(f"{kind} {key} = {value}, archived {archived[key]}")

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_users, size=(resamples, n_users))

    summary = {}
    for kind, matrix in per_model.items():
        summary[kind] = {}
        for column, name in enumerate(METRICS):
            values = matrix[:, column]
            boot = values[indices].mean(axis=1)
            summary[kind][f"{name}@{RANKING_K}"] = {
                "point": float(values.mean()),
                "ci95": _percentile_interval(boot),
            }

    baseline = per_model["popularity"]
    comparisons = {}
    for kind, matrix in per_model.items():
        if kind == "popularity":
            continue
        comparisons[kind] = {}
        for column, name in enumerate(METRICS):
            diff = matrix[:, column] - baseline[:, column]
            boot = diff[indices].mean(axis=1)
            comparisons[kind][f"{name}@{RANKING_K}"] = {
                "difference_vs_popularity": float(diff.mean()),
                "ci95": _percentile_interval(boot),
                "share_of_resamples_above_zero": float(np.mean(boot > 0)),
            }

    result = {
        "experiment": "Bootstrap over the fixed WP4/WP5 outer-validation ranking cohort",
        "source_report": "docs/experiments/wp4-wp5-outer-validation.json",
        "fit_partition": "outer training only",
        "evaluation_partition": "outer validation only",
        "test_results_included": False,
        "ranking_users": n_users,
        "resamples": resamples,
        "seed": seed,
        "interval": "percentile 95%, resampling ranking users with replacement",
        "k": RANKING_K,
        "relevance_threshold": RELEVANCE_THRESHOLD,
        "parity_with_archive": "passed",
        "archive_sha256": _sha256(ARCHIVE),
        "models": summary,
        "paired_differences_vs_popularity": comparisons,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.resamples < 100:
        parser.error("--resamples must be at least 100")
    result = run(args.data_dir.expanduser().resolve(), args.output, args.resamples, args.seed)
    print(f"Wrote {args.output} (ranking users: {result['ranking_users']})")


if __name__ == "__main__":
    main()
