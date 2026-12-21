"""Run the fixed seven-model outer-validation comparison without test ratings."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from movie_recommender.data import (
    load_movielens_catalog,
    load_movielens_outer_train_validation,
    validate,
)
from movie_recommender.evaluation import evaluate
from movie_recommender.experiment_outputs import (
    prepare_experiment_outputs,
    write_experiment_outputs,
)
from movie_recommender.models import (
    EXPLICIT_MODEL_KIND,
    MODEL_KINDS,
    Recommender,
)

RANKING_K = 10
RELEVANCE_THRESHOLD = 4
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15
SOURCE_PATHS = (
    "scripts/run_wp4_wp5_outer_validation.py",
    "src/movie_recommender/data.py",
    "src/movie_recommender/evaluation.py",
    "src/movie_recommender/explicit_mf.py",
    "src/movie_recommender/models.py",
)
DEFAULT_JSON = REPOSITORY_ROOT / "artifacts/experiments/wp4-wp5-outer-validation.json"
DEFAULT_MARKDOWN = REPOSITORY_ROOT / "artifacts/experiments/wp4-wp5-outer-validation.md"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_metadata() -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Could not capture Git provenance") from exc
    if status.strip():
        raise RuntimeError("Run the controlled comparison from a clean, committed source tree")
    return {
        "source_commit": commit,
        "working_tree_dirty_at_run": False,
        "source_file_sha256": {name: _sha256(REPOSITORY_ROOT / name) for name in SOURCE_PATHS},
    }


def _configuration(model: Recommender) -> dict:
    if model.kind == EXPLICIT_MODEL_KIND:
        config = model.explicit_mf.config
        return {
            "n_factors": config.n_factors,
            "learning_rate": config.learning_rate,
            "lambda_bias": config.lambda_bias,
            "lambda_factor": config.lambda_factor,
            "seed": config.seed,
            "init_std": config.init_std,
            "epochs": config.epochs,
        }
    return {"factors": model.factors, "seed": model.seed, "alpha": model.alpha}


def _candidate_summary(train: pd.DataFrame, validation: pd.DataFrame, catalog_ids) -> dict:
    catalog = tuple(sorted({int(movie_id) for movie_id in catalog_ids}))
    catalog_set = set(catalog)
    seen_by_user = {
        int(user_id): {int(movie_id) for movie_id in group.movie_id}
        for user_id, group in train.groupby("user_id", sort=False)
    }
    relevant_by_user = {
        int(user_id): {
            int(movie_id) for movie_id in group.loc[group.rating >= RELEVANCE_THRESHOLD, "movie_id"]
        }
        for user_id, group in validation.groupby("user_id", sort=True)
    }
    eligible = tuple(user_id for user_id in sorted(relevant_by_user) if relevant_by_user[user_id])
    if not eligible:
        raise ValueError("Outer validation has no users with a rating >= 4")

    counts = []
    counts_by_user = []
    digest = hashlib.sha256()
    for user_id in eligible:
        relevant = relevant_by_user[user_id]
        seen = seen_by_user.get(user_id, set())
        if not relevant.issubset(catalog_set):
            raise ValueError("A relevant validation movie is absent from the static catalog")
        if relevant.intersection(seen):
            raise ValueError("A relevant validation movie was already seen in outer training")
        candidates = tuple(movie_id for movie_id in catalog if movie_id not in seen)
        if not candidates or not relevant.issubset(candidates):
            raise ValueError("A ranking user has no valid unseen catalog candidate")
        counts.append(len(candidates))
        counts_by_user.append({"user_id": user_id, "candidate_count": len(candidates)})
        row = {"user_id": user_id, "candidate_movie_ids": candidates}
        digest.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")

    return {
        "ranking_users": len(eligible),
        "relevance_threshold": RELEVANCE_THRESHOLD,
        "k": RANKING_K,
        "candidate_policy": "full static u.item catalog minus items seen by that user in outer training",
        "candidate_count_summary": {
            "minimum": int(min(counts)),
            "median": float(np.median(counts)),
            "maximum": int(max(counts)),
        },
        "candidate_counts_per_user": counts_by_user,
        "candidate_sets_sha256": digest.hexdigest(),
    }


def _markdown_report(record: dict) -> str:
    data = record["data"]
    cohort = record["ranking_cohort"]
    lines = [
        "# WP4/WP5 seven-model outer-validation comparison",
        "",
        "> Controlled validation comparison only: no hyperparameter search, model selection,",
        "> train-plus-validation refit, or official test scoring was performed.",
        "> This is separate from the earlier M1.2 selection/final-test experiment; no direct",
        "> cross-experiment metric comparison is asserted.",
        "",
        "## Split and data provenance",
        "",
        f"- Source commit: `{record['source']['source_commit']}`",
        f"- Run started (UTC): `{record['run_started_utc']}`",
        f"- Run completed (UTC): `{record['run_completed_utc']}`",
        f"- Outer-training interactions/users: {data['outer_training_interactions']:,} / {data['outer_training_users']:,}",
        f"- Outer-validation interactions/users: {data['outer_validation_interactions']:,} / {data['outer_validation_users']:,}",
        f"- Training-row SHA-256: `{data['outer_training_sha256']}`",
        f"- Validation-row SHA-256: `{data['outer_validation_sha256']}`",
        f"- Static catalog: {data['catalog_items']:,} items; `u.item` SHA-256 `{data['u_item_sha256']}`",
        "- Split: existing per-user chronological 70/15/15 targets; timestamp, then movie ID ascending.",
        "- Test-rating policy: only IDs/timestamps were used to determine per-user boundaries; test rating values were not converted, returned, fingerprinted, fitted on, or scored.",
        "",
        "## Cohort and candidates",
        "",
        f"- Ranking cohort: {cohort['ranking_users']:,} users with at least one validation rating ≥ {cohort['relevance_threshold']}; macro metrics use this same cohort.",
        f"- Candidate count per cohort user (min / median / max): {cohort['candidate_count_summary']['minimum']:,} / {cohort['candidate_count_summary']['median']:,.1f} / {cohort['candidate_count_summary']['maximum']:,}.",
        "- Exact candidate counts per ranking user are recorded in JSON (`ranking_cohort.candidate_counts_per_user`).",
        f"- Candidate set fingerprint: `{cohort['candidate_sets_sha256']}`.",
        f"- Candidate rule: {cohort['candidate_policy']}.",
        "- Recommendation order: each model's catalog score descending; exact ties use ascending movie ID (Explicit MF uses its unclipped raw score).",
        "",
        "## Results",
        "",
        "| Model | Configuration | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | Ranking users |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind, result in record["models"].items():
        config = ", ".join(f"{name}={value}" for name, value in result["configuration"].items())
        metrics = result["metrics"]
        cells = []
        for key in ("rmse", "mae", "precision@10", "recall@10", "ndcg@10"):
            value = metrics.get(key)
            cells.append("—" if value is None else f"{value:.8f}")
        lines.append(
            f"| {kind} | `{config}` | " + " | ".join(cells) + f" | {metrics['ranking_users']} |"
        )
    lines.extend(
        [
            "",
            "Popularity is a count score, so RMSE/MAE are unavailable rather than zero.",
            "All six legacy kinds use their existing defaults. Explicit MF uses the frozen WP3 configuration above and exactly one epoch; validation did not change its settings.",
            "",
            "## Provenance note",
            "",
            record["historical_provenance_note"],
            "",
            "The exact runner used for this comparison is committed at the source commit above; source-file SHA-256 values and runtime versions are in the JSON record.",
            "",
        ]
    )
    return "\n".join(lines)


def run(data_dir: Path, json_output: Path, markdown_output: Path) -> dict:
    json_output, markdown_output = prepare_experiment_outputs(
        json_output, markdown_output, REPOSITORY_ROOT
    )
    run_started_utc = datetime.now(UTC).isoformat()
    wall_started = time.perf_counter()
    source = _git_metadata()
    data_dir = data_dir.expanduser().resolve()
    u_data = data_dir / "u.data"
    u_item = data_dir / "u.item"
    if not u_data.is_file() or not u_item.is_file():
        raise FileNotFoundError("Expected u.data and u.item under --data-dir")

    train, validation, partition_fingerprints = load_movielens_outer_train_validation(u_data)
    movies = load_movielens_catalog(data_dir)
    validate(train, movies)
    validate(validation, movies)

    catalog_ids = movies.movie_id.to_numpy()
    ranking_cohort = _candidate_summary(train, validation, catalog_ids)
    model_results = {}
    expected_seen = {
        int(user_id): {int(movie_id) for movie_id in group.movie_id}
        for user_id, group in train.groupby("user_id", sort=False)
    }
    expected_catalog = np.sort(movies.movie_id.unique())

    for kind in MODEL_KINDS:
        model = Recommender(kind).fit(train, movies)
        if model.seen != expected_seen:
            raise RuntimeError(
                f"{kind} has a different seen-item mapping from the shared train partition"
            )
        if not np.array_equal(model.movie_ids, expected_catalog):
            raise RuntimeError(f"{kind} has a different candidate catalog")
        metrics = evaluate(
            model,
            validation,
            k=RANKING_K,
            relevance_threshold=RELEVANCE_THRESHOLD,
            partition="validation",
        )
        if metrics["ranking_users"] != ranking_cohort["ranking_users"]:
            raise RuntimeError(f"{kind} used a different validation ranking cohort")
        result = {
            "configuration": _configuration(model),
            "metrics": metrics,
        }
        if kind == EXPLICIT_MODEL_KIND:
            result["actual_epochs_trained"] = model.explicit_mf.epochs_trained
        model_results[kind] = result

    run_completed_utc = datetime.now(UTC).isoformat()
    record = {
        "experiment": "WP4/WP5 controlled seven-model outer-validation comparison",
        "status": "completed_outer_validation_comparison",
        "run_started_utc": run_started_utc,
        "run_completed_utc": run_completed_utc,
        "elapsed_seconds": time.perf_counter() - wall_started,
        "source": source,
        "runtime_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": version("scikit-learn"),
        },
        "data": {
            "dataset": "MovieLens 100K",
            "outer_split": {
                "function": "split_train_validation_metadata (shared count rules with split_train_validation_test)",
                "target_training_fraction": 0.70,
                "target_validation_fraction": VALIDATION_FRACTION,
                "target_test_fraction_for_boundary_reconstruction_only": TEST_FRACTION,
                "ordering": "user_id ascending, timestamp ascending, movie_id ascending",
            },
            "outer_training_interactions": len(train),
            "outer_training_users": int(train.user_id.nunique()),
            "outer_validation_interactions": len(validation),
            "outer_validation_users": int(validation.user_id.nunique()),
            "outer_training_sha256": partition_fingerprints["outer_training_sha256"],
            "outer_validation_sha256": partition_fingerprints["outer_validation_sha256"],
            "catalog_items": len(movies),
            "u_item_sha256": _sha256(u_item),
            "rating_access_policy": {
                "split_metadata_fields": ["user_id", "movie_id", "timestamp"],
                "test_rating_values_converted_or_returned": False,
                "test_rating_values_hashed": False,
                "test_metrics_computed": False,
                "test_partition_ratings_used_for_fit_or_evaluation": False,
                "partition_fingerprints_cover": [
                    "outer training raw rows",
                    "outer validation raw rows",
                ],
                "whole_u_data_hash_omitted_to_avoid_hashing_test_rating_bytes": True,
            },
        },
        "protocol": {
            "comparison_type": "fixed outer-validation comparison; not hyperparameter tuning or model selection",
            "models": list(MODEL_KINDS),
            "fit_partition": "outer training only",
            "evaluation_partition": "outer validation only",
            "ranking_metric": "macro precision@10, recall@10, binary NDCG@10",
            "rating_metrics": "RMSE and MAE on validation for rating-producing models; unavailable for popularity counts",
            "relevance_threshold": RELEVANCE_THRESHOLD,
            "candidate_policy": "full static u.item catalog minus items seen by the user in outer training",
            "candidate_order": "per-model catalog-ranking score descending, exact ties by ascending movie_id; Explicit MF uses its unclipped raw estimate",
            "validation_used_to_change_parameters_epochs_or_logic": False,
            "train_plus_validation_refit_performed": False,
            "official_test_scores_computed": False,
            "direct_comparability_to_m1_2_claimed": False,
        },
        "ranking_cohort": ranking_cohort,
        "models": model_results,
        "historical_provenance_note": (
            "Batch 1's WP2/WP3 reports and timestamps were preserved unchanged. The historical "
            "JSON records execution-time runner SHA-256 "
            "eac94ad95a8816195231671daf9393ce621b0cbea0af9cc1308e5b4bb921995c; the "
            "preserved committed post-report runner hashes to "
            "17399f4901168f53aea73dbb8c62d1b38f908cc8475f9fd58e2fca19b3b25e16. The "
            "execution-time hash does not match any retained Git blob, so that exact "
            "runner snapshot cannot be recovered. No attempt was made to reconstruct "
            "the historical runner or correct its timestamps."
        ),
    }

    write_experiment_outputs(
        json_output,
        markdown_output,
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
        _markdown_report(record),
        REPOSITORY_ROOT,
    )
    return record


def _resolve_output(path: Path) -> Path:
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN)
    args = parser.parse_args(argv)
    record = run(
        args.data_dir,
        _resolve_output(args.json_output),
        _resolve_output(args.markdown_output),
    )
    print(
        json.dumps(
            {
                "status": record["status"],
                "source_commit": record["source"]["source_commit"],
                "run_started_utc": record["run_started_utc"],
                "run_completed_utc": record["run_completed_utc"],
                "ranking_users": record["ranking_cohort"]["ranking_users"],
                "models": list(record["models"]),
                "json_output": str(_resolve_output(args.json_output)),
                "markdown_output": str(_resolve_output(args.markdown_output)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
