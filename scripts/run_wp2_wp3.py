#!/usr/bin/env python3
"""Run the authorized WP2/WP3 MovieLens 100K inner-fold experiment.

This standalone script is intentionally separate from the project's default CLI.
It reconstructs only the current chronological outer-training ratings and never
fits or scores on outer validation/test ratings.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from movie_recommender.data import (
    load_movielens_outer_training,
    split_expanding_chronological_folds,
)
from movie_recommender.experiment_outputs import (
    prepare_experiment_outputs,
    write_experiment_outputs,
)
from movie_recommender.explicit_mf import ExplicitMF
from movie_recommender.tuning import (
    FACTOR_GRID,
    LAMBDA_BIAS_GRID,
    LAMBDA_FACTOR_GRID,
    LEARNING_RATE_GRID,
    MAX_EPOCHS,
    PATIENCE,
    RANKING_K,
    RELEVANCE_THRESHOLD,
    SEED,
    FullCatalogEvaluator,
    build_configuration_grid,
    estimate_full_run_seconds,
    fit_configuration_on_fold,
    median_best_epoch,
    peak_process_rss_bytes,
    run_benchmark_preflight,
    select_configuration,
    summarize_configurations,
)

MEMORY_LIMIT_BYTES = 1024**3
RUNTIME_LIMIT_SECONDS = 60 * 60
DEFAULT_JSON_OUTPUT = Path("artifacts/experiments/wp2-wp3-movielens100k.json")
DEFAULT_MARKDOWN_OUTPUT = Path("artifacts/experiments/wp2-wp3-movielens100k.md")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_catalog_ids(path: Path) -> list[int]:
    """Read only the static item IDs; no ratings or held-out labels are used."""
    movie_ids = []
    with path.open("rb") as source:
        for line_number, line in enumerate(source, start=1):
            movie_id = line.partition(b"|")[0]
            try:
                movie_ids.append(int(movie_id))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid MovieLens u.item movie ID at line {line_number}"
                ) from exc
    if not movie_ids or len(set(movie_ids)) != len(movie_ids):
        raise ValueError("MovieLens u.item must contain unique movie IDs")
    return sorted(movie_ids)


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
        raise RuntimeError("Could not capture Git source provenance") from exc
    return {"source_commit": commit, "working_tree_dirty_at_run": bool(status.strip())}


def _runtime_versions() -> dict:
    versions = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": importlib.metadata.version("scikit-learn"),
        "project": importlib.metadata.version("movie-recommendation-system")
        if _is_installed_project()
        else "source checkout (not installed)",
        "cpu_count": os.cpu_count(),
    }
    try:
        from threadpoolctl import threadpool_info

        versions["threadpools"] = threadpool_info()
    except ImportError:
        versions["threadpools"] = []
    return versions


def _is_installed_project() -> bool:
    try:
        importlib.metadata.version("movie-recommendation-system")
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _source_hashes() -> dict[str, str]:
    paths = (
        "src/movie_recommender/data.py",
        "src/movie_recommender/explicit_mf.py",
        "src/movie_recommender/tuning.py",
        "scripts/run_wp2_wp3.py",
    )
    return {path: _sha256_file(REPOSITORY_ROOT / path) for path in paths}


def _python_scalar(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _timestamp_boundary(frame: pd.DataFrame, *, first: bool):
    if frame.empty:
        return None
    ordered = frame.sort_values(["timestamp", "movie_id"], kind="mergesort")
    row = ordered.iloc[0 if first else -1]
    return {"timestamp": _python_scalar(row.timestamp), "movie_id": _python_scalar(row.movie_id)}


def _frame_count_stats(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {
            "interactions": 0,
            "users_with_rows": 0,
            "per_user_min": None,
            "per_user_median": None,
            "per_user_max": None,
        }
    counts = frame.groupby("user_id", sort=True).size()
    return {
        "interactions": len(frame),
        "users_with_rows": int(counts.size),
        "per_user_min": int(counts.min()),
        "per_user_median": float(counts.median()),
        "per_user_max": int(counts.max()),
    }


def _canonical_id_digest(values) -> str:
    payload = json.dumps([_python_scalar(value) for value in values], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _fold_record(fold, evaluator, outer_train: pd.DataFrame) -> dict:
    train_by_user = {user_id: group for user_id, group in fold.train.groupby("user_id", sort=False)}
    validation_by_user = {
        user_id: group for user_id, group in fold.validation.groupby("user_id", sort=False)
    }
    outer_counts = outer_train.groupby("user_id", sort=True).size()
    per_user_boundaries = []
    for user_id in outer_counts.index:
        train_rows = train_by_user.get(user_id, fold.train.iloc[:0])
        validation_rows = validation_by_user.get(user_id, fold.validation.iloc[:0])
        history_size = int(outer_counts.loc[user_id])
        n_train = len(train_rows)
        n_validation = len(validation_rows)
        per_user_boundaries.append(
            {
                "user_id": _python_scalar(user_id),
                "outer_training_history_size": history_size,
                "train_interactions": int(n_train),
                "validation_interactions": int(n_validation),
                "excluded_later_interactions": int(history_size - n_train - n_validation),
                "train_last_order_key": _timestamp_boundary(train_rows, first=False),
                "validation_first_order_key": _timestamp_boundary(validation_rows, first=True),
                "validation_last_order_key": _timestamp_boundary(validation_rows, first=False),
            }
        )

    cohort_ids = [_python_scalar(user_id) for user_id in evaluator.cohort.user_ids]
    candidate_counts = evaluator.cohort.candidate_counts
    relevant_counts = evaluator.cohort.relevant_counts
    return {
        "fold_id": fold.fold_id,
        "target_training_fraction_per_user": fold.train_fraction,
        "target_next_validation_fraction_per_user": fold.validation_fraction,
        "split_rule": (
            "For n=1: 1 train, 0 validation. For n>=2: train=floor(target*n), clipped to "
            "[1,n-1]; validation=ceil(0.15*n), clipped to remaining rows; all later rows excluded."
        ),
        "ordering": "per user by timestamp ascending, then movie_id ascending; exact ordering-key ties rejected",
        "training": {
            **_frame_count_stats(fold.train),
            "timestamp_min": _python_scalar(fold.train.timestamp.min())
            if not fold.train.empty
            else None,
            "timestamp_max": _python_scalar(fold.train.timestamp.max())
            if not fold.train.empty
            else None,
        },
        "validation": {
            **_frame_count_stats(fold.validation),
            "timestamp_min": _python_scalar(fold.validation.timestamp.min())
            if not fold.validation.empty
            else None,
            "timestamp_max": _python_scalar(fold.validation.timestamp.max())
            if not fold.validation.empty
            else None,
        },
        "excluded_later_interactions": int(fold.excluded_interactions),
        "ranking_cohort": {
            "eligibility": "at least one validation rating >= 4 and at least one catalog item unseen in fold training",
            "user_count": len(cohort_ids),
            "eligible_user_ids": cohort_ids,
            "eligible_user_ids_sha256": _canonical_id_digest(cohort_ids),
            "relevant_items_per_user_min": int(relevant_counts.min()),
            "relevant_items_per_user_median": float(np.median(relevant_counts)),
            "relevant_items_per_user_max": int(relevant_counts.max()),
            "valid_candidate_items_per_user_min": int(candidate_counts.min()),
            "valid_candidate_items_per_user_median": float(np.median(candidate_counts)),
            "valid_candidate_items_per_user_max": int(candidate_counts.max()),
        },
        "per_user_boundaries": per_user_boundaries,
    }


def _config_record(config) -> dict:
    return {
        "n_factors": int(config.n_factors),
        "learning_rate": float(config.learning_rate),
        "lambda_bias": float(config.lambda_bias),
        "lambda_factor": float(config.lambda_factor),
        "seed": int(config.seed),
        "max_epochs": int(config.epochs),
        "init_std": float(config.init_std),
    }


def _benchmark_record(results) -> list[dict]:
    records = []
    for result in results:
        objectives = [point.training_objective for point in result.history]
        deltas = [later - earlier for earlier, later in pairwise(objectives)]
        records.append(
            {
                "config": _config_record(result.config),
                "fold_id": result.fold_id,
                "warmup_epoch": {
                    "epoch": result.history[0].epoch,
                    "training_seconds": result.history[0].training_seconds,
                    "evaluation_seconds": result.history[0].evaluation_seconds,
                    "objective_seconds": result.history[0].objective_seconds,
                },
                "epochs_run": result.epochs_run,
                "best_epoch_under_validation_rule": result.best_epoch,
                "best_ndcg_at_10": result.best_ndcg_at_10,
                "best_rmse": result.best_rmse,
                "parameter_array_bytes": result.parameter_array_bytes,
                "parameter_array_bytes_by_name": result.parameter_array_bytes_by_name,
                "objective_behavior": {
                    "first": objectives[0],
                    "last": objectives[-1],
                    "minimum": min(objectives),
                    "maximum": max(objectives),
                    "decreased_from_first_to_last": objectives[-1] < objectives[0],
                    "nonincreasing_transitions": sum(delta <= 0 for delta in deltas),
                    "transitions": len(deltas),
                },
                "validation_curve": [
                    {
                        "epoch": point.epoch,
                        "ndcg_at_10": point.ndcg_at_10,
                        "rmse": point.rmse,
                        "training_objective": point.training_objective,
                        "training_seconds": point.training_seconds,
                        "evaluation_seconds": point.evaluation_seconds,
                        "objective_seconds": point.objective_seconds,
                    }
                    for point in result.history
                ],
                "post_warmup_training_epoch_seconds": [
                    point.training_seconds for point in result.history[1:]
                ],
                "post_warmup_validation_seconds": [
                    point.evaluation_seconds for point in result.history[1:]
                ],
            }
        )
    return records


def _fold_metric_record(result) -> dict:
    return {
        "config": _config_record(result.config),
        "fold_id": result.fold_id,
        "best_epoch": int(result.best_epoch),
        "epochs_run": int(result.epochs_run),
        "best_ndcg_at_10": float(result.best_ndcg_at_10),
        "best_rmse": float(result.best_rmse),
        "ranking_users": int(result.ranking_users),
        "total_training_seconds": float(result.total_training_seconds),
        "total_evaluation_seconds": float(result.total_evaluation_seconds),
    }


def _summary_record(summary) -> dict:
    return {
        "config": _config_record(summary.config),
        "mean_ndcg_at_10": summary.mean_ndcg_at_10,
        "sample_std_ndcg_at_10": summary.sample_std_ndcg_at_10,
        "mean_fold_rmse": summary.mean_rmse,
        "fold_best_epochs": [result.best_epoch for result in summary.fold_results],
        "fold_ndcg_at_10": [result.best_ndcg_at_10 for result in summary.fold_results],
        "fold_rmse": [result.best_rmse for result in summary.fold_results],
    }


def _markdown_report(record: dict) -> str:
    source = record["source"]
    data = record["data"]
    folds = record["folds"]
    benchmark = record["benchmark"]
    gate = record["preflight_gate"]
    peak_rss_bytes = gate["peak_process_rss_bytes"]
    peak_rss_text = (
        f"{peak_rss_bytes / (1024**3):.4f} GiB / 1.0000 GiB limit ({peak_rss_bytes:,} bytes)"
        if peak_rss_bytes is not None
        else "unavailable / 1.0000 GiB limit (memory gate fails when RSS cannot be measured)"
    )
    lines = [
        "# WP2/WP3 MovieLens 100K inner-fold tuning record",
        "",
        f"- Run started: `{record['run_started_utc']}`",
        f"- Source/base commit: `{source['source_commit']}`",
        f"- Working tree dirty at run: `{source['working_tree_dirty_at_run']}`",
        f"- Status: **{record['status']}**",
        "",
        "## Outer-training-only data provenance",
        "",
        f"- Dataset: {data['dataset']} (`u.data` + static `u.item` catalog).",
        f"- Outer training rows: {data['outer_training_interactions']:,}; users: {data['outer_training_users']:,}; items seen in outer training: {data['outer_training_unique_items']:,}.",
        f"- Outer-training-only fingerprint: `{data['outer_training_sha256']}`.",
        f"- Whole `u.data` source SHA-256 (integrity metadata only): `{data['u_data_sha256']}`.",
        f"- `u.item` SHA-256: `{data['u_item_sha256']}`; catalog-ID fingerprint: `{data['catalog_ids_sha256']}`.",
        "- The existing 70/15/15 chronological outer split was reconstructed from `u.data` user/movie/timestamp fields. The rating field was parsed only for selected outer-training rows; held-out rating values were not used or passed to tuning. No official outer validation/test metrics were computed.",
        "",
        "## WP2 folds and ranking cohorts",
        "",
        "Timestamp ties use ascending movie ID; exact `(user_id, timestamp, movie_id)` ties fail. Per-user targets are earliest 60%, 70%, and 80%, followed by the next 15%; later rows are excluded. Small-history rounding is recorded in the JSON alongside every user's exact boundary keys.",
        "",
        "| Fold | Train target | Train rows | Validation rows | Excluded later | Train users | Validation users | Ranking cohort | Candidate count min / median / max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fold in folds:
        cohort = fold["ranking_cohort"]
        lines.append(
            f"| {fold['fold_id']} | {fold['target_training_fraction_per_user']:.0%} | "
            f"{fold['training']['interactions']:,} | {fold['validation']['interactions']:,} | "
            f"{fold['excluded_later_interactions']:,} | {fold['training']['users_with_rows']:,} | "
            f"{fold['validation']['users_with_rows']:,} | {cohort['user_count']:,} | "
            f"{cohort['valid_candidate_items_per_user_min']} / "
            f"{cohort['valid_candidate_items_per_user_median']:.1f} / "
            f"{cohort['valid_candidate_items_per_user_max']} |"
        )
    lines.extend(
        [
            "",
            "Eligible user ID lists and full per-user train/validation/excluded boundaries are in the JSON record. The cohort requires at least one validation rating ≥4 and at least one fold-training-unseen catalog item; no empty cohort was silently dropped.",
            "",
            "## WP3 grid and checkpoint/selection rules",
            "",
            f"- Grid: {len(record['grid']['configurations'])} settings; factors `{FACTOR_GRID}`, learning rates `{LEARNING_RATE_GRID}`, bias regularization `{LAMBDA_BIAS_GRID}`, factor regularization `{LAMBDA_FACTOR_GRID}`.",
            f"- Seed `{SEED}`, max `{MAX_EPOCHS}` epochs, patience `{PATIENCE}`, WP1 default initialization standard deviation `0.01`.",
            "- Each epoch is evaluated on that fold's validation data. Best checkpoint: highest NDCG@10, then lower validation RMSE on an exact NDCG tie; an exact tie on both keeps the earlier epoch. Stop after five epochs without a new lexicographic best.",
            "- Configuration selection: highest mean fold NDCG@10, lowest sample standard deviation (`ddof=1`), lowest mean fold RMSE, fewer factors, then ascending canonical `(factors, learning rate, lambda_bias, lambda_factor)` order. Comparisons use unrounded values; aggregate values are shown to 12 decimals in Markdown and JSON retains full precision.",
            "- Final fit epoch count: median of the selected configuration's three fold-best epochs; the final fit uses complete outer training only and is not scored on outer validation/test.",
            "",
            "## Actual-data preflight and gates",
            "",
            f"- Preflight fold: `{benchmark['fold_id']}`; all three factor counts were warmed up and measured on actual MovieLens data.",
            f"- Peak process RSS: {peak_rss_text}.",
            f"- Estimated total runtime including setup, preflight, all 72 fits, final refit, and 20% safety margin: {gate['estimated_full_run_seconds'] / 60:.2f} minutes / 60.00 minutes limit.",
            f"- Runtime gate: **{'PASS' if gate['runtime_gate_passed'] else 'FAIL'}**; memory gate: **{'PASS' if gate['memory_gate_passed'] else 'FAIL'}**; overall: **{'PASS' if gate['passed'] else 'FAIL'}**.",
            "",
            "| Factors | Epochs | Warm-up train (s) | Median post-warm-up train (s) | Median validation (s) | Parameter arrays (bytes) | Objective first → last | Best NDCG@10 / RMSE / epoch |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in benchmark["factor_runs"]:
        post_train = item["post_warmup_training_epoch_seconds"]
        eval_times = item["post_warmup_validation_seconds"]
        median_train = float(np.median(post_train)) if post_train else 0.0
        median_eval = float(np.median(eval_times)) if eval_times else 0.0
        lines.append(
            f"| {item['config']['n_factors']} | {item['epochs_run']} | "
            f"{item['warmup_epoch']['training_seconds']:.4f} | {median_train:.4f} | "
            f"{median_eval:.4f} | {item['parameter_array_bytes']:,} | "
            f"{item['objective_behavior']['first']:.6f} → {item['objective_behavior']['last']:.6f} | "
            f"{item['best_ndcg_at_10']:.6f} / {item['best_rmse']:.6f} / "
            f"{item['best_epoch_under_validation_rule']} |"
        )
    lines.extend(
        [
            "",
            "### Preflight epoch curves",
            "",
            "Each row gives `epoch: NDCG@10 / RMSE / training objective` in the order observed; per-epoch timings are in the JSON record.",
            "",
            "| Factors | Epoch curve (NDCG@10 / RMSE / objective) |",
            "|---:|---|",
        ]
    )
    for item in benchmark["factor_runs"]:
        curve_text = "; ".join(
            f"{point['epoch']}: {point['ndcg_at_10']:.5f} / {point['rmse']:.5f} / {point['training_objective']:.5f}"
            for point in item["validation_curve"]
        )
        lines.append(f"| {item['config']['n_factors']} | {curve_text} |")

    selection = record.get("selection")
    if selection and selection.get("status") == "completed":
        lines.extend(
            [
                "",
                "## Full 24-configuration, three-fold search (72 fits)",
                "",
                "| Factors | LR | λbias | λfactor | Fold 60% NDCG / RMSE / epoch | Fold 70% NDCG / RMSE / epoch | Fold 80% NDCG / RMSE / epoch | Mean NDCG | Sample SD | Mean RMSE |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for summary in selection["configuration_summaries"]:
            config = summary["config"]
            fold_values = []
            for ndcg, rmse, epoch in zip(
                summary["fold_ndcg_at_10"],
                summary["fold_rmse"],
                summary["fold_best_epochs"],
                strict=True,
            ):
                fold_values.append(f"{ndcg:.9f} / {rmse:.9f} / {epoch}")
            marker = " **SELECTED**" if config == selection["selected_config"] else ""
            lines.append(
                f"| {config['n_factors']}{marker} | {config['learning_rate']:.3f} | "
                f"{config['lambda_bias']:.2f} | {config['lambda_factor']:.2f} | "
                f"{fold_values[0]} | {fold_values[1]} | {fold_values[2]} | "
                f"{summary['mean_ndcg_at_10']:.12f} | "
                f"{summary['sample_std_ndcg_at_10']:.12f} | "
                f"{summary['mean_fold_rmse']:.12f} |"
            )
        selected = selection["selected_config"]
        lines.extend(
            [
                "",
                "### Frozen settings for later integration",
                "",
                f"- Selected: factors `{selected['n_factors']}`, learning rate `{selected['learning_rate']}`, bias regularization `{selected['lambda_bias']}`, factor regularization `{selected['lambda_factor']}`, seed `{selected['seed']}`, initialization std `{selected['init_std']}`.",
                f"- Three-fold mean NDCG@10 `{selection['mean_ndcg_at_10']:.12f}`, sample SD `{selection['sample_std_ndcg_at_10']:.12f}`, mean fold RMSE `{selection['mean_fold_rmse']:.12f}`.",
                f"- Fold-best epochs `{selection['fold_best_epochs']}`; median/final-fit epochs `{selection['median_epoch_for_final_fit']}`.",
                f"- Final full-outer-training fit: `{record['final_fit']['epochs_trained']}` epochs; training objective `{record['final_fit']['training_objective']:.6f}`; elapsed `{record['final_fit']['elapsed_seconds']:.2f}` s. No outer validation/test score was computed.",
                "",
                f"Completed {record['actual_runtime']['configuration_fold_fits']}/72 configuration/fold fits. Total elapsed including setup/preflight/search/final fit: {record['actual_runtime']['total_seconds'] / 60:.2f} minutes.",
            ]
        )
    else:
        reason = record.get("selection", {}).get("reason", "not run")
        lines.extend(
            [
                "",
                "## Full search status",
                "",
                f"The 72-fit search and final outer-training refit were **not run** because the preflight gate did not pass: {reason}.",
                "No configuration was selected and no grid fit was silently dropped or reduced.",
            ]
        )

    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- Re-run command: `{record['execution']['command']}`.",
            "- Exact source-file hashes, environment versions, fold/cohort details, per-epoch preflight curves, all fold metrics (if run), and gate calculations are in the sibling JSON record.",
            "- The recorded source commit is the parent/base commit visible at execution; `source_file_sha256` identifies the exact source files used for the run. Any post-run report-only repair and its corrected script hash are noted below.",
            "- No changes were made to the default CLI or the six existing recommender algorithms.",
            "",
        ]
    )
    for superseded in record.get("superseded_runs", []):
        lines.append(f"- Superseded run (excluded from all results): {superseded['reason']}")
    report_fix = record.get("post_run_reporting_fix")
    if report_fix:
        lines.extend(
            [
                f"- Post-run report-only change: {report_fix['description']}",
                f"- Current report-script SHA-256: `{report_fix['corrected_script_sha256']}`; the hash captured at experiment execution remains unchanged in the JSON.",
            ]
        )
    return "\n".join(lines)


def _write_records(json_path: Path, markdown_path: Path, record: dict) -> None:
    write_experiment_outputs(
        json_path,
        markdown_path,
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
        _markdown_report(record),
        REPOSITORY_ROOT,
    )


def run(data_dir: Path, json_output: Path, markdown_output: Path) -> dict:
    json_output, markdown_output = prepare_experiment_outputs(
        json_output, markdown_output, REPOSITORY_ROOT
    )
    started_wall = time.perf_counter()
    run_started_utc = datetime.now(UTC).isoformat()
    source = _git_metadata()
    source["source_file_sha256"] = _source_hashes()
    source["runtime_versions"] = _runtime_versions()

    u_data = data_dir / "u.data"
    u_item = data_dir / "u.item"
    if not u_data.is_file() or not u_item.is_file():
        raise FileNotFoundError("Expected MovieLens u.data and u.item files in --data-dir")

    setup_started = time.perf_counter()
    outer_train, outer_training_sha256 = load_movielens_outer_training(u_data)
    catalog_ids = _read_catalog_ids(u_item)
    if not set(outer_train.movie_id).issubset(set(catalog_ids)):
        raise ValueError("Outer-training ratings reference a movie absent from u.item")
    folds = split_expanding_chronological_folds(outer_train)
    evaluators = tuple(FullCatalogEvaluator(fold, catalog_ids) for fold in folds)
    setup_seconds = time.perf_counter() - setup_started

    catalog_digest = _canonical_id_digest(catalog_ids)
    data_record = {
        "dataset": "MovieLens 100K",
        "source_files": ["u.data", "u.item"],
        "u_data_sha256": _sha256_file(u_data),
        "u_item_sha256": _sha256_file(u_item),
        "outer_split_reconstruction": {
            "function": "split_train_validation_test",
            "target_validation_fraction": 0.15,
            "target_test_fraction": 0.15,
            "target_training_fraction": 0.70,
            "ordering": "timestamp ascending then movie_id ascending within user",
            "rating_column_handling": "parsed only for rows assigned to outer training",
        },
        "outer_training_interactions": len(outer_train),
        "outer_training_users": int(outer_train.user_id.nunique()),
        "outer_training_unique_items": int(outer_train.movie_id.nunique()),
        "outer_training_sha256": outer_training_sha256,
        "catalog_items": len(catalog_ids),
        "catalog_ids_sha256": catalog_digest,
        "rating_field_access_policy": (
            "u.data user/movie/timestamp metadata was used to reproduce the existing outer split; "
            "rating bytes were converted to numbers only for outer-training rows. Held-out rating "
            "values were not passed to fold construction, evaluation, tuning, or final fitting."
        ),
    }
    fold_records = [
        _fold_record(fold, evaluator, outer_train)
        for fold, evaluator in zip(folds, evaluators, strict=True)
    ]

    benchmark_started = time.perf_counter()
    benchmark_results = run_benchmark_preflight(folds[0], evaluators[0])
    benchmark_wall_seconds = time.perf_counter() - benchmark_started
    peak_rss = peak_process_rss_bytes()
    runtime_estimate = estimate_full_run_seconds(
        benchmark_results,
        folds,
        evaluators,
        outer_train_interactions=len(outer_train),
        benchmark_wall_seconds=benchmark_wall_seconds,
        setup_seconds=setup_seconds,
    )
    runtime_estimate["runtime_gate_passed"] = bool(
        runtime_estimate["estimated_full_run_seconds"] <= RUNTIME_LIMIT_SECONDS
    )
    memory_gate_passed = peak_rss is not None and peak_rss <= MEMORY_LIMIT_BYTES
    preflight_gate = {
        **runtime_estimate,
        "peak_process_rss_bytes": peak_rss,
        "peak_process_rss_gib": peak_rss / (1024**3) if peak_rss is not None else None,
        "memory_limit_bytes": MEMORY_LIMIT_BYTES,
        "memory_limit_gib": 1.0,
        "memory_gate_passed": bool(memory_gate_passed),
        "passed": bool(runtime_estimate["runtime_gate_passed"] and memory_gate_passed),
    }

    record = {
        "experiment": "WP2 chronological expanding folds + WP3 ExplicitMF hyperparameter tuning",
        "execution": {
            "script": "scripts/run_wp2_wp3.py",
            "command": shlex.join(
                [
                    "python",
                    "scripts/run_wp2_wp3.py",
                    "--data-dir",
                    str(data_dir),
                    "--json-out",
                    str(json_output),
                    "--markdown-out",
                    str(markdown_output),
                ]
            ),
            "python_executable": sys.executable,
            "data_directory": str(data_dir),
            "json_output": str(json_output),
            "markdown_output": str(markdown_output),
        },
        "run_started_utc": run_started_utc,
        "status": "preflight_complete",
        "source": source,
        "data": data_record,
        "training_settings": {
            "seed": SEED,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "initialization_std": 0.01,
            "relevance_threshold": RELEVANCE_THRESHOLD,
            "ranking_metric": f"macro NDCG@{RANKING_K}",
            "rating_metric": "RMSE over all inner-validation interactions using clipped predict() values",
            "checkpoint_rule": "highest NDCG@10, then lower RMSE on exact NDCG tie; exact tie on both retains earliest epoch",
            "patience_rule": "stop after 5 consecutive evaluated epochs without a new lexicographic best checkpoint",
            "configuration_rule": "highest mean NDCG@10, lowest sample standard deviation (ddof=1), lowest mean fold RMSE, fewer factors, then ascending (factors, learning_rate, lambda_bias, lambda_factor)",
            "final_epoch_rule": "median of the selected configuration's three fold-best epochs",
        },
        "grid": {
            "n_factors": list(FACTOR_GRID),
            "learning_rates": list(LEARNING_RATE_GRID),
            "lambda_bias": list(LAMBDA_BIAS_GRID),
            "lambda_factor": list(LAMBDA_FACTOR_GRID),
            "configuration_count": len(build_configuration_grid()),
            "configurations": [_config_record(config) for config in build_configuration_grid()],
            "canonical_order": ["n_factors", "learning_rate", "lambda_bias", "lambda_factor"],
        },
        "folds": fold_records,
        "benchmark": {
            "fold_id": folds[0].fold_id,
            "warmup": "the first epoch of each factor run; it is included in the validation/objective curve and excluded from steady-epoch timing summaries",
            "wall_seconds": benchmark_wall_seconds,
            "factor_runs": _benchmark_record(benchmark_results),
        },
        "preflight_gate": preflight_gate,
        "selection": None,
        "final_fit": None,
        "actual_runtime": None,
    }

    if not preflight_gate["passed"]:
        failed = []
        if not preflight_gate["runtime_gate_passed"]:
            failed.append(
                f"estimated runtime {preflight_gate['estimated_full_run_seconds']:.1f}s exceeds {RUNTIME_LIMIT_SECONDS}s"
            )
        if not preflight_gate["memory_gate_passed"]:
            failed.append(
                f"peak RSS {peak_rss if peak_rss is not None else 'unavailable'} bytes exceeds or cannot verify {MEMORY_LIMIT_BYTES} bytes"
            )
        record["status"] = "stopped_preflight_gate_failed"
        record["selection"] = {
            "status": "not_run_preflight_gate_failed",
            "reason": "; ".join(failed),
            "full_search_fit_count": 0,
            "configuration_fold_fits": 0,
            "no_grid_reduction": True,
        }
        record["actual_runtime"] = {
            "total_seconds": time.perf_counter() - started_wall,
            "configuration_fold_fits": 0,
            "setup_seconds": setup_seconds,
            "benchmark_seconds": benchmark_wall_seconds,
            "final_refit_seconds": 0.0,
        }
        _write_records(json_output, markdown_output, record)
        print(
            f"Preflight gate failed; full search not run: {record['selection']['reason']}",
            flush=True,
        )
        print(f"JSON record: {json_output}", flush=True)
        print(f"Markdown record: {markdown_output}", flush=True)
        return record

    print(
        f"Preflight passed: estimated {preflight_gate['estimated_full_run_seconds'] / 60:.2f} min, "
        f"peak RSS {peak_rss / (1024**3):.4f} GiB. Starting all 72 fits.",
        flush=True,
    )
    full_search_started = time.perf_counter()
    grid = build_configuration_grid()
    fit_results = []
    for config_index, config in enumerate(grid, start=1):
        for fold, evaluator in zip(folds, evaluators, strict=True):
            print(
                f"Fit {len(fit_results) + 1:02d}/72: config {config_index:02d}/24 "
                f"factors={config.n_factors}, lr={config.learning_rate}, "
                f"lambda_bias={config.lambda_bias}, lambda_factor={config.lambda_factor}; "
                f"fold={fold.fold_id}",
                flush=True,
            )
            fit_results.append(
                fit_configuration_on_fold(
                    fold,
                    evaluator,
                    config,
                    max_epochs=MAX_EPOCHS,
                    patience=PATIENCE,
                    record_curve=False,
                )
            )
    if len(fit_results) != 72:
        raise RuntimeError(f"Expected exactly 72 configuration/fold fits, got {len(fit_results)}")

    fold_ids = tuple(fold.fold_id for fold in folds)
    summaries = summarize_configurations(fit_results, fold_ids)
    winner = select_configuration(summaries)
    final_epochs = median_best_epoch(winner)
    final_config = winner.config
    search_seconds = time.perf_counter() - full_search_started

    final_fit_started = time.perf_counter()
    final_model = ExplicitMF(final_config).fit(outer_train, epochs=final_epochs)
    final_fit_seconds = time.perf_counter() - final_fit_started
    final_objective = final_model.training_objective()
    final_parameter_bytes = {
        "user_factors": int(final_model.user_factors.nbytes),
        "item_factors": int(final_model.item_factors.nbytes),
        "user_bias": int(final_model.user_bias.nbytes),
        "item_bias": int(final_model.item_bias.nbytes),
    }

    configuration_summaries = [_summary_record(summary) for summary in summaries]
    record["selection"] = {
        "status": "completed",
        "selected_config": _config_record(winner.config),
        "mean_ndcg_at_10": winner.mean_ndcg_at_10,
        "sample_std_ndcg_at_10": winner.sample_std_ndcg_at_10,
        "mean_fold_rmse": winner.mean_rmse,
        "fold_best_epochs": [result.best_epoch for result in winner.fold_results],
        "median_epoch_for_final_fit": final_epochs,
        "fold_metrics": [_fold_metric_record(result) for result in fit_results],
        "configuration_summaries": configuration_summaries,
        "configuration_fold_fit_count": len(fit_results),
        "tie_breaking": record["training_settings"]["configuration_rule"],
    }
    record["final_fit"] = {
        "training_partition": "complete current outer training only",
        "config": _config_record(final_config),
        "epochs_trained": int(final_model.epochs_trained),
        "training_interactions": len(outer_train),
        "training_users": int(outer_train.user_id.nunique()),
        "training_objective": float(final_objective),
        "elapsed_seconds": float(final_fit_seconds),
        "parameter_array_bytes_by_name": final_parameter_bytes,
        "parameter_array_bytes": int(sum(final_parameter_bytes.values())),
        "outer_validation_or_test_scored": False,
    }
    record["status"] = "completed_full_search_and_outer_training_refit"
    record["actual_runtime"] = {
        "total_seconds": time.perf_counter() - started_wall,
        "configuration_fold_fits": len(fit_results),
        "setup_seconds": setup_seconds,
        "benchmark_seconds": benchmark_wall_seconds,
        "grid_search_seconds": search_seconds,
        "final_refit_seconds": final_fit_seconds,
        "actual_within_60_minute_limit": bool(
            time.perf_counter() - started_wall <= RUNTIME_LIMIT_SECONDS
        ),
    }
    _write_records(json_output, markdown_output, record)
    print(
        f"Completed all 72 fits. Selected factors={winner.config.n_factors}, "
        f"lr={winner.config.learning_rate}, lambda_bias={winner.config.lambda_bias}, "
        f"lambda_factor={winner.config.lambda_factor}, final epochs={final_epochs}.",
        flush=True,
    )
    print(f"JSON record: {json_output}", flush=True)
    print(f"Markdown record: {markdown_output}", flush=True)
    return record


def _resolve_output(path: Path) -> Path:
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
        help="MovieLens 100K directory containing u.data and u.item",
    )
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUTPUT)
    parser.add_argument("--markdown-out", type=Path, default=DEFAULT_MARKDOWN_OUTPUT)
    arguments = parser.parse_args()
    data_dir = arguments.data_dir.expanduser().resolve()
    json_output = _resolve_output(arguments.json_out)
    markdown_output = _resolve_output(arguments.markdown_out)
    run(data_dir, json_output, markdown_output)


if __name__ == "__main__":
    main()
