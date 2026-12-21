"""Reproducible comparison CLI; no data downloads or work at import time."""

import argparse
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .data import load_movielens, split_interactions, split_train_validation_test
from .evaluation import evaluate
from .models import EXPLICIT_MF_FROZEN_CONFIG, Recommender
from .reporting import render_markdown
from .selection import EXPLICIT_MODEL_KIND, MODEL_KINDS, SELECTION_K, train_validate_select_refit

MODELS = list(MODEL_KINDS)


def _partition_summary(frame, total_interactions):
    return {
        "interactions": len(frame),
        "interaction_proportion": len(frame) / total_interactions,
        "users": int(frame.user_id.nunique()),
    }


def _config(args, selection_workflow):
    values = vars(args).copy()
    if not selection_workflow:
        values.pop("select_on_validation")
        values.pop("validation_fraction")
    if not values["include_explicit_mf"]:
        values.pop("include_explicit_mf")
    return {key: str(value) if isinstance(value, Path) else value for key, value in values.items()}


def _model_configurations(args, model_kinds):
    configurations = {}
    for kind in model_kinds:
        if kind == EXPLICIT_MODEL_KIND:
            config = EXPLICIT_MF_FROZEN_CONFIG
            configurations[kind] = {
                "n_factors": config.n_factors,
                "learning_rate": config.learning_rate,
                "lambda_bias": config.lambda_bias,
                "lambda_factor": config.lambda_factor,
                "seed": config.seed,
                "init_std": config.init_std,
                "epochs": config.epochs,
            }
        else:
            configurations[kind] = {
                "factors": args.factors,
                "seed": args.seed,
                "alpha": args.alpha,
            }
    return configurations


def _git_metadata():
    """Return optional source revision metadata without requiring Git at runtime."""
    repository_root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return {"git_available": False, "commit": None, "working_tree_dirty": None}
    return {
        "git_available": True,
        "commit": commit or None,
        "working_tree_dirty": bool(status.strip()),
    }


def _experiment_metadata(args, selection_workflow):
    return {
        "config": _config(args, selection_workflow),
        "source": _git_metadata(),
        "environment": {
            "python": platform.python_version(),
            **{name: version(name) for name in ["numpy", "pandas", "scikit-learn"]},
        },
        "data_sha256": {
            name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest()
            for name in ["u.data", "u.item"]
        },
    }


def _add_recommendations(metrics, model, movies, user_id, k):
    if user_id is None:
        return
    titles = movies.set_index("movie_id").title
    metrics["recommendations"] = [
        {"movie_id": mid, "title": titles.loc[mid]} for mid in model.recommend(user_id, k)
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/results.json"))
    parser.add_argument("--markdown", type=Path, help="Also write a shareable Markdown report")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=["temporal", "random"], default="temporal")
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=None,
        help="Holdout target; defaults to 0.2 in two-way mode and 0.15 in selection mode",
    )
    parser.add_argument(
        "--select-on-validation",
        action="store_true",
        help="Opt in to chronological train/validation/test model selection",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.15,
        help="Validation target fraction for --select-on-validation mode",
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--factors", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--relevance-threshold", type=float, default=4)
    parser.add_argument("--user-id", type=int, help="Optional training-only recommendations")
    parser.add_argument(
        "--include-explicit-mf",
        action="store_true",
        help="Include the frozen Explicit MF model in model comparisons (opt-in)",
    )
    args = parser.parse_args(argv)
    selection_workflow = args.select_on_validation
    if args.test_fraction is None:
        args.test_fraction = 0.15 if selection_workflow else 0.2

    if selection_workflow:
        fixed_values = (
            args.split == "temporal",
            args.seed == 42,
            args.k == SELECTION_K,
            args.factors == 20,
            args.alpha == 0.7,
            args.relevance_threshold == 4,
        )
        if not all(fixed_values):
            parser.error(
                "--select-on-validation fixes --split temporal, --seed 42, --k 10, "
                "--factors 20, --alpha 0.7, and --relevance-threshold 4"
            )

    ratings, movies = load_movielens(args.data_dir)
    report = _experiment_metadata(args, selection_workflow)

    if selection_workflow:
        train, validation, test = split_train_validation_test(
            ratings,
            validation_fraction=args.validation_fraction,
            test_fraction=args.test_fraction,
        )
        if args.include_explicit_mf:
            outcome = train_validate_select_refit(
                train, validation, movies, include_explicit_mf=True
            )
            candidate_kinds = (*MODEL_KINDS, EXPLICIT_MODEL_KIND)
        else:
            outcome = train_validate_select_refit(train, validation, movies)
            candidate_kinds = MODEL_KINDS
        test_metrics = evaluate(
            outcome.refitted_model,
            test,
            k=SELECTION_K,
            relevance_threshold=outcome.frozen_selection.relevance_threshold,
            partition="test",
        )
        _add_recommendations(
            test_metrics, outcome.refitted_model, movies, args.user_id, SELECTION_K
        )
        train_validation = pd.concat([train, validation], ignore_index=True)
        report.update(
            {
                "split_protocol": {
                    "method": "per_user_chronological",
                    "tie_breaker": "timestamp ascending, then movie_id ascending",
                    "validation_fraction_target": args.validation_fraction,
                    "test_fraction_target": args.test_fraction,
                },
                "partitions": {
                    "train": _partition_summary(train, len(ratings)),
                    "validation": _partition_summary(validation, len(ratings)),
                    "test": _partition_summary(test, len(ratings)),
                },
                "cold_validation_items": len(set(validation.movie_id) - set(train.movie_id)),
                "cold_test_items": len(set(test.movie_id) - set(train_validation.movie_id)),
                "validation_comparisons": outcome.validation_comparisons,
                "selection": outcome.frozen_selection.as_dict(),
                "test_results": test_metrics,
            }
        )
        if args.include_explicit_mf:
            report["model_configurations"] = _model_configurations(args, candidate_kinds)
    else:
        train, test = split_interactions(ratings, args.test_fraction, args.seed, args.split)
        report.update(
            {
                "train_interactions": len(train),
                "test_interactions": len(test),
                "cold_test_items": len(set(test.movie_id) - set(train.movie_id)),
                "models": {},
            }
        )
        model_kinds = (*MODELS, EXPLICIT_MODEL_KIND) if args.include_explicit_mf else MODELS
        if args.include_explicit_mf:
            report["model_configurations"] = _model_configurations(args, model_kinds)
        for kind in model_kinds:
            model = Recommender(kind, args.factors, args.seed, args.alpha).fit(train, movies)
            metrics = evaluate(model, test, args.k, args.relevance_threshold)
            _add_recommendations(metrics, model, movies, args.user_id, args.k)
            report["models"][kind] = metrics

    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    args.output.write_text(text + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
