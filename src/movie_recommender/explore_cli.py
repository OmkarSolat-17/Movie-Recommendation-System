"""Read-only terminal explorer for MovieLens catalog and archived results."""

import argparse
import json
from pathlib import Path

from .data import GENRES, load_movielens_catalog, load_movielens_outer_training
from .models import MODEL_KINDS, Recommender

MODEL_DESCRIPTIONS = (
    {
        "kind": "global_mean",
        "default_for_recommend": False,
        "name": "Global Mean",
        "description": "Uses the training-set global mean as the known-user rating-prediction baseline.",
        "score_basis": "rating prediction",
        "rmse_applies": True,
        "opt_in": False,
        "cold_user_fallback": "training item means",
        "cold_item_fallback": "training global mean",
    },
    {
        "kind": "item_mean",
        "default_for_recommend": False,
        "name": "Item Mean",
        "description": "Uses each movie's mean training rating, with a global-mean fallback.",
        "score_basis": "rating prediction",
        "rmse_applies": True,
        "opt_in": False,
        "cold_user_fallback": "training item means",
        "cold_item_fallback": "training global mean for movies without training ratings",
    },
    {
        "kind": "popularity",
        "default_for_recommend": True,
        "name": "Popularity",
        "description": "Ranks movies by training interaction count; counts are not ratings.",
        "score_basis": "count",
        "rmse_applies": False,
        "opt_in": False,
        "cold_user_fallback": "training item means",
        "cold_item_fallback": "zero training interactions (count score)",
    },
    {
        "kind": "svd",
        "default_for_recommend": False,
        "name": "SVD",
        "description": "Truncated SVD of the zero-filled training matrix; predictions are clipped to [1, 5].",
        "score_basis": "rating prediction",
        "rmse_applies": True,
        "opt_in": False,
        "cold_user_fallback": "training item means",
        "cold_item_fallback": "training global mean for catalog items without training interactions",
    },
    {
        "kind": "content",
        "default_for_recommend": False,
        "name": "Content",
        "description": (
            "Compares rating-weighted genre profiles with TF-IDF genre vectors; "
            "its 1-to-5 scaling is heuristic."
        ),
        "score_basis": "ranking score",
        "rmse_applies": True,
        "opt_in": False,
        "cold_user_fallback": "training item means",
        "cold_item_fallback": "scores the catalog movie's available genre vector",
    },
    {
        "kind": "hybrid",
        "default_for_recommend": False,
        "name": "Hybrid",
        "description": (
            "Blends the existing SVD and content scores (alpha=0.7 by default); "
            "the combined score is not calibrated."
        ),
        "score_basis": "ranking score",
        "rmse_applies": True,
        "opt_in": False,
        "cold_user_fallback": "training item means",
        "cold_item_fallback": "global mean for the SVD component; genre score remains active",
    },
    {
        "kind": "explicit_mf",
        "default_for_recommend": False,
        "name": "Explicit MF",
        "description": (
            "Observed-only biased matrix factorization with the frozen one-epoch "
            "configuration; opt-in in the comparison CLI."
        ),
        "score_basis": "rating prediction",
        "rmse_applies": True,
        "opt_in": True,
        "cold_user_fallback": "global mean plus trained-item biases; no user bias or factors",
        "cold_item_fallback": "global mean plus user bias for a known user",
    },
)

MODEL_DISPLAY_NAMES = {model["kind"]: model["name"] for model in MODEL_DESCRIPTIONS}
LAB_MODEL_ORDER = (
    "popularity",
    "explicit_mf",
    "global_mean",
    "content",
    "svd",
    "hybrid",
    "item_mean",
)
LAB_REPORT_PATH = (
    Path(__file__).resolve().parents[2] / "docs" / "experiments" / "wp4-wp5-outer-validation.json"
)
RECOMMENDATION_NOTE = (
    "Recommendations exclude only items seen in outer training. They can include movies the "
    "user rated in the held-out period; held-out data is not used to filter recommendations."
)

METHOD_SECTIONS = (
    {
        "heading": "Splitting",
        "text": (
            "The default CLI supports a per-user temporal or seeded-random two-way holdout. "
            "Validation-based selection uses a per-user chronological train/validation/test "
            "split, ordered by timestamp and then movie ID. Real-data recommendations "
            "reconstruct that existing outer split from metadata and fit only outer-training "
            "ratings; held-out rating values are not parsed. movie-explore recommend rejects "
            "users absent from outer training, so model cold-user fallbacks are not reached."
        ),
    },
    {
        "heading": "Ranking evaluation",
        "text": (
            "Ranking uses the full catalog minus items seen in the fitting partition. "
            "Ratings of 4 or higher are relevant. Precision@K, Recall@K, and binary "
            "NDCG@K are macro-averaged over users with at least one relevant held-out item."
        ),
    },
    {
        "heading": "Outer validation versus selection",
        "text": (
            "The Lab table is a fixed seven-model outer-validation comparison: it is not "
            "hyperparameter tuning, model selection, or a test result. A separate "
            "validation-selection workflow compares candidates on validation, freezes one "
            "choice, refits that choice on train plus validation, and evaluates that one "
            "model once on held-out test. The explorer does not run that workflow."
        ),
    },
    {
        "heading": "Rating prediction versus ranking",
        "text": (
            "Popularity is an interaction count, not a rating prediction, so RMSE is "
            "unavailable. Other models have rating-error values in the archived report; "
            "content and hybrid scores remain heuristic and are not confidence values."
        ),
    },
)


def _result_count(value):
    """Parse a result count bounded from 1 through 50."""
    try:
        count = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("count must be an integer from 1 to 50") from exc
    if not 1 <= count <= 50:
        raise argparse.ArgumentTypeError("count must be between 1 and 50")
    return count


def _add_shared_options(parser, *, subparser=False):
    default = argparse.SUPPRESS if subparser else None
    json_default = argparse.SUPPRESS if subparser else False
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default,
        help="Directory containing u.item (and u.data for recommendations)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=json_default,
        help="Print the command result as JSON",
    )


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Browse MovieLens catalog metadata and archived evaluation results."
    )
    _add_shared_options(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)

    models_parser = subparsers.add_parser("models", help="Describe the seven model kinds")
    _add_shared_options(models_parser, subparser=True)

    method_parser = subparsers.add_parser("method", help="Explain the evaluation protocol")
    _add_shared_options(method_parser, subparser=True)

    lab_parser = subparsers.add_parser("lab", help="Print the archived outer-validation table")
    _add_shared_options(lab_parser, subparser=True)

    search_parser = subparsers.add_parser("search", help="Search movie titles")
    _add_shared_options(search_parser, subparser=True)
    search_parser.add_argument("text", help="Case-insensitive title text")
    search_parser.add_argument("--limit", type=_result_count, default=10)

    genre_parser = subparsers.add_parser("genre", help="List movies in a genre")
    _add_shared_options(genre_parser, subparser=True)
    genre_parser.add_argument("name", help="Genre name, such as Drama or Sci-Fi")
    genre_parser.add_argument("--limit", type=_result_count, default=10)

    movie_parser = subparsers.add_parser("movie", help="Show one movie's available catalog fields")
    _add_shared_options(movie_parser, subparser=True)
    movie_parser.add_argument("id", type=int, help="MovieLens movie ID")

    recommend_parser = subparsers.add_parser(
        "recommend", help="Recommend unseen movies using outer-training data only"
    )
    _add_shared_options(recommend_parser, subparser=True)
    recommend_parser.add_argument(
        "--user",
        dest="user_id",
        type=int,
        required=True,
        help="MovieLens user ID in outer training",
    )
    recommend_parser.add_argument(
        "--k",
        type=_result_count,
        default=10,
        help="Maximum number of recommendations (default: 10; range: 1 to 50)",
    )
    recommend_parser.add_argument(
        "--model",
        choices=MODEL_KINDS,
        default="popularity",
        help="Ranking model (default: popularity)",
    )

    return parser


def _record(row):
    genres = [part for part in str(row["genres"]).split() if part]
    return {
        "movie_id": int(row["movie_id"]),
        "title": str(row["title"]),
        "genres": genres,
    }


def _load_catalog(args, parser):
    if args.data_dir is None:
        parser.error(f"--data-dir is required for the {args.command} command")
    catalog_path = args.data_dir / "u.item"
    if not catalog_path.is_file():
        parser.error(f"Movie catalog not found: expected {catalog_path}")
    try:
        return load_movielens_catalog(args.data_dir)
    except (OSError, ValueError) as exc:
        parser.error(f"Could not load movie catalog: {exc}")


def _load_lab_payload():
    if not LAB_REPORT_PATH.is_file():
        raise FileNotFoundError(
            "Archived outer-validation report was not found at "
            "docs/experiments/wp4-wp5-outer-validation.json; run movie-explore from a source checkout"
        )
    with LAB_REPORT_PATH.open(encoding="utf-8") as source:
        report = json.load(source)

    protocol = report["protocol"]
    if (
        protocol.get("evaluation_partition") != "outer validation only"
        or protocol.get("fit_partition") != "outer training only"
        or protocol.get("official_test_scores_computed") is not False
        or protocol.get("train_plus_validation_refit_performed") is not False
    ):
        raise ValueError(
            "Archived report does not match the expected fixed outer-validation protocol"
        )

    rows = []
    for kind in LAB_MODEL_ORDER:
        result = report["models"][kind]
        metrics = result["metrics"]
        rows.append(
            {
                "kind": kind,
                "name": MODEL_DISPLAY_NAMES[kind],
                "ndcg@10": metrics["ndcg@10"],
                "precision@10": metrics["precision@10"],
                "recall@10": metrics["recall@10"],
                "rmse": metrics.get("rmse"),
                "mae": metrics.get("mae"),
                "validation_users": metrics["validation_users"],
                "validation_interactions": metrics["validation_interactions"],
                "ranking_users": metrics["ranking_users"],
            }
        )

    ranking_users = rows[0]["ranking_users"]
    if any(row["ranking_users"] != ranking_users for row in rows):
        raise ValueError("Archived model rows do not share one ranking-user cohort")
    validation_users = report["data"]["outer_validation_users"]
    validation_interactions = report["data"]["outer_validation_interactions"]
    if any(row["validation_users"] != validation_users for row in rows):
        raise ValueError("Archived model rows do not share the validation-user cohort")
    if any(row["validation_interactions"] != validation_interactions for row in rows):
        raise ValueError("Archived model rows do not share the validation-interaction cohort")

    return {
        "title": "Fixed outer-validation comparison",
        "source_report": "docs/experiments/wp4-wp5-outer-validation.json",
        "fit_partition": protocol["fit_partition"],
        "evaluation_partition": protocol["evaluation_partition"],
        "comparison_type": protocol["comparison_type"],
        "test_results_included": False,
        "validation_users": validation_users,
        "validation_interactions": validation_interactions,
        "ranking_users": ranking_users,
        "relevance_threshold": protocol["relevance_threshold"],
        "candidate_policy": protocol["candidate_policy"],
        "models": rows,
    }


def _load_archived_training_digest():
    """Read the training-row fingerprint from the fixed archived validation report."""
    with LAB_REPORT_PATH.open(encoding="utf-8") as source:
        report = json.load(source)
    digest = report["data"]["outer_training_sha256"]
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValueError("Archived outer_training_sha256 is not a lowercase SHA-256 digest")
    return digest


def _as_json(payload):
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)


def _format_models(payload):
    lines = ["Recommendation models", ""]
    for model in payload["models"]:
        lines.extend(
            [
                f"{model['name']} ({model['kind']})",
                f"  Description: {model['description']}",
                f"  Score basis: {model['score_basis']}",
                f"  RMSE applies: {'yes' if model['rmse_applies'] else 'no'}",
                f"  Opt-in: {'yes' if model['opt_in'] else 'no'}",
                f"  Default for recommend: {'yes' if model['default_for_recommend'] else 'no'}",
                f"  Cold-user fallback: {model['cold_user_fallback']}",
                f"  Cold-item fallback: {model['cold_item_fallback']}",
                "",
            ]
        )
    return "\n".join(lines).rstrip()


def _format_method(payload):
    lines = [payload["title"], ""]
    for section in payload["sections"]:
        lines.extend([section["heading"], section["text"], ""])
    return "\n".join(lines).rstrip()


def _format_lab(payload):
    lines = [
        payload["title"],
        "This is not model selection and does not contain test results.",
        f"Source: {payload['source_report']}",
        f"Comparison: {payload['comparison_type']}",
        "Test results included: no",
        f"Fit: {payload['fit_partition']} | Evaluation: {payload['evaluation_partition']}",
        f"Validation users: {payload['validation_users']} | Ranking users: {payload['ranking_users']}",
        f"Relevance threshold: rating >= {payload['relevance_threshold']}",
        f"Candidate policy: {payload['candidate_policy']}",
        "",
        (
            "Model\tKind\tNDCG@10\tPrecision@10\tRecall@10\tRMSE\tMAE\t"
            "Validation users\tValidation interactions\tRanking users"
        ),
    ]
    for row in payload["models"]:
        rmse = "n/a" if row["rmse"] is None else repr(row["rmse"])
        mae = "n/a" if row["mae"] is None else repr(row["mae"])
        lines.append(
            f"{row['name']}\t{row['kind']}\t{row['ndcg@10']!r}\t"
            f"{row['precision@10']!r}\t{row['recall@10']!r}\t{rmse}\t{mae}\t"
            f"{row['validation_users']}\t{row['validation_interactions']}\t{row['ranking_users']}"
        )
    return "\n".join(lines)


def _format_movie_rows(rows):
    if not rows:
        return "(no movies found)"
    return "\n".join(
        f"{row['movie_id']}\t{row['title']}\t{', '.join(row['genres']) or '(no genres listed)'}"
        for row in rows
    )


def _format_recommendations(payload):
    heading = (
        f"Recommendations for user {payload['user_id']} using {payload['model']} "
        f"(K={payload['k']}; fit on outer training only)"
    )
    if not payload["recommendations"]:
        results = "(no unseen catalog movies available)"
    else:
        results = f"ID\tTitle\tGenres\n{_format_movie_rows(payload['recommendations'])}"
    return f"{heading}\n{results}\n\nNote: {payload['recommendation_note']}"


def _emit(payload, formatter, as_json):
    print(_as_json(payload) if as_json else formatter(payload))


def main(argv=None):
    """Run the read-only terminal explorer."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "models":
        payload = {
            "title": "Recommendation models",
            "models": [dict(row) for row in MODEL_DESCRIPTIONS],
        }
        _emit(payload, _format_models, args.json)
        return

    if args.command == "method":
        payload = {"title": "Evaluation method", "sections": [dict(row) for row in METHOD_SECTIONS]}
        _emit(payload, _format_method, args.json)
        return

    if args.command == "lab":
        try:
            payload = _load_lab_payload()
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            parser.error(f"Could not read archived outer-validation results: {exc}")
        _emit(payload, _format_lab, args.json)
        return

    movies = _load_catalog(args, parser)

    if args.command == "recommend":
        ratings_path = args.data_dir / "u.data"
        if not ratings_path.is_file():
            parser.error(f"Ratings file not found: expected {ratings_path}")
        try:
            train, training_digest = load_movielens_outer_training(ratings_path)
        except (OSError, TypeError, ValueError) as exc:
            parser.error(f"Could not load outer-training ratings: {exc}")
        try:
            archived_training_digest = _load_archived_training_digest()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Could not read archived outer-training SHA-256: {exc}")
        if training_digest != archived_training_digest:
            parser.error(
                "Outer-training SHA-256 mismatch: archived report expects "
                f"{archived_training_digest}, but {ratings_path} produced {training_digest}"
            )
        if args.user_id not in set(train["user_id"]):
            parser.error(
                f"User ID {args.user_id} has no interactions in outer training; "
                "recommendations require a known training user"
            )
        try:
            model = Recommender(kind=args.model).fit(train, movies)
            movie_ids = model.recommend(args.user_id, args.k)
        except (RuntimeError, TypeError, ValueError) as exc:
            parser.error(f"Could not generate training-only recommendations: {exc}")
        catalog = movies.set_index("movie_id", drop=False)
        recommendations = [_record(catalog.loc[movie_id]) for movie_id in movie_ids]
        payload = {
            "user_id": args.user_id,
            "k": args.k,
            "model": args.model,
            "fit_partition": "outer training only",
            "recommendation_note": RECOMMENDATION_NOTE,
            "recommendations": recommendations,
        }
        _emit(payload, _format_recommendations, args.json)
        return

    if args.command == "search":
        query = args.text.casefold()
        matches = movies.loc[
            movies["title"].astype(str).str.casefold().str.contains(query, regex=False)
        ]
        rows = [_record(row) for _, row in matches.head(args.limit).iterrows()]
        payload = {
            "query": args.text,
            "limit": args.limit,
            "total_matches": len(matches),
            "movies": rows,
        }
        formatter = lambda value: (
            f"Title search: {value['query']!r} ({value['total_matches']} matches; "
            f"showing {len(value['movies'])}; limit {value['limit']})\n"
            "ID\tTitle\tGenres\n" + _format_movie_rows(value["movies"])
        )
        _emit(payload, formatter, args.json)
        return

    if args.command == "genre":
        valid_genres = {genre.casefold(): genre for genre in GENRES}
        canonical_genre = valid_genres.get(args.name.casefold())
        if canonical_genre is None:
            parser.error(f"Unknown genre {args.name!r}. Valid genres: {', '.join(GENRES)}")
        matches = movies.loc[
            movies["genres"].astype(str).map(lambda value: canonical_genre in value.split())
        ]
        rows = [_record(row) for _, row in matches.head(args.limit).iterrows()]
        payload = {
            "genre": canonical_genre,
            "limit": args.limit,
            "total_matches": len(matches),
            "movies": rows,
        }
        formatter = lambda value: (
            f"Genre: {value['genre']} ({value['total_matches']} matches; "
            f"showing {len(value['movies'])}; limit {value['limit']})\n"
            "ID\tTitle\tGenres\n" + _format_movie_rows(value["movies"])
        )
        _emit(payload, formatter, args.json)
        return

    if args.command == "movie":
        matches = movies.loc[movies["movie_id"] == args.id]
        if matches.empty:
            parser.error(f"Unknown movie ID {args.id}")
        payload = {"movie": _record(matches.iloc[0])}
        movie = payload["movie"]
        text = (
            f"Movie ID: {movie['movie_id']}\n"
            f"Title: {movie['title']}\n"
            f"Genres: {', '.join(movie['genres']) or '(no genres listed)'}"
        )
        _emit(payload, lambda _value: text, args.json)
        return

    parser.error(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
