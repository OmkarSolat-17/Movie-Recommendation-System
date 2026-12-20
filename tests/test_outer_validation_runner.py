import json
from pathlib import Path
from runpy import run_path

import pandas as pd

from movie_recommender.models import EXPLICIT_MF_FROZEN_CONFIG, LEGACY_MODEL_KINDS

RUNNER = run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/run_wp4_wp5_outer_validation.py")
)
MODEL_KINDS = RUNNER["MODEL_KINDS"]
_candidate_summary = RUNNER["_candidate_summary"]
_markdown_report = RUNNER["_markdown_report"]


def test_candidate_summary_uses_one_shared_unseen_catalog_cohort():
    train = pd.DataFrame(
        [(1, 10, 3.0, 1), (2, 20, 4.0, 1)],
        columns=["user_id", "movie_id", "rating", "timestamp"],
    )
    validation = pd.DataFrame(
        [(1, 30, 5.0, 2), (2, 40, 3.0, 2), (3, 50, 4.0, 1)],
        columns=train.columns,
    )

    cohort = _candidate_summary(train, validation, [10, 20, 30, 40, 50, 60])

    assert cohort["ranking_users"] == 2
    assert cohort["candidate_count_summary"] == {
        "minimum": 5,
        "median": 5.5,
        "maximum": 6,
    }
    assert cohort["candidate_counts_per_user"] == [
        {"user_id": 1, "candidate_count": 5},
        {"user_id": 3, "candidate_count": 6},
    ]
    assert cohort["relevance_threshold"] == 4
    assert cohort["k"] == 10
    assert len(cohort["candidate_sets_sha256"]) == 64

    shuffled = _candidate_summary(train.iloc[::-1], validation.iloc[::-1], [60, 50, 40, 30, 20, 10])
    assert shuffled["candidate_sets_sha256"] == cohort["candidate_sets_sha256"]
    assert shuffled["candidate_count_summary"] == cohort["candidate_count_summary"]


def test_outer_validation_report_keeps_seven_model_config_and_provenance_distinct():
    explicit_config = {
        "n_factors": EXPLICIT_MF_FROZEN_CONFIG.n_factors,
        "learning_rate": EXPLICIT_MF_FROZEN_CONFIG.learning_rate,
        "lambda_bias": EXPLICIT_MF_FROZEN_CONFIG.lambda_bias,
        "lambda_factor": EXPLICIT_MF_FROZEN_CONFIG.lambda_factor,
        "seed": EXPLICIT_MF_FROZEN_CONFIG.seed,
        "init_std": EXPLICIT_MF_FROZEN_CONFIG.init_std,
        "epochs": EXPLICIT_MF_FROZEN_CONFIG.epochs,
    }
    model_results = {
        kind: {
            "configuration": explicit_config if kind == "explicit_mf" else {"seed": 42},
            "metrics": {
                "rmse": None if kind == "popularity" else 1.0,
                "mae": None if kind == "popularity" else 0.8,
                "precision@10": 0.1,
                "recall@10": 0.2,
                "ndcg@10": 0.3,
                "ranking_users": 2,
            },
        }
        for kind in (*LEGACY_MODEL_KINDS, "explicit_mf")
    }
    record = {
        "source": {"source_commit": "clean-source-commit"},
        "run_started_utc": "2026-12-20T10:00:00+00:00",
        "run_completed_utc": "2026-12-20T10:01:00+00:00",
        "data": {
            "outer_training_interactions": 10,
            "outer_training_users": 3,
            "outer_validation_interactions": 4,
            "outer_validation_users": 3,
            "outer_training_sha256": "train-hash",
            "outer_validation_sha256": "validation-hash",
            "catalog_items": 6,
            "u_item_sha256": "catalog-hash",
        },
        "ranking_cohort": {
            "ranking_users": 2,
            "relevance_threshold": 4,
            "candidate_count_summary": {"minimum": 5, "median": 5.5, "maximum": 6},
            "candidate_counts_per_user": [
                {"user_id": 1, "candidate_count": 5},
                {"user_id": 3, "candidate_count": 6},
            ],
            "candidate_sets_sha256": "candidate-hash",
            "candidate_policy": "full catalog minus seen items",
        },
        "models": model_results,
        "historical_provenance_note": (
            "Execution-time hash eac94ad95a8816195231671daf9393ce621b0cbea0af9cc1308e5b4bb921995c; "
            "committed snapshot hash 17399f4901168f53aea73dbb8c62d1b38f908cc8475f9fd58e2fca19b3b25e16; "
            "exact runner snapshot cannot be recovered."
        ),
    }

    round_tripped = json.loads(json.dumps(record, allow_nan=False))
    markdown = _markdown_report(round_tripped)

    assert len(round_tripped["models"]) == len(MODEL_KINDS) == 7
    assert round_tripped["models"]["explicit_mf"]["configuration"] == explicit_config
    assert round_tripped["ranking_cohort"]["candidate_counts_per_user"] == [
        {"user_id": 1, "candidate_count": 5},
        {"user_id": 3, "candidate_count": 6},
    ]
    assert "separate from the earlier M1.2" in markdown
    assert "no direct" in markdown
    assert "10 / 3" in markdown
    assert "5 / 5.5 / 6" in markdown
    assert "epochs=1" in markdown
    assert "eac94ad95a8816195231671daf9393ce621b0cbea0af9cc1308e5b4bb921995c" in markdown
    assert "17399f4901168f53aea73dbb8c62d1b38f908cc8475f9fd58e2fca19b3b25e16" in markdown
    assert "cannot be recovered" in markdown


def test_controlled_run_writes_json_and_never_converts_synthetic_test_ratings(
    monkeypatch, tmp_path
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rows = [
        (1, 30, "DO_NOT_PARSE_TEST", 3),
        (1, 10, "3", 1),
        (1, 20, "5", 2),
        (2, 60, "DO_NOT_PARSE_TEST", 3),
        (2, 40, "3", 1),
        (2, 50, "4", 2),
        (3, 90, "DO_NOT_PARSE_TEST", 3),
        (3, 70, "3", 1),
        (3, 80, "5", 2),
    ]
    (data_dir / "u.data").write_text(
        "".join(
            f"{user_id}\t{movie_id}\t{rating}\t{timestamp}\n"
            for user_id, movie_id, rating, timestamp in rows
        ),
        encoding="ascii",
    )
    genre_names = [
        "unknown",
        "Action",
        "Adventure",
        "Animation",
        "Children",
        "Comedy",
        "Crime",
        "Documentary",
        "Drama",
        "Fantasy",
        "Film-Noir",
        "Horror",
        "Musical",
        "Mystery",
        "Romance",
        "Sci-Fi",
        "Thriller",
        "War",
        "Western",
    ]
    catalog_rows = []
    for movie_id in (10, 20, 30, 40, 50, 60, 70, 80, 90):
        genre_flags = [int(genre == "Drama") for genre in genre_names]
        catalog_rows.append(
            "|".join(map(str, [movie_id, f"Movie {movie_id}", "", "", "", *genre_flags]))
        )
    (data_dir / "u.item").write_text("\n".join(catalog_rows) + "\n", encoding="latin-1")

    run_globals = RUNNER["run"].__globals__
    monkeypatch.setitem(
        run_globals,
        "_git_metadata",
        lambda: {
            "source_commit": "synthetic-clean-source",
            "working_tree_dirty_at_run": False,
            "source_file_sha256": {},
        },
    )
    json_output = tmp_path / "result.json"
    markdown_output = tmp_path / "result.md"

    record = RUNNER["run"](data_dir, json_output, markdown_output)

    saved = json.loads(json_output.read_text(encoding="utf-8"))
    assert record["status"] == "completed_outer_validation_comparison"
    assert saved["source"]["source_commit"] == "synthetic-clean-source"
    assert set(saved["models"]) == set(MODEL_KINDS)
    assert saved["ranking_cohort"]["ranking_users"] == 3
    assert len(saved["ranking_cohort"]["candidate_counts_per_user"]) == 3
    assert saved["protocol"]["official_test_scores_computed"] is False
    assert (
        saved["data"]["rating_access_policy"]["test_rating_values_converted_or_returned"] is False
    )
    assert all("test_interactions" not in item["metrics"] for item in saved["models"].values())
    assert saved["models"]["explicit_mf"]["configuration"]["epochs"] == 1
    assert saved["models"]["explicit_mf"]["actual_epochs_trained"] == 1
    assert markdown_output.is_file()
    markdown = markdown_output.read_text(encoding="utf-8")
    assert "test rating values were not converted" in markdown
    assert "Batch 1's WP2/WP3 reports and timestamps were preserved unchanged" in markdown
