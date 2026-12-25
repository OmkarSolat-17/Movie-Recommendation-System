import hashlib
import json
from pathlib import Path

import pytest

from movie_recommender import explore_cli
from movie_recommender.data import (
    GENRES,
    load_movielens_outer_train_validation,
    load_movielens_outer_training,
)
from movie_recommender.explore_cli import LAB_MODEL_ORDER, MODEL_DESCRIPTIONS, main
from movie_recommender.models import MODEL_KINDS


@pytest.fixture
def catalog_dir(tmp_path):
    path = tmp_path / "catalog"
    path.mkdir()
    entries = [
        (10, "Alpha One", {"Action"}),
        (20, "Beta Drama", {"Drama"}),
        (30, "alpha two", {"Action", "Drama"}),
        (40, "Gamma", {"Sci-Fi"}),
    ]
    lines = []
    for movie_id, title, selected_genres in entries:
        flags = [str(int(genre in selected_genres)) for genre in GENRES]
        lines.append("|".join([str(movie_id), title, "", "", "", *flags]))
    (path / "u.item").write_text("\n".join(lines) + "\n", encoding="latin-1")
    return path


def _run(args, capsys):
    main(args)
    return capsys.readouterr()


def _run_error(args, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(args)
    captured = capsys.readouterr()
    assert exc_info.value.code != 0
    return captured


def test_models_json_has_all_kinds_and_popularity_semantics(capsys):
    output = _run(["models", "--json"], capsys)
    payload = json.loads(output.out)

    assert [item["kind"] for item in payload["models"]] == [
        "global_mean",
        "item_mean",
        "popularity",
        "svd",
        "content",
        "hybrid",
        "explicit_mf",
    ]
    assert len(MODEL_DESCRIPTIONS) == 7
    assert [item["kind"] for item in payload["models"]] == list(MODEL_KINDS)
    popularity = next(item for item in payload["models"] if item["kind"] == "popularity")
    assert popularity["score_basis"] == "count"
    assert popularity["rmse_applies"] is False
    assert popularity["opt_in"] is False
    assert popularity["default_for_recommend"] is True
    assert all(
        item["default_for_recommend"] is (item["kind"] == "popularity")
        for item in payload["models"]
    )
    explicit_mf = next(item for item in payload["models"] if item["kind"] == "explicit_mf")
    assert explicit_mf["opt_in"] is True
    assert explicit_mf["cold_user_fallback"] == (
        "global mean plus trained-item biases; no user bias or factors"
    )
    assert explicit_mf["cold_item_fallback"] == "global mean plus user bias for a known user"
    svd = next(item for item in payload["models"] if item["kind"] == "svd")
    assert svd["cold_item_fallback"] == (
        "training global mean for catalog items without training interactions"
    )
    legacy_models = [item for item in payload["models"] if item["kind"] != "explicit_mf"]
    assert all(item["cold_user_fallback"] == "training item means" for item in legacy_models)
    assert {item["kind"]: item["cold_item_fallback"] for item in payload["models"]} == {
        "global_mean": "training global mean",
        "item_mean": "training global mean for movies without training ratings",
        "popularity": "zero training interactions (count score)",
        "svd": "training global mean for catalog items without training interactions",
        "content": "scores the catalog movie's available genre vector",
        "hybrid": "global mean for the SVD component; genre score remains active",
        "explicit_mf": "global mean plus user bias for a known user",
    }


def test_models_text_uses_same_descriptions(capsys):
    output = _run(["--json", "models"], capsys)
    payload = json.loads(output.out)
    text = _run(["models"], capsys).out
    for model in payload["models"]:
        assert model["name"] in text
        assert model["kind"] in text
        assert model["description"] in text
        assert model["score_basis"] in text
        assert f"RMSE applies: {'yes' if model['rmse_applies'] else 'no'}" in text
        assert f"Opt-in: {'yes' if model['opt_in'] else 'no'}" in text
        assert f"Default for recommend: {'yes' if model['default_for_recommend'] else 'no'}" in text
        assert f"Cold-user fallback: {model['cold_user_fallback']}" in text
        assert f"Cold-item fallback: {model['cold_item_fallback']}" in text


def test_recommend_help_shows_popularity_default_and_all_models(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["recommend", "--help"])
    output = capsys.readouterr().out

    assert exc_info.value.code == 0
    assert "default: popularity" in output
    for kind in MODEL_KINDS:
        assert kind in output


def test_method_json_and_text_share_sections(capsys):
    payload = json.loads(_run(["method", "--json"], capsys).out)
    text = _run(["method"], capsys).out

    assert len(payload["sections"]) == 4
    for section in payload["sections"]:
        assert section["heading"] in text
        assert section["text"] in text
    assert "outer-validation" in text
    assert "once on held-out test" in text


def test_lab_values_match_archived_report_at_stored_precision(capsys):
    report_path = (
        Path(__file__).resolve().parents[1] / "docs/experiments/wp4-wp5-outer-validation.json"
    )
    source = json.loads(report_path.read_text(encoding="utf-8"))
    payload = json.loads(_run(["lab", "--json"], capsys).out)
    text = _run(["lab"], capsys).out

    assert payload["ranking_users"] == 905
    assert payload["validation_users"] == 943
    assert payload["validation_users"] == source["data"]["outer_validation_users"]
    assert payload["validation_interactions"] == source["data"]["outer_validation_interactions"]
    assert payload["evaluation_partition"] == "outer validation only"
    assert payload["fit_partition"] == "outer training only"
    assert payload["test_results_included"] is False
    assert [row["kind"] for row in payload["models"]] == list(LAB_MODEL_ORDER)
    for row in payload["models"]:
        source_metrics = source["models"][row["kind"]]["metrics"]
        for metric in (
            "ndcg@10",
            "precision@10",
            "recall@10",
            "ranking_users",
            "validation_users",
            "validation_interactions",
        ):
            assert row[metric] == source_metrics[metric]
            assert repr(row[metric]) in text
        assert row["rmse"] == source_metrics.get("rmse")
        assert ("n/a" if row["rmse"] is None else repr(row["rmse"])) in text
        assert row["mae"] == source_metrics.get("mae")
        assert ("n/a" if row["mae"] is None else repr(row["mae"])) in text
    assert "not model selection" in text
    assert "does not contain test results" in text
    assert "Source: docs/experiments/wp4-wp5-outer-validation.json" in text
    assert "Comparison: " in text
    assert "Test results included: no" in text


def test_search_casefolds_title_and_json_matches_text(catalog_dir, capsys):
    payload = json.loads(
        _run(["search", "ALPHA", "--data-dir", str(catalog_dir), "--json"], capsys).out
    )
    text = _run(["search", "alpha", "--data-dir", str(catalog_dir)], capsys).out

    assert payload["total_matches"] == 2
    assert [movie["movie_id"] for movie in payload["movies"]] == [10, 30]
    assert f"{payload['total_matches']} matches" in text
    assert "limit 10" in text
    for movie in payload["movies"]:
        assert movie["title"] in text
        assert str(movie["movie_id"]) in text
        assert ", ".join(movie["genres"]) in text


def test_genre_is_case_insensitive_and_lists_matching_movies(catalog_dir, capsys):
    payload = json.loads(
        _run(["genre", "sci-fi", "--data-dir", str(catalog_dir), "--json"], capsys).out
    )
    text = _run(["genre", "Sci-Fi", "--data-dir", str(catalog_dir)], capsys).out

    assert payload["genre"] == "Sci-Fi"
    assert [movie["movie_id"] for movie in payload["movies"]] == [40]
    assert f"{payload['total_matches']} matches" in text
    assert "limit 10" in text
    assert "Gamma" in text
    assert "Sci-Fi" in text


def test_unknown_genre_is_clear_and_nonzero(catalog_dir, capsys):
    output = _run_error(["genre", "MadeUp", "--data-dir", str(catalog_dir)], capsys)
    assert "Unknown genre 'MadeUp'" in output.err
    assert "Action" in output.err
    assert "Sci-Fi" in output.err


def test_unknown_movie_id_is_clear_and_nonzero(catalog_dir, capsys):
    output = _run_error(["movie", "999", "--data-dir", str(catalog_dir)], capsys)
    assert "Unknown movie ID 999" in output.err


def test_movie_json_and_text_show_only_available_fields(catalog_dir, capsys):
    payload = json.loads(
        _run(["movie", "10", "--data-dir", str(catalog_dir), "--json"], capsys).out
    )
    text = _run(["movie", "10", "--data-dir", str(catalog_dir)], capsys).out

    assert payload["movie"] == {"movie_id": 10, "title": "Alpha One", "genres": ["Action"]}
    assert "Movie ID: 10" in text
    assert "Title: Alpha One" in text
    assert "Genres: Action" in text
    assert "poster" not in payload["movie"]


def test_data_commands_require_catalog_directory(capsys):
    output = _run_error(["search", "alpha"], capsys)
    assert "--data-dir is required for the search command" in output.err


def test_limit_must_be_between_one_and_fifty(catalog_dir, capsys):
    output = _run_error(
        ["search", "alpha", "--data-dir", str(catalog_dir), "--limit", "51"], capsys
    )
    assert "count must be between 1 and 50" in output.err


def test_models_command_accepts_unused_data_dir(catalog_dir, capsys):
    output = _run(["models", "--data-dir", str(catalog_dir), "--json"], capsys)
    assert len(json.loads(output.out)["models"]) == 7


def _make_training_only_data(path):
    path.mkdir()
    entries = [
        (10, "Unseen Alpha"),
        (20, "Seen Beta"),
        (30, "Unseen Gamma"),
        (40, "Seen Delta"),
        (50, "Unseen Epsilon"),
    ]
    lines = []
    for movie_id, title in entries:
        flags = [str(int(genre == "Action")) for genre in GENRES]
        lines.append("|".join([str(movie_id), title, "", "", "", *flags]))
    (path / "u.item").write_text("\n".join(lines) + "\n", encoding="latin-1")
    # The first two chronological rows are outer training. Held-out ratings are
    # deliberately nonnumeric: the loader must select by metadata before parsing ratings.
    ratings = [
        "101\t20\t2\t1",
        "101\t40\t5\t2",
        "101\t10\tnot-a-validation-rating\t3",
        "101\t30\tnot-a-test-rating\t4",
    ]
    (path / "u.data").write_text("\n".join(ratings) + "\n", encoding="utf-8")
    return path


def test_cli_training_digest_matches_archived_raw_row_fingerprint(tmp_path):
    raw_rows = [
        b"101\t30\t5\t3\n",
        b"101\t10\t2\t1\n",
        b"101\t40\tnot-a-test-rating\t4\n",
        b"101\t20\t3\t2\n",
    ]
    ratings_path = tmp_path / "u.data"
    ratings_path.write_bytes(b"".join(raw_rows))

    _, _, archived_fingerprints = load_movielens_outer_train_validation(ratings_path)
    _, cli_training_digest = load_movielens_outer_training(ratings_path)
    expected_digest = hashlib.sha256(raw_rows[1] + raw_rows[3]).hexdigest()

    assert archived_fingerprints["outer_training_sha256"] == expected_digest
    assert cli_training_digest == expected_digest


def _write_archived_training_digest(tmp_path, monkeypatch, data_dir, digest=None):
    if digest is None:
        _, digest = load_movielens_outer_training(data_dir / "u.data")
    report_path = tmp_path / "outer-validation.json"
    report_path.write_text(
        json.dumps({"data": {"outer_training_sha256": digest}}), encoding="utf-8"
    )
    monkeypatch.setattr(explore_cli, "LAB_REPORT_PATH", report_path)
    return digest


def test_synthetic_recommendation_uses_outer_training_and_excludes_seen(
    tmp_path, capsys, monkeypatch
):
    data_dir = _make_training_only_data(tmp_path / "training")
    _write_archived_training_digest(tmp_path, monkeypatch, data_dir)
    payload = json.loads(
        _run(
            [
                "recommend",
                "--user",
                "101",
                "--data-dir",
                str(data_dir),
                "--model",
                "global_mean",
                "--k",
                "2",
                "--json",
            ],
            capsys,
        ).out
    )
    text = _run(
        [
            "recommend",
            "--user",
            "101",
            "--model",
            "global_mean",
            "--k",
            "2",
            "--data-dir",
            str(data_dir),
        ],
        capsys,
    ).out

    assert payload["fit_partition"] == "outer training only"
    assert payload["recommendation_note"] == explore_cli.RECOMMENDATION_NOTE
    assert payload["k"] == 2
    assert payload["user_id"] == 101
    assert payload["model"] == "global_mean"
    assert all(
        set(movie) == {"movie_id", "title", "genres"} for movie in payload["recommendations"]
    )
    assert [movie["movie_id"] for movie in payload["recommendations"]] == [10, 30]
    assert [movie["title"] for movie in payload["recommendations"]] == [
        "Unseen Alpha",
        "Unseen Gamma",
    ]
    assert all(movie["genres"] == ["Action"] for movie in payload["recommendations"])
    assert "Seen Beta" not in text
    assert "Seen Delta" not in text
    assert "Unseen Alpha" in text
    assert "Unseen Gamma" in text
    assert "K=2" in text
    assert f"Note: {explore_cli.RECOMMENDATION_NOTE}" in text
    assert "held-out period" in text
    assert "not used to filter recommendations" in text
    assert "score" not in text.casefold()
    assert "rating" not in text.casefold()


def test_recommend_defaults_to_popularity(tmp_path, capsys, monkeypatch):
    data_dir = _make_training_only_data(tmp_path / "training")
    _write_archived_training_digest(tmp_path, monkeypatch, data_dir)

    output = _run(
        [
            "recommend",
            "--user",
            "101",
            "--k",
            "2",
            "--data-dir",
            str(data_dir),
            "--json",
        ],
        capsys,
    )
    payload = json.loads(output.out)

    assert payload["model"] == "popularity"
    assert [movie["movie_id"] for movie in payload["recommendations"]] == [10, 30]


def test_recommend_accepts_matching_archived_training_digest(tmp_path, capsys, monkeypatch):
    data_dir = _make_training_only_data(tmp_path / "training")
    digest = _write_archived_training_digest(tmp_path, monkeypatch, data_dir)

    output = _run(
        [
            "recommend",
            "--user",
            "101",
            "--model",
            "global_mean",
            "--k",
            "2",
            "--data-dir",
            str(data_dir),
            "--json",
        ],
        capsys,
    )
    payload = json.loads(output.out)

    assert digest == load_movielens_outer_training(data_dir / "u.data")[1]
    assert payload["fit_partition"] == "outer training only"
    assert payload["model"] == "global_mean"


def test_recommend_rejects_mismatched_archived_training_digest(tmp_path, capsys, monkeypatch):
    data_dir = _make_training_only_data(tmp_path / "training")
    actual_digest = load_movielens_outer_training(data_dir / "u.data")[1]
    wrong_digest = "0" * 64 if actual_digest != "0" * 64 else "1" * 64
    _write_archived_training_digest(tmp_path, monkeypatch, data_dir, wrong_digest)

    output = _run_error(
        [
            "recommend",
            "--user",
            "101",
            "--k",
            "2",
            "--data-dir",
            str(data_dir),
        ],
        capsys,
    )

    assert output.out == ""
    assert "Outer-training SHA-256 mismatch" in output.err
    assert wrong_digest in output.err
    assert actual_digest in output.err


@pytest.mark.parametrize("k", [0, 51])
def test_recommend_rejects_k_outside_bounds(tmp_path, capsys, k):
    data_dir = _make_training_only_data(tmp_path / "training")
    output = _run_error(
        ["recommend", "--user", "101", "--k", str(k), "--data-dir", str(data_dir)],
        capsys,
    )

    assert output.out == ""
    assert "--k: count must be between 1 and 50" in output.err


@pytest.mark.parametrize(("k", "expected_ids"), [(1, [10]), (50, [10, 30, 50])])
def test_recommend_accepts_k_boundaries(tmp_path, capsys, monkeypatch, k, expected_ids):
    data_dir = _make_training_only_data(tmp_path / "training")
    _write_archived_training_digest(tmp_path, monkeypatch, data_dir)
    output = _run(
        [
            "recommend",
            "--user",
            "101",
            "--k",
            str(k),
            "--model",
            "global_mean",
            "--data-dir",
            str(data_dir),
            "--json",
        ],
        capsys,
    )
    payload = json.loads(output.out)

    assert payload["k"] == k
    assert [movie["movie_id"] for movie in payload["recommendations"]] == expected_ids


def test_recommend_requires_user_option(catalog_dir, capsys):
    output = _run_error(["recommend", "--k", "1", "--data-dir", str(catalog_dir)], capsys)
    assert "the following arguments are required: --user" in output.err


def test_recommend_rejects_user_without_outer_training_history(tmp_path, capsys, monkeypatch):
    data_dir = _make_training_only_data(tmp_path / "training")
    _write_archived_training_digest(tmp_path, monkeypatch, data_dir)
    output = _run_error(["recommend", "--user", "999", "--data-dir", str(data_dir)], capsys)
    assert "User ID 999 has no interactions in outer training" in output.err
    assert "known training user" in output.err


def test_recommend_requires_ratings_file(catalog_dir, capsys):
    output = _run_error(["recommend", "--user", "101", "--data-dir", str(catalog_dir)], capsys)
    assert "Ratings file not found" in output.err
    assert "u.data" in output.err


def test_recommend_rejects_unknown_model_kind(catalog_dir, capsys):
    output = _run_error(
        [
            "recommend",
            "--user",
            "101",
            "--model",
            "not-a-model",
            "--data-dir",
            str(catalog_dir),
        ],
        capsys,
    )
    assert "invalid choice" in output.err
    assert "global_mean" in output.err
    assert "explicit_mf" in output.err
