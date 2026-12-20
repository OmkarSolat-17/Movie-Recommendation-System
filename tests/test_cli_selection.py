import json

import pandas as pd
import pytest

from movie_recommender import cli
from movie_recommender.data import split_train_validation_test
from movie_recommender.selection import MODEL_KINDS


def _selection_data(frames):
    ratings, movies = frames
    ratings = ratings.copy()
    ratings.loc[(ratings.user_id == 51) & (ratings.movie_id == 70), "rating"] = 5
    ratings.loc[(ratings.user_id == 800) & (ratings.movie_id == 900), "rating"] = 4
    return ratings, movies


def _keys(frame):
    return set(zip(frame.user_id, frame.movie_id))


def test_opt_in_cli_selects_before_one_test_evaluation_and_separates_reports(
    monkeypatch, tmp_path, frames, capsys
):
    ratings, movies = _selection_data(frames)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "u.data").write_text("fixture ratings hash input", encoding="utf-8")
    (data_dir / "u.item").write_text("fixture catalog hash input", encoding="utf-8")
    monkeypatch.setattr(cli, "load_movielens", lambda _: (ratings.copy(), movies.copy()))

    train, validation, test = split_train_validation_test(ratings)
    events = []
    evaluation_calls = []
    original_selection = cli.train_validate_select_refit
    original_evaluate = cli.evaluate
    captured = {}

    def selection_spy(train_part, validation_part, catalog):
        events.append("selection-start")
        captured["train"] = train_part.copy()
        captured["validation"] = validation_part.copy()
        outcome = original_selection(train_part, validation_part, catalog)
        captured["outcome"] = outcome
        events.append("selection-and-refit-complete")
        return outcome

    def test_evaluation_spy(model, interactions, **kwargs):
        assert events == ["selection-start", "selection-and-refit-complete"]
        assert model is captured["outcome"].refitted_model
        assert kwargs == {"k": 10, "relevance_threshold": 4, "partition": "test"}
        evaluation_calls.append((model, interactions.copy()))
        final_fit_keys = {
            (user_id, movie_id) for user_id, item_ids in model.seen.items() for movie_id in item_ids
        }
        expected_fit_keys = _keys(pd.concat([train, validation], ignore_index=True))
        assert final_fit_keys == expected_fit_keys
        assert final_fit_keys.isdisjoint(_keys(test))
        pd.testing.assert_frame_equal(interactions, test)
        return original_evaluate(model, interactions, **kwargs)

    monkeypatch.setattr(cli, "train_validate_select_refit", selection_spy)
    monkeypatch.setattr(cli, "evaluate", test_evaluation_spy)

    output = tmp_path / "results.json"
    markdown = tmp_path / "results.md"
    cli.main(
        [
            "--data-dir",
            str(data_dir),
            "--output",
            str(output),
            "--markdown",
            str(markdown),
            "--select-on-validation",
        ]
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert len(evaluation_calls) == 1
    assert events == ["selection-start", "selection-and-refit-complete"]
    assert set(report["validation_comparisons"]) == set(MODEL_KINDS)
    assert all(
        "test_interactions" not in metrics for metrics in report["validation_comparisons"].values()
    )
    assert report["selection"] == captured["outcome"].frozen_selection.as_dict()
    assert report["test_results"]["test_interactions"] == len(test)
    assert "models" not in report

    expected_partitions = {"train": train, "validation": validation, "test": test}
    for name, frame in expected_partitions.items():
        summary = report["partitions"][name]
        assert summary["interactions"] == len(frame)
        assert summary["interaction_proportion"] == len(frame) / len(ratings)
        assert summary["users"] == frame.user_id.nunique()
    assert report["config"]["test_fraction"] == 0.15
    assert report["config"]["validation_fraction"] == 0.15
    assert report["config"]["select_on_validation"] is True

    text = markdown.read_text(encoding="utf-8")
    assert "## Validation comparison" in text
    assert "## Final test result — selected model only" in text
    assert "No competing model test scores are reported." in text
    assert "NDCG@10" in text
    capsys.readouterr()


def test_two_way_cli_includes_frozen_explicit_mf_only_when_requested(
    monkeypatch, tmp_path, frames, capsys
):
    ratings, movies = frames
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "u.data").write_text("synthetic hash input", encoding="utf-8")
    (data_dir / "u.item").write_text("synthetic catalog hash input", encoding="utf-8")
    monkeypatch.setattr(cli, "load_movielens", lambda _: (ratings.copy(), movies.copy()))
    output = tmp_path / "results.json"
    markdown = tmp_path / "results.md"

    cli.main(
        [
            "--data-dir",
            str(data_dir),
            "--output",
            str(output),
            "--markdown",
            str(markdown),
            "--include-explicit-mf",
        ]
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    expected_kinds = {*cli.MODELS, "explicit_mf"}
    assert set(report["models"]) == expected_kinds
    assert report["config"]["include_explicit_mf"] is True
    assert report["model_configurations"]["explicit_mf"] == {
        "n_factors": 10,
        "learning_rate": 0.002,
        "lambda_bias": 0.01,
        "lambda_factor": 0.1,
        "seed": 42,
        "init_std": 0.01,
        "epochs": 1,
    }
    assert "explicit_mf" in markdown.read_text(encoding="utf-8")
    capsys.readouterr()


def test_validation_selection_cli_can_include_explicit_mf_and_records_its_config(
    monkeypatch, tmp_path, frames, capsys
):
    ratings, movies = _selection_data(frames)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "u.data").write_text("synthetic hash input", encoding="utf-8")
    (data_dir / "u.item").write_text("synthetic catalog hash input", encoding="utf-8")
    monkeypatch.setattr(cli, "load_movielens", lambda _: (ratings.copy(), movies.copy()))
    output = tmp_path / "selection.json"
    markdown = tmp_path / "selection.md"

    cli.main(
        [
            "--data-dir",
            str(data_dir),
            "--output",
            str(output),
            "--markdown",
            str(markdown),
            "--select-on-validation",
            "--include-explicit-mf",
        ]
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert set(report["validation_comparisons"]) == {*cli.MODELS, "explicit_mf"}
    assert report["model_configurations"]["explicit_mf"]["epochs"] == 1
    assert report["model_configurations"]["explicit_mf"]["n_factors"] == 10
    assert "All 7 model configurations" in markdown.read_text(encoding="utf-8")
    capsys.readouterr()


def test_selection_cli_rejects_nondefault_model_configuration(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                "--data-dir",
                str(tmp_path),
                "--select-on-validation",
                "--factors",
                "25",
            ]
        )

    assert error.value.code == 2
    assert "--factors 20" in capsys.readouterr().err
