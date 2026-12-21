from pathlib import Path
from runpy import run_path

import pytest

from movie_recommender.experiment_outputs import (
    prepare_experiment_outputs,
    write_experiment_outputs,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
WP2_RUNNER = run_path(str(REPOSITORY_ROOT / "scripts/run_wp2_wp3.py"))
WP4_RUNNER = run_path(str(REPOSITORY_ROOT / "scripts/run_wp4_wp5_outer_validation.py"))


@pytest.mark.parametrize(
    ("runner", "json_name", "markdown_name"),
    [
        (
            WP2_RUNNER,
            "wp2-wp3-movielens100k.json",
            "wp2-wp3-movielens100k.md",
        ),
        (
            WP4_RUNNER,
            "wp4-wp5-outer-validation.json",
            "wp4-wp5-outer-validation.md",
        ),
    ],
)
def test_runner_defaults_are_ignored_artifacts(runner, json_name, markdown_name):
    root = runner["REPOSITORY_ROOT"]
    defaults = (
        runner.get("DEFAULT_JSON_OUTPUT", runner.get("DEFAULT_JSON")),
        runner.get("DEFAULT_MARKDOWN_OUTPUT", runner.get("DEFAULT_MARKDOWN")),
    )
    resolved = tuple((root / path).resolve() for path in defaults)

    assert resolved[0] == (root / "artifacts/experiments" / json_name).resolve()
    assert resolved[1] == (root / "artifacts/experiments" / markdown_name).resolve()
    ignore_rules = (root / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "artifacts/" in ignore_rules


def test_output_pair_rejects_identical_destinations(tmp_path):
    same_output = tmp_path / "one-report.txt"

    with pytest.raises(ValueError, match="different paths"):
        prepare_experiment_outputs(same_output, same_output, REPOSITORY_ROOT)

    assert not same_output.exists()


def test_normalized_path_cannot_escape_into_historical_archive(tmp_path):
    repository_root = tmp_path / "synthetic-repository"
    archive_output = repository_root / "docs/experiments/../experiments/report.json"
    other_output = tmp_path / "report.md"

    with pytest.raises(ValueError, match="docs/experiments"):
        prepare_experiment_outputs(archive_output, other_output, repository_root)

    assert not archive_output.exists()
    assert not other_output.exists()


@pytest.mark.parametrize("runner", [WP2_RUNNER, WP4_RUNNER])
def test_runners_refuse_archive_destinations_before_work(runner, tmp_path):
    archive = runner["REPOSITORY_ROOT"] / "docs/experiments"
    json_output = archive / "new-synthetic-report.json"
    markdown_output = tmp_path / "report.md"

    with pytest.raises(ValueError, match="docs/experiments"):
        runner["run"](tmp_path / "no-data-access", json_output, markdown_output)

    assert not json_output.exists()
    assert not markdown_output.exists()


@pytest.mark.parametrize("runner", [WP2_RUNNER, WP4_RUNNER])
@pytest.mark.parametrize("existing_side", ["json", "markdown"])
def test_runners_refuse_existing_outputs_before_preflight_or_data_loading(
    runner, existing_side, tmp_path
):
    json_output = tmp_path / "existing.json"
    markdown_output = tmp_path / "existing.md"
    existing_output = json_output if existing_side == "json" else markdown_output
    new_output = markdown_output if existing_side == "json" else json_output
    original = b"preserve existing synthetic report\n"
    existing_output.write_bytes(original)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        runner["run"](tmp_path / "no-data-access", json_output, markdown_output)

    assert existing_output.read_bytes() == original
    assert not new_output.exists()


@pytest.mark.parametrize("existing_side", ["json", "markdown"])
def test_report_pair_writer_checks_both_destinations_before_writing(existing_side, tmp_path):
    json_output = tmp_path / "already-there.json"
    markdown_output = tmp_path / "already-there.md"
    existing_output = json_output if existing_side == "json" else markdown_output
    new_output = markdown_output if existing_side == "json" else json_output
    original = b"old report stays byte-for-byte unchanged"
    existing_output.write_bytes(original)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        write_experiment_outputs(
            json_output,
            markdown_output,
            '{"run": "new"}\n',
            "# New run\n",
            REPOSITORY_ROOT,
        )

    assert existing_output.read_bytes() == original
    assert not new_output.exists()


def test_failed_wp2_preflight_record_cannot_replace_existing_outputs(tmp_path):
    json_output = tmp_path / "previous-run.json"
    markdown_output = tmp_path / "previous-run.md"
    previous_json = b"previous JSON record\n"
    previous_markdown = b"previous Markdown record\n"
    json_output.write_bytes(previous_json)
    markdown_output.write_bytes(previous_markdown)
    failed_preflight_record = {
        "source": {"source_commit": "synthetic", "working_tree_dirty_at_run": True},
        "data": {
            "dataset": "synthetic",
            "outer_training_interactions": 0,
            "outer_training_users": 0,
            "outer_training_unique_items": 0,
            "outer_training_sha256": "synthetic",
            "u_data_sha256": "synthetic",
            "u_item_sha256": "synthetic",
            "catalog_ids_sha256": "synthetic",
        },
        "folds": [],
        "benchmark": {"fold_id": "synthetic", "factor_runs": []},
        "preflight_gate": {
            "peak_process_rss_bytes": None,
            "estimated_full_run_seconds": 0.0,
            "runtime_gate_passed": False,
            "memory_gate_passed": False,
            "passed": False,
        },
        "run_started_utc": "synthetic",
        "status": "stopped_preflight_gate_failed",
        "grid": {"configurations": []},
        "selection": {"status": "not_run_preflight_gate_failed", "reason": "synthetic gate"},
        "execution": {"command": "synthetic preflight"},
    }

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        WP2_RUNNER["_write_records"](json_output, markdown_output, failed_preflight_record)

    assert json_output.read_bytes() == previous_json
    assert markdown_output.read_bytes() == previous_markdown


def test_report_pair_writer_creates_new_outputs_without_replacement(tmp_path):
    json_output = tmp_path / "nested" / "result.json"
    markdown_output = tmp_path / "nested" / "result.md"

    paths = write_experiment_outputs(
        json_output,
        markdown_output,
        '{"run": "synthetic"}\n',
        "# Synthetic report\n",
        REPOSITORY_ROOT,
    )

    assert paths == (json_output.resolve(), markdown_output.resolve())
    assert json_output.read_text(encoding="utf-8") == '{"run": "synthetic"}\n'
    assert markdown_output.read_text(encoding="utf-8") == "# Synthetic report\n"

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        write_experiment_outputs(
            json_output,
            markdown_output,
            "replacement",
            "replacement",
            REPOSITORY_ROOT,
        )
