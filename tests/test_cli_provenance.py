from types import SimpleNamespace

import pytest

from movie_recommender import cli


@pytest.mark.parametrize(
    ("status", "expected_dirty"),
    [("", False), (" M src/movie_recommender/cli.py\n", True)],
)
def test_git_metadata_records_commit_and_dirty_state(monkeypatch, status, expected_dirty):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        output = "abc123def456\n" if command[-1] == "HEAD" else status
        return SimpleNamespace(stdout=output)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    assert cli._git_metadata() == {
        "git_available": True,
        "commit": "abc123def456",
        "working_tree_dirty": expected_dirty,
    }
    assert [call[0] for call in calls] == [
        ["git", "rev-parse", "HEAD"],
        ["git", "status", "--porcelain"],
    ]
    assert all(call[1]["check"] is True for call in calls)
    assert all(call[1]["timeout"] == 2 for call in calls)


@pytest.mark.parametrize(
    "failure",
    [FileNotFoundError("git is unavailable"), cli.subprocess.CalledProcessError(128, "git")],
)
def test_git_metadata_degrades_gracefully_when_unavailable(monkeypatch, failure):
    def fail_run(*args, **kwargs):
        raise failure

    monkeypatch.setattr(cli.subprocess, "run", fail_run)

    assert cli._git_metadata() == {
        "git_available": False,
        "commit": None,
        "working_tree_dirty": None,
    }
