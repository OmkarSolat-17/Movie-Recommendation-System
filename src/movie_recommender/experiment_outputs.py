"""Fail-safe output handling for one-off experiment runners."""

from pathlib import Path


def prepare_experiment_outputs(json_output, markdown_output, repository_root):
    """Resolve output paths and refuse archive paths or existing destinations.

    Historical experiment records live under ``docs/experiments`` and are never
    valid destinations for a new run. Every other existing destination is also
    refused so reruns cannot silently replace a previous report.
    """
    paths = tuple(
        Path(output).expanduser().resolve(strict=False) for output in (json_output, markdown_output)
    )
    if paths[0] == paths[1]:
        raise ValueError("JSON and Markdown outputs must be different paths")

    archive_root = (Path(repository_root).resolve(strict=False) / "docs" / "experiments").resolve(
        strict=False
    )
    for original, resolved in zip((json_output, markdown_output), paths, strict=True):
        if resolved == archive_root or archive_root in resolved.parents:
            raise ValueError(
                "Refusing to write experiment output under docs/experiments; "
                "use a fresh path under ignored artifacts/ instead"
            )
        original_path = Path(original).expanduser()
        if original_path.exists() or original_path.is_symlink() or resolved.exists():
            raise FileExistsError(f"Refusing to overwrite existing experiment output: {resolved}")
    return paths


def write_experiment_outputs(
    json_output, markdown_output, json_text, markdown_text, repository_root
):
    """Create a JSON/Markdown report pair without replacing any existing file."""
    paths = prepare_experiment_outputs(json_output, markdown_output, repository_root)
    for path, text in zip(paths, (json_text, markdown_text), strict=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as output:
            output.write(text)
    return paths
