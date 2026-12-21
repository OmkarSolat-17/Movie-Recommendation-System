"""Portable Markdown summaries of evaluated experiment reports."""


def _cell(value):
    """Keep external movie titles from introducing table rows or HTML markup."""
    import html

    return html.escape(str(value)).replace("|", "&#124;").replace("\n", " ").replace("\r", " ")


def _append_model_configurations(lines, report):
    configurations = report.get("model_configurations")
    if not configurations:
        return
    lines.extend(
        [
            "",
            "### Model configurations",
            "",
            "| Model | Configuration |",
            "| --- | --- |",
        ]
    )
    for model, configuration in configurations.items():
        values = ", ".join(f"{_cell(name)}={_cell(value)}" for name, value in configuration.items())
        lines.append(f"| {_cell(model)} | `{values}` |")


def _append_source_metadata(lines, report):
    source = report.get("source")
    if source is None:
        return
    commit = source.get("commit") or "—"
    dirty = source.get("working_tree_dirty")
    dirty_text = "—" if dirty is None else str(dirty).lower()
    lines.extend(
        [
            f"| Git metadata available | {str(source.get('git_available', False)).lower()} |",
            f"| Source commit | {_cell(commit)} |",
            f"| Working tree dirty | {dirty_text} |",
        ]
    )


def _render_selection_markdown(report):
    """Render validation comparisons separately from the one selected test result."""
    config = report["config"]
    selection = report["selection"]
    validation = report["validation_comparisons"]
    test = report["test_results"]
    k = 10
    lines = [
        "# Validation-selected recommendation experiment",
        "",
        "> Validation determines the winner. Test results below belong only to the",
        "> frozen winner and are not used to revise the selection.",
        "",
        "## Partitions",
        "",
        "| Partition | Interactions | Share of all interactions | Users represented |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, summary in report["partitions"].items():
        lines.append(
            f"| {_cell(name)} | {summary['interactions']} | "
            f"{summary['interaction_proportion']:.2%} | {summary['users']} |"
        )
    lines.extend(
        [
            "",
            "## Validation comparison",
            "",
            (
                (
                    "All six default configurations were evaluated on validation using "
                    if len(validation) == 6
                    else f"All {len(validation)} model configurations, including frozen Explicit MF, were evaluated on validation using "
                )
                + "full-catalog ranking and relevance threshold "
                + f"{selection['relevance_threshold']}. Selection used unrounded "
                + f"{_cell(selection['selection_metric'])}."
            ),
            "",
            f"| Model | RMSE | MAE | Precision@{k} | Recall@{k} | NDCG@{k} | Ranking users |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, metrics in validation.items():
        display_name = _cell(name)
        if name == selection["model_kind"]:
            display_name += " **(selected)**"
        cells = []
        for key in ["rmse", "mae", f"precision@{k}", f"recall@{k}", f"ndcg@{k}"]:
            value = metrics.get(key)
            cells.append("—" if value is None else f"{value:.6f}")
        lines.append(
            f"| {display_name} | " + " | ".join(cells) + f" | {metrics['ranking_users']} |"
        )

    _append_model_configurations(lines, report)
    configuration = ", ".join(
        f"{_cell(key)}={_cell(value)}" for key, value in selection["configuration"].items()
    )
    lines.extend(
        [
            "",
            "## Frozen selection",
            "",
            f"- **Model:** {_cell(selection['model_kind'])}",
            (
                f"- **Validation selection score:** {selection['selection_score']:.17g} "
                f"({_cell(selection['selection_metric'])})"
            ),
            f"- **Configuration:** `{configuration}`",
            f"- **Tie-break rule:** {_cell(selection['tie_breaker'])}",
            f"- **Candidate policy:** {_cell(selection['candidate_policy'])}",
            "",
            "## Final test result — selected model only",
            "",
            (
                "The selected configuration was refitted on train + validation before "
                "this single test evaluation. No competing model test scores are reported."
            ),
            "",
            "| Metric | Value |",
            "| --- | ---: |",
        ]
    )
    for label, key in [
        ("Test interactions", "test_interactions"),
        ("Test users", "test_users"),
        ("Ranking users", "ranking_users"),
        ("RMSE", "rmse"),
        ("MAE", "mae"),
        (f"Precision@{k}", f"precision@{k}"),
        (f"Recall@{k}", f"recall@{k}"),
        (f"NDCG@{k}", f"ndcg@{k}"),
    ]:
        value = test.get(key)
        display = "—" if value is None else f"{value:.6f}" if isinstance(value, float) else value
        lines.append(f"| {label} | {display} |")
    if config.get("user_id") is not None:
        lines.extend(
            [
                "",
                f"## Recommendations for user {config['user_id']}",
                "",
                f"Selected model: **{_cell(selection['model_kind'])}**",
                "",
                "| Movie ID | Title |",
                "| ---: | --- |",
            ]
        )
        for movie in test.get("recommendations", []):
            lines.append(f"| {movie['movie_id']} | {_cell(movie['title'])} |")

    lines.extend(["", "## Reproducibility", "", "| Setting | Value |", "| --- | --- |"])
    for key, value in report["split_protocol"].items():
        lines.append(f"| {_cell(key)} | {_cell(value)} |")
    for key, value in config.items():
        lines.append(f"| {_cell(key)} | {_cell(value)} |")
    for name, value in report["environment"].items():
        lines.append(f"| {_cell(name)} | {_cell(value)} |")
    _append_source_metadata(lines, report)
    for name, value in report["data_sha256"].items():
        lines.append(f"| SHA-256 {_cell(name)} | {_cell(value)} |")
    lines.extend(["", "Missing values (—) are not zero. See README for protocol limitations.", ""])
    return "\n".join(lines)


def render_markdown(report):
    """Render existing measurements without rerunning models or inventing scores."""
    if "validation_comparisons" in report:
        return _render_selection_markdown(report)
    config = report["config"]
    k = config["k"]
    lines = [
        "# Recommendation experiment",
        "",
        "> Dataset identity is determined by the input hashes below. Synthetic inputs",
        "> are smoke tests, not evidence of real-world recommendation quality.",
        "",
        (
            f"Split: **{_cell(config['split'])}**; seed: **{config['seed']}**; "
            f"training interactions: **{report['train_interactions']}**; "
            f"held-out interactions: **{report['test_interactions']}**."
        ),
        "",
        f"| Model | RMSE | MAE | Precision@{k} | Recall@{k} | NDCG@{k} | Ranking users |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in report["models"].items():
        cells = []
        for key in ["rmse", "mae", f"precision@{k}", f"recall@{k}", f"ndcg@{k}"]:
            value = metrics.get(key)
            cells.append("—" if value is None else f"{value:.6f}")
        lines.append(f"| {_cell(name)} | " + " | ".join(cells) + f" | {metrics['ranking_users']} |")
    _append_model_configurations(lines, report)
    lines.extend(
        [
            "",
            "Missing values (—) are not zero. Popularity counts have no rating error.",
            "Ranking averages include only users with relevant held-out items; precision",
            "divides by K even when fewer candidates exist. See README for the full protocol.",
        ]
    )
    if config.get("user_id") is not None:
        lines.extend(["", f"## Recommendations for user {config['user_id']}", ""])
        for name, metrics in report["models"].items():
            lines.extend([f"### {_cell(name)}", "", "| Movie ID | Title |", "| ---: | --- |"])
            for movie in metrics.get("recommendations", []):
                lines.append(f"| {movie['movie_id']} | {_cell(movie['title'])} |")
            lines.append("")
    lines.extend(["", "## Reproducibility", "", "| Setting | Value |", "| --- | --- |"])
    for key, value in config.items():
        lines.append(f"| {_cell(key)} | {_cell(value)} |")
    for name, value in report["environment"].items():
        lines.append(f"| {_cell(name)} | {_cell(value)} |")
    _append_source_metadata(lines, report)
    for name, value in report["data_sha256"].items():
        lines.append(f"| SHA-256 {_cell(name)} | {_cell(value)} |")
    lines.extend(
        ["", "Fixed hyperparameters; no quality improvement over baselines is asserted.", ""]
    )
    return "\n".join(lines)
