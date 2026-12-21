"""Reporting preserves observed metrics and safely renders external titles."""

from movie_recommender.reporting import render_markdown


def test_markdown_metrics_missing_values_and_escaping():
    report = {
        "config": {"k": 3, "seed": 42, "split": "temporal", "user_id": 51},
        "train_interactions": 10,
        "test_interactions": 2,
        "environment": {"python": "3.11"},
        "source": {
            "git_available": True,
            "commit": "abc123",
            "working_tree_dirty": False,
        },
        "data_sha256": {"u.data": "abc"},
        "models": {
            "popularity": {
                "precision@3": 0.0,
                "recall@3": None,
                "ndcg@3": None,
                "ranking_users": 0,
                "recommendations": [{"movie_id": 900, "title": "A|B\n<script>"}],
            },
        },
    }
    text = render_markdown(report)
    assert "| popularity | — | — | 0.000000 | — | — | 0 |" in text
    assert "| 900 | A&#124;B &lt;script&gt; |" in text
    assert "SHA-256 u.data | abc" in text
    assert "Source commit | abc123" in text
    assert "Working tree dirty | false" in text
    assert "smoke tests" in text
    assert "<script>" not in text


def test_validation_selection_markdown_separates_all_comparisons_from_one_test_result():
    model_kinds = ["global_mean", "item_mean", "popularity", "svd", "content", "hybrid"]
    validation = {
        name: {
            "validation_interactions": 20,
            "validation_users": 8,
            "rmse": None if name == "popularity" else 0.5,
            "mae": None if name == "popularity" else 0.4,
            "ranking_users": 6,
            "precision@10": 0.2,
            "recall@10": 0.3,
            "ndcg@10": 0.712349123456789,
        }
        for name in model_kinds
    }
    report = {
        "config": {"k": 10, "user_id": 51, "select_on_validation": True},
        "environment": {"python": "3.12"},
        "source": {
            "git_available": False,
            "commit": None,
            "working_tree_dirty": None,
        },
        "data_sha256": {"u.data": "abc123"},
        "split_protocol": {
            "method": "per_user_chronological",
            "validation_fraction_target": 0.15,
            "test_fraction_target": 0.15,
        },
        "partitions": {
            "train": {"interactions": 70, "interaction_proportion": 0.7, "users": 10},
            "validation": {"interactions": 20, "interaction_proportion": 0.2, "users": 8},
            "test": {"interactions": 10, "interaction_proportion": 0.1, "users": 5},
        },
        "validation_comparisons": validation,
        "selection": {
            "model_kind": "svd",
            "configuration": {"factors": 20, "seed": 42, "alpha": 0.7},
            "selection_metric": "ndcg@10",
            "selection_score": 0.712349123456789,
            "relevance_threshold": 4,
            "candidate_policy": "full catalog minus fitted-seen items; static metadata",
            "tie_breaker": "lexicographically smallest model identifier on exact ties",
        },
        "test_results": {
            "test_interactions": 10,
            "test_users": 5,
            "ranking_users": 4,
            "rmse": 0.876543,
            "mae": 0.654321,
            "precision@10": 0.1,
            "recall@10": 0.2,
            "ndcg@10": 0.345678,
            "recommendations": [{"movie_id": 900, "title": "A|B\n<script>"}],
        },
    }

    text = render_markdown(report)
    validation_section, final_test_section = text.split(
        "## Final test result — selected model only", maxsplit=1
    )
    final_test_section = final_test_section.split("## Reproducibility", maxsplit=1)[0]

    assert "## Validation comparison" in validation_section
    assert all(f"| {name}" in validation_section for name in model_kinds)
    assert "svd **(selected)**" in validation_section
    assert f"{report['selection']['selection_score']:.17g}" in validation_section
    assert "Share of all interactions" in validation_section
    assert "| train | 70 | 70.00% | 10 |" in validation_section
    assert "No competing model test scores are reported." in final_test_section
    assert "| RMSE | 0.876543 |" in final_test_section
    assert "global_mean" not in final_test_section
    assert "| 900 | A&#124;B &lt;script&gt; |" in final_test_section
    assert "Git metadata available | false" in text
    assert "Source commit | —" in text
    assert "Working tree dirty | —" in text
    assert "<script>" not in text


def test_explicit_mf_configuration_is_visible_in_comparison_markdown():
    report = {
        "config": {"k": 10, "seed": 42, "split": "temporal"},
        "train_interactions": 70,
        "test_interactions": 30,
        "environment": {"python": "3.13"},
        "data_sha256": {"u.item": "catalog-hash"},
        "models": {
            "explicit_mf": {
                "rmse": 1.0,
                "mae": 0.8,
                "precision@10": 0.1,
                "recall@10": 0.2,
                "ndcg@10": 0.3,
                "ranking_users": 2,
            }
        },
        "model_configurations": {
            "explicit_mf": {
                "n_factors": 10,
                "learning_rate": 0.002,
                "lambda_bias": 0.01,
                "lambda_factor": 0.1,
                "seed": 42,
                "init_std": 0.01,
                "epochs": 1,
            }
        },
    }

    text = render_markdown(report)

    assert "### Model configurations" in text
    assert "n_factors=10" in text
    assert "lambda_factor=0.1" in text
    assert "epochs=1" in text


def test_validation_selection_markdown_shows_missing_test_metrics_as_dashes():
    report = {
        "config": {"user_id": None},
        "partitions": {},
        "validation_comparisons": {},
        "selection": {
            "model_kind": "popularity",
            "configuration": {},
            "selection_metric": "ndcg@10",
            "selection_score": 0.5,
            "relevance_threshold": 4,
            "candidate_policy": "full catalog minus fitted-seen items",
            "tie_breaker": "lexicographically smallest model identifier",
        },
        "test_results": {
            "test_interactions": 10,
            "test_users": 5,
            "ranking_users": 4,
            "precision@10": 0.125,
            "recall@10": 0.25,
            "ndcg@10": 0.5,
        },
        "split_protocol": {},
        "environment": {},
        "data_sha256": {},
    }

    text = render_markdown(report)
    final_test_section = text.split("## Final test result — selected model only", maxsplit=1)[1]
    final_test_section = final_test_section.split("## Reproducibility", maxsplit=1)[0]

    assert "| RMSE | — |" in final_test_section
    assert "| MAE | — |" in final_test_section
    assert "| Precision@10 | 0.125000 |" in final_test_section
    assert "| Recall@10 | 0.250000 |" in final_test_section
    assert "| NDCG@10 | 0.500000 |" in final_test_section
