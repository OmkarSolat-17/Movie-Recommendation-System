import inspect
from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from movie_recommender import selection
from movie_recommender.data import split_train_validation_test


def _partitioned_data(frames):
    ratings, movies = frames
    ratings = ratings.copy()
    ratings.loc[(ratings.user_id == 51) & (ratings.movie_id == 70), "rating"] = 5
    ratings.loc[(ratings.user_id == 800) & (ratings.movie_id == 900), "rating"] = 4
    train, validation, test = split_train_validation_test(ratings)
    return ratings, movies, train, validation, test


def _interaction_keys(frame):
    return set(zip(frame.user_id, frame.movie_id))


def test_selection_compares_train_only_then_refits_frozen_winner_on_train_validation(
    monkeypatch, frames
):
    _, movies, train, validation, test = _partitioned_data(frames)
    fit_calls = []
    evaluation_calls = []
    original_fit = selection.Recommender.fit
    original_evaluate = selection.evaluate

    def track_fit(model, interactions, catalog):
        fit_calls.append(
            (
                model.kind,
                model.factors,
                model.seed,
                model.alpha,
                interactions.copy(),
            )
        )
        return original_fit(model, interactions, catalog)

    def track_evaluate(model, interactions, **kwargs):
        evaluation_calls.append((model.kind, interactions.copy(), kwargs.copy()))
        return original_evaluate(model, interactions, **kwargs)

    monkeypatch.setattr(selection.Recommender, "fit", track_fit)
    monkeypatch.setattr(selection, "evaluate", track_evaluate)

    outcome = selection.train_validate_select_refit(train, validation, movies)

    assert len(fit_calls) == len(selection.MODEL_KINDS) + 1
    assert [call[0] for call in fit_calls[:-1]] == list(selection.MODEL_KINDS)
    for _, factors, seed, alpha, fitted_interactions in fit_calls[:-1]:
        assert (factors, seed, alpha) == (20, 42, 0.7)
        pd.testing.assert_frame_equal(fitted_interactions, train)
        assert _interaction_keys(fitted_interactions).isdisjoint(_interaction_keys(test))
        assert _interaction_keys(fitted_interactions).isdisjoint(_interaction_keys(validation))

    assert len(evaluation_calls) == len(selection.MODEL_KINDS)
    assert [call[0] for call in evaluation_calls] == list(selection.MODEL_KINDS)
    for kind, evaluated_interactions, kwargs in evaluation_calls:
        assert kind in outcome.validation_comparisons
        pd.testing.assert_frame_equal(evaluated_interactions, validation)
        assert kwargs == {
            "k": 10,
            "relevance_threshold": 4,
            "partition": "validation",
        }

    selected_kind, factors, seed, alpha, final_fit = fit_calls[-1]
    frozen = outcome.frozen_selection
    assert selected_kind == frozen.model_kind == outcome.refitted_model.kind
    assert (factors, seed, alpha) == (20, 42, 0.7)
    assert dict(frozen.configuration) == {"factors": 20, "seed": 42, "alpha": 0.7}
    pd.testing.assert_frame_equal(final_fit, pd.concat([train, validation], ignore_index=True))
    assert _interaction_keys(final_fit).isdisjoint(_interaction_keys(test))
    assert len(outcome.validation_comparisons) == 6
    assert all(
        "test_interactions" not in metrics for metrics in outcome.validation_comparisons.values()
    )
    assert all(
        metrics["validation_interactions"] == len(validation)
        for metrics in outcome.validation_comparisons.values()
    )
    assert frozen.selection_metric == "ndcg@10"
    assert frozen.relevance_threshold == 4
    assert frozen.candidate_policy == selection.CANDIDATE_POLICY
    assert frozen.tie_breaker == selection.TIE_BREAKER
    with pytest.raises(FrozenInstanceError):
        frozen.model_kind = "popularity"
    assert "test" not in inspect.signature(selection.train_validate_select_refit).parameters


def test_test_rating_changes_cannot_change_validation_metrics_or_selection(frames):
    ratings, movies, train, validation, test = _partitioned_data(frames)
    changed_ratings = ratings.copy()
    test_keys = _interaction_keys(test)
    test_mask = changed_ratings.apply(
        lambda row: (row.user_id, row.movie_id) in test_keys,
        axis=1,
    )
    changed_ratings.loc[test_mask, "rating"] = 1
    train_after, validation_after, test_after = split_train_validation_test(changed_ratings)

    pd.testing.assert_frame_equal(train_after, train)
    pd.testing.assert_frame_equal(validation_after, validation)
    assert _interaction_keys(test_after) == test_keys
    assert not test_after.rating.equals(test.rating)

    before = selection.train_validate_select_refit(train, validation, movies)
    after = selection.train_validate_select_refit(train_after, validation_after, movies)

    assert before.validation_comparisons == after.validation_comparisons
    assert before.frozen_selection == after.frozen_selection
    assert before.frozen_selection.as_dict() == after.frozen_selection.as_dict()


def test_exact_validation_ndcg_ties_use_lexicographically_smallest_model(monkeypatch, frames):
    _, movies, train, validation, _ = _partitioned_data(frames)
    model_kinds = selection.MODEL_KINDS
    monkeypatch.setattr(selection, "MODEL_KINDS", tuple(reversed(model_kinds)))
    monkeypatch.setattr(
        selection,
        "evaluate",
        lambda model, interactions, **kwargs: {"ndcg@10": 0.5},
    )

    outcome = selection.train_validate_select_refit(train, validation, movies)

    assert outcome.frozen_selection.model_kind == "content"
    assert outcome.frozen_selection.selection_score == 0.5


def test_selection_uses_unrounded_validation_ndcg(monkeypatch, frames):
    _, movies, train, validation, _ = _partitioned_data(frames)
    scores = {kind: 0.1 for kind in selection.MODEL_KINDS}
    scores["content"] = 0.712341
    scores["svd"] = 0.712349
    monkeypatch.setattr(
        selection,
        "evaluate",
        lambda model, interactions, **kwargs: {"ndcg@10": scores[model.kind]},
    )

    outcome = selection.train_validate_select_refit(train, validation, movies)

    assert round(scores["content"], 4) == round(scores["svd"], 4)
    assert outcome.frozen_selection.model_kind == "svd"
    assert outcome.frozen_selection.selection_score == scores["svd"]


def test_explicit_mf_is_an_opt_in_selection_candidate_with_frozen_configuration(
    monkeypatch, frames
):
    _, movies, train, validation, _ = _partitioned_data(frames)
    monkeypatch.setattr(
        selection,
        "evaluate",
        lambda model, interactions, **kwargs: {
            "ndcg@10": 0.9 if model.kind == "explicit_mf" else 0.5
        },
    )

    outcome = selection.train_validate_select_refit(
        train, validation, movies, include_explicit_mf=True
    )

    assert set(outcome.validation_comparisons) == set(selection.ALL_MODEL_KINDS)
    assert outcome.frozen_selection.model_kind == "explicit_mf"
    assert dict(outcome.frozen_selection.configuration) == {
        "n_factors": 10,
        "learning_rate": 0.002,
        "lambda_bias": 0.01,
        "lambda_factor": 0.1,
        "seed": 42,
        "init_std": 0.01,
        "epochs": 1,
    }
    assert outcome.refitted_model.kind == "explicit_mf"
    assert outcome.refitted_model.explicit_mf.epochs_trained == 1


@pytest.mark.parametrize("empty_validation", [False, True])
def test_empty_validation_ranking_cohort_fails_without_fitting(
    monkeypatch, frames, empty_validation
):
    _, movies, train, validation, _ = _partitioned_data(frames)
    if empty_validation:
        validation = validation.iloc[:0].copy()
    else:
        validation = validation.copy()
        validation["rating"] = 3

    def unexpected_fit(*args, **kwargs):
        pytest.fail("Models must not be fitted when validation has no relevant users")

    monkeypatch.setattr(selection.Recommender, "fit", unexpected_fit)
    message = "non-empty validation interactions" if empty_validation else "ranking cohort is empty"
    with pytest.raises(ValueError, match=message):
        selection.train_validate_select_refit(train, validation, movies)
