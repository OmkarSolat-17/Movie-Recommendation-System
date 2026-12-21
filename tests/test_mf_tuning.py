import itertools
import math

import numpy as np
import pandas as pd
import pytest

from movie_recommender.data import InnerChronologicalFold
from movie_recommender.explicit_mf import ExplicitMF, ExplicitMFConfig
from movie_recommender.tuning import (
    ConfigurationSummary,
    FoldTuningResult,
    FullCatalogEvaluator,
    build_configuration_grid,
    checkpoint_is_better,
    configuration_key,
    fit_configuration_on_fold,
    median_best_epoch,
    select_configuration,
    summarize_configurations,
)


def _fold(train_rows, validation_rows, fold_id="fold-test"):
    columns = ["user_id", "movie_id", "rating", "timestamp"]
    return InnerChronologicalFold(
        fold_id=fold_id,
        train_fraction=0.60,
        validation_fraction=0.15,
        train=pd.DataFrame(train_rows, columns=columns),
        validation=pd.DataFrame(validation_rows, columns=columns),
        excluded_interactions=0,
    )


def _dense_reference_ndcg(evaluator, model):
    cohort = evaluator.cohort
    cohort_user_rows = evaluator._map_ids(cohort.user_ids, model.user_index)
    catalog_item_rows = evaluator._map_ids(cohort.catalog_movie_ids, model.item_index)
    n_factors = model.config.n_factors
    user_factors = np.zeros((len(cohort_user_rows), n_factors), dtype=np.float64)
    item_factors = np.zeros((len(catalog_item_rows), n_factors), dtype=np.float64)
    user_bias = np.zeros(len(cohort_user_rows), dtype=np.float64)
    item_bias = np.zeros(len(catalog_item_rows), dtype=np.float64)

    known_users = cohort_user_rows >= 0
    known_items = catalog_item_rows >= 0
    user_factors[known_users] = model.user_factors[cohort_user_rows[known_users]]
    user_bias[known_users] = model.user_bias[cohort_user_rows[known_users]]
    item_factors[known_items] = model.item_factors[catalog_item_rows[known_items]]
    item_bias[known_items] = model.item_bias[catalog_item_rows[known_items]]

    scores = user_factors @ item_factors.T
    scores += model.mean
    scores += user_bias[:, None]
    scores += item_bias[None, :]
    scores[~cohort.candidate_mask] = -np.inf
    ranked_columns = np.argsort(-scores, axis=1, kind="stable")[:, : evaluator.k]
    hits = np.take_along_axis(cohort.relevant_mask, ranked_columns, axis=1)
    discounts = 1.0 / np.log2(np.arange(evaluator.k, dtype=np.float64) + 2.0)
    dcg = hits @ discounts[: hits.shape[1]]
    ideal_lengths = np.minimum(evaluator.k, cohort.relevant_counts)
    idcg = np.fromiter(
        (discounts[:length].sum() for length in ideal_lengths),
        dtype=np.float64,
        count=len(ideal_lengths),
    )
    return float(np.mean(dcg / idcg))


def _dense_reference_rmse(evaluator, model):
    user_rows = evaluator._map_ids(evaluator.validation["user_id"].to_numpy(), model.user_index)
    item_rows = evaluator._map_ids(evaluator.validation["movie_id"].to_numpy(), model.item_index)
    raw_predictions = np.full(len(evaluator.validation), model.mean, dtype=np.float64)
    known_users = user_rows >= 0
    known_items = item_rows >= 0
    raw_predictions[known_users] += model.user_bias[user_rows[known_users]]
    raw_predictions[known_items] += model.item_bias[item_rows[known_items]]
    known_pairs = known_users & known_items
    if known_pairs.any():
        raw_predictions[known_pairs] += np.einsum(
            "ij,ij->i",
            model.user_factors[user_rows[known_pairs]],
            model.item_factors[item_rows[known_pairs]],
        )
    predictions = np.clip(raw_predictions, 1.0, 5.0)
    return float(np.sqrt(np.mean((predictions - evaluator._validation_ratings) ** 2)))


def _assert_no_dense_cohort_masks(cohort):
    dense_shape = (len(cohort.user_ids), len(cohort.catalog_movie_ids))
    assert all(
        not isinstance(value, np.ndarray) or value.shape != dense_shape
        for value in vars(cohort).values()
    )
    assert all(positions.ndim == 1 for positions in cohort.seen_item_positions)
    assert all(positions.ndim == 1 for positions in cohort.relevant_item_positions)


def _assert_overlap_rejected(fold, overlap_count):
    expected = (
        f"Fold {fold.fold_id} has train/validation overlap: {overlap_count} shared "
        "(user_id, movie_id) pair(s)"
    )
    for _ in range(2):
        with pytest.raises(ValueError) as error:
            FullCatalogEvaluator(fold, [10, 20, 30, 40, 50, 60])
        assert str(error.value) == expected


def _result(config, fold_id, epoch, ndcg=0.8, rmse=0.9):
    return FoldTuningResult(
        fold_id=fold_id,
        config=config,
        best_epoch=epoch,
        epochs_run=epoch,
        best_ndcg_at_10=ndcg,
        best_rmse=rmse,
        ranking_users=1,
        total_training_seconds=0.1,
        total_evaluation_seconds=0.1,
        parameter_array_bytes=0,
        parameter_array_bytes_by_name={},
    )


def test_ranking_cohort_uses_relevant_users_with_unseen_full_catalog_candidates():
    fold = _fold(
        train_rows=[(1, 10, 4.0, 1), (1, 20, 3.0, 2), (2, 30, 4.0, 1)],
        validation_rows=[(1, 40, 5.0, 3), (2, 50, 3.0, 2)],
    )

    evaluator = FullCatalogEvaluator(fold, [10, 20, 30, 40, 50, 60])

    assert evaluator.cohort.user_ids == (1,)
    assert evaluator.cohort.candidate_counts.tolist() == [4]
    assert evaluator.cohort.relevant_counts.tolist() == [1]
    assert evaluator.cohort.candidate_mask.tolist() == [[False, False, True, True, True, True]]
    assert evaluator.cohort.relevant_mask.tolist() == [[False, False, False, True, False, False]]


def test_compact_ranking_cohort_preserves_positions_counts_and_lazy_masks():
    fold = _fold(
        train_rows=[(1, 30, 3.0, 1), (2, 10, 3.0, 1), (2, 20, 3.0, 2)],
        validation_rows=[
            (1, 50, 4.0, 2),
            (1, 40, 3.0, 3),
            (2, 40, 5.0, 3),
            (2, 50, 3.0, 4),
            (3, 50, 5.0, 1),
        ],
    )
    evaluator = FullCatalogEvaluator(fold, [10, 20, 30, 40, 50, 60])
    cohort = evaluator.cohort

    assert cohort.user_ids == (1, 2, 3)
    assert cohort.catalog_movie_ids.tolist() == [10, 20, 30, 40, 50, 60]
    assert [positions.tolist() for positions in cohort.seen_item_positions] == [[2], [0, 1], []]
    assert [positions.tolist() for positions in cohort.relevant_item_positions] == [[4], [3], [4]]
    assert cohort.candidate_counts.tolist() == [5, 4, 6]
    assert cohort.relevant_counts.tolist() == [1, 1, 1]

    expected_candidates = np.array(
        [
            [True, True, False, True, True, True],
            [False, False, True, True, True, True],
            [True, True, True, True, True, True],
        ],
        dtype=bool,
    )
    expected_relevant = np.array(
        [
            [False, False, False, False, True, False],
            [False, False, False, True, False, False],
            [False, False, False, False, True, False],
        ],
        dtype=bool,
    )
    candidate_mask = cohort.candidate_mask
    relevant_mask = cohort.relevant_mask
    np.testing.assert_array_equal(candidate_mask, expected_candidates)
    np.testing.assert_array_equal(relevant_mask, expected_relevant)
    assert candidate_mask.dtype == np.bool_
    assert relevant_mask.dtype == np.bool_
    assert cohort.candidate_mask is not candidate_mask
    assert cohort.relevant_mask is not relevant_mask
    _assert_no_dense_cohort_masks(cohort)


def test_evaluation_uses_compact_cohort_and_matches_dense_reference(monkeypatch):
    fold = _fold(
        train_rows=[
            (1, 10, 4.0, 1),
            (1, 20, 3.0, 2),
            (2, 10, 3.0, 1),
            (2, 20, 4.0, 2),
        ],
        validation_rows=[
            (1, 30, 5.0, 3),
            (1, 40, 3.0, 4),
            (2, 40, 5.0, 3),
            (2, 30, 3.0, 4),
            (3, 50, 5.0, 1),
        ],
    )
    evaluator = FullCatalogEvaluator(fold, [10, 20, 30, 40, 50, 60], k=10)
    model = ExplicitMF(ExplicitMFConfig(n_factors=2, epochs=1, seed=42)).fit(fold.train, epochs=1)
    expected_rmse = _dense_reference_rmse(evaluator, model)
    expected_ndcg = _dense_reference_ndcg(evaluator, model)
    cohort = evaluator.cohort
    _assert_no_dense_cohort_masks(cohort)

    def reject_compatibility_mask(self):
        pytest.fail("normal evaluation must not materialize compatibility masks")

    finite_outputs = []
    finite_masks = []
    in_place_negations = []
    original_isfinite = np.isfinite
    original_negative = np.negative

    def record_isfinite(values, *args, **kwargs):
        if kwargs.get("out") is not None:
            finite_outputs.append(kwargs["out"])
            finite_masks.append(kwargs["where"])
        return original_isfinite(values, *args, **kwargs)

    def record_negative(values, *args, **kwargs):
        if kwargs.get("out") is values:
            in_place_negations.append(values)
        return original_negative(values, *args, **kwargs)

    monkeypatch.setattr(type(cohort), "candidate_mask", property(reject_compatibility_mask))
    monkeypatch.setattr(type(cohort), "relevant_mask", property(reject_compatibility_mask))
    monkeypatch.setattr(np, "isfinite", record_isfinite)
    monkeypatch.setattr(np, "negative", record_negative)
    rmse, ndcg = evaluator.evaluate(model)

    assert rmse == expected_rmse
    assert ndcg == expected_ndcg
    assert len(finite_outputs) == len(cohort.user_ids)
    assert all(output is finite_outputs[0] for output in finite_outputs)
    assert all(mask is finite_masks[0] for mask in finite_masks)
    assert len(in_place_negations) == 1
    assert in_place_negations[0].shape == (len(cohort.user_ids), len(cohort.catalog_movie_ids))
    _assert_no_dense_cohort_masks(cohort)


def test_fold_with_no_eligible_ranking_user_fails_clearly():
    fold = _fold(
        train_rows=[(1, 10, 3.0, 1)],
        validation_rows=[(1, 20, 3.0, 2)],
        fold_id="empty-cohort",
    )

    with pytest.raises(ValueError, match="empty-cohort.*no eligible ranking users"):
        FullCatalogEvaluator(fold, [10, 20, 30])


def test_validation_evaluation_uses_clipped_rmse_and_movie_id_tie_breaking():
    fold = _fold(
        train_rows=[(1, 10, 4.0, 1), (1, 20, 3.0, 2)],
        validation_rows=[(1, 40, 5.0, 3)],
    )
    evaluator = FullCatalogEvaluator(fold, [10, 20, 30, 40, 50], k=2)
    model = ExplicitMF(
        ExplicitMFConfig(
            n_factors=1,
            learning_rate=0.005,
            lambda_bias=0.0,
            lambda_factor=0.0,
            epochs=1,
            seed=42,
        )
    ).fit(fold.train, epochs=1)
    model.user_bias[:] = 0.0
    model.item_bias[:] = 0.0
    model.user_factors[:] = 0.0
    model.item_factors[:] = 0.0

    rmse, ndcg = evaluator.evaluate(model)

    assert rmse == pytest.approx(1.5)
    assert ndcg == pytest.approx(1.0 / math.log2(3.0))


def test_stable_full_catalog_ties_keep_lowest_unseen_movie_id_first():
    fold = _fold(
        train_rows=[
            (1, 10, 4.0, 1),
            (2, 20, 4.0, 1),
            (2, 30, 4.0, 2),
            (2, 40, 4.0, 3),
        ],
        validation_rows=[(1, 20, 5.0, 4)],
    )
    evaluator = FullCatalogEvaluator(fold, [10, 20, 30, 40], k=1)
    model = ExplicitMF(ExplicitMFConfig(n_factors=1, epochs=1, seed=42)).fit(fold.train, epochs=1)
    model.user_bias[:] = 0.0
    model.item_bias[:] = 0.0
    model.user_factors[:] = 0.0
    model.item_factors[:] = 0.0

    _, ndcg = evaluator.evaluate(model)

    assert ndcg == 1.0


def test_non_finite_scores_for_seen_items_are_ignored_as_before():
    fold = _fold(
        train_rows=[
            (1, 10, 4.0, 1),
            (2, 20, 4.0, 1),
            (2, 30, 4.0, 2),
            (2, 40, 4.0, 3),
        ],
        validation_rows=[(1, 20, 5.0, 4)],
    )
    evaluator = FullCatalogEvaluator(fold, [10, 20, 30, 40], k=1)
    model = ExplicitMF(ExplicitMFConfig(n_factors=1, epochs=1, seed=42)).fit(fold.train, epochs=1)
    model.user_bias[:] = 0.0
    model.item_bias[:] = 0.0
    model.user_factors[:] = 0.0
    model.item_factors[:] = 0.0
    model.item_bias[model.item_index[10]] = np.inf

    rmse, ndcg = evaluator.evaluate(model)

    assert math.isfinite(rmse)
    assert ndcg == 1.0


def test_relevant_validation_item_must_be_in_the_recommendation_catalog():
    fold = _fold(
        train_rows=[(1, 10, 4.0, 1)],
        validation_rows=[(1, 99, 5.0, 2)],
    )

    with pytest.raises(ValueError, match="relevant validation items absent from the catalog"):
        FullCatalogEvaluator(fold, [10, 20, 30])


def test_evaluator_rejects_relevant_train_validation_overlap():
    fold = _fold(
        train_rows=[(1, 10, 5.0, 1)],
        validation_rows=[(1, 10, 5.0, 2), (1, 20, 4.0, 3)],
    )

    _assert_overlap_rejected(fold, overlap_count=1)


def test_evaluator_rejects_below_threshold_overlap_before_relevance_filtering():
    fold = _fold(
        train_rows=[(1, 10, 5.0, 1)],
        validation_rows=[(1, 10, 2.0, 2), (1, 20, 4.0, 3)],
    )

    _assert_overlap_rejected(fold, overlap_count=1)


def test_evaluator_rejects_overlap_for_user_outside_ranking_cohort():
    fold = _fold(
        train_rows=[(1, 10, 3.0, 1), (2, 30, 3.0, 1)],
        validation_rows=[(1, 20, 5.0, 2), (2, 30, 2.0, 2)],
    )

    _assert_overlap_rejected(fold, overlap_count=1)


def test_evaluator_rejects_all_overlaps_and_reports_deterministic_count():
    fold = _fold(
        train_rows=[(1, 10, 3.0, 1), (1, 20, 5.0, 2), (2, 30, 3.0, 1)],
        validation_rows=[
            (1, 10, 2.0, 3),
            (1, 20, 3.0, 4),
            (2, 30, 3.0, 2),
            (1, 40, 5.0, 5),
        ],
        fold_id="multiple-overlaps",
    )

    _assert_overlap_rejected(fold, overlap_count=3)


def test_minimal_non_overlapping_fold_still_evaluates():
    fold = _fold(
        train_rows=[(1, 10, 3.0, 1)],
        validation_rows=[(1, 20, 4.0, 2)],
    )
    evaluator = FullCatalogEvaluator(fold, [10, 20], k=1)
    model = ExplicitMF(ExplicitMFConfig(n_factors=1, epochs=1, seed=42)).fit(fold.train, epochs=1)

    rmse, ndcg = evaluator.evaluate(model)

    assert evaluator.cohort.user_ids == (1,)
    assert evaluator.cohort.candidate_counts.tolist() == [1]
    assert rmse == pytest.approx(1.0)
    assert ndcg == pytest.approx(1.0)


def test_empty_validation_keeps_the_existing_empty_cohort_failure():
    fold = _fold(train_rows=[(1, 10, 3.0, 1)], validation_rows=[])

    with pytest.raises(ValueError, match="fold-test.*no eligible ranking users"):
        FullCatalogEvaluator(fold, [10, 20])


def test_grid_contains_exact_24_configs_and_wp1_initialization_default():
    grid = build_configuration_grid()
    expected = set(itertools.product((10, 20, 40), (0.002, 0.005), (0.01, 0.05), (0.02, 0.1)))

    assert len(grid) == 24
    assert {
        (config.n_factors, config.learning_rate, config.lambda_bias, config.lambda_factor)
        for config in grid
    } == expected
    assert all(config.seed == 42 for config in grid)
    assert all(config.epochs == 50 for config in grid)
    assert all(config.init_std == 0.01 for config in grid)
    assert [configuration_key(config) for config in grid] == sorted(
        configuration_key(config) for config in grid
    )


def test_checkpoint_comparison_uses_exact_ndcg_ties_then_rmse_and_keeps_earlier_exact_tie():
    assert checkpoint_is_better(0.8, 1.2, None, None)
    assert checkpoint_is_better(0.81, 2.0, 0.8, 1.0)
    assert checkpoint_is_better(0.8, 0.9, 0.8, 1.0)
    assert not checkpoint_is_better(0.79, 0.1, 0.8, 1.0)
    assert not checkpoint_is_better(0.8, 1.0, 0.8, 1.0)


def test_configuration_selection_uses_metric_order_then_factor_count_and_canonical_order():
    grid = build_configuration_grid()

    def summaries_with(overrides=None):
        overrides = overrides or {}
        return [
            ConfigurationSummary(
                config=config,
                fold_results=(),
                mean_ndcg_at_10=overrides.get(configuration_key(config), (0.8, 0.05, 0.9))[0],
                sample_std_ndcg_at_10=overrides.get(configuration_key(config), (0.8, 0.05, 0.9))[1],
                mean_rmse=overrides.get(configuration_key(config), (0.8, 0.05, 0.9))[2],
            )
            for config in grid
        ]

    selected = select_configuration(summaries_with())
    assert selected.config == grid[0]

    config_a, config_b = grid[0], grid[-1]
    selected = select_configuration(summaries_with({configuration_key(config_b): (0.81, 0.5, 2.0)}))
    assert selected.config == config_b

    selected = select_configuration(
        summaries_with(
            {
                configuration_key(config_a): (0.8, 0.04, 0.5),
                configuration_key(config_b): (0.8, 0.01, 1.5),
            }
        )
    )
    assert selected.config == config_b

    config_c = grid[1]
    selected = select_configuration(
        summaries_with(
            {
                configuration_key(config_a): (0.8, 0.01, 0.8),
                configuration_key(config_c): (0.8, 0.01, 0.7),
            }
        )
    )
    assert selected.config == config_c


def test_fold_aggregation_uses_sample_standard_deviation_and_median_epoch():
    grid = build_configuration_grid()
    fold_ids = ("f1", "f2", "f3")
    results = []
    for config in grid:
        for fold_id, epoch, ndcg in zip(fold_ids, (2, 7, 4), (0.7, 0.8, 0.9), strict=True):
            results.append(_result(config, fold_id, epoch, ndcg=ndcg, rmse=1.0))

    summaries = summarize_configurations(results, fold_ids)

    assert len(summaries) == 24
    first = summaries[0]
    assert first.mean_ndcg_at_10 == pytest.approx(0.8)
    assert first.sample_std_ndcg_at_10 == pytest.approx(0.1)
    assert first.mean_rmse == pytest.approx(1.0)
    assert median_best_epoch(first) == 4


def test_fit_configuration_scores_each_epoch_and_obeys_patience_limit():
    fold = _fold(
        train_rows=[(1, 10, 4.0, 1), (1, 20, 3.0, 2)],
        validation_rows=[(1, 40, 5.0, 3)],
    )
    evaluator = FullCatalogEvaluator(fold, [10, 20, 30, 40, 50])
    config = ExplicitMFConfig(n_factors=2, epochs=3, seed=42)

    result = fit_configuration_on_fold(
        fold,
        evaluator,
        config,
        max_epochs=3,
        patience=2,
        record_curve=True,
    )

    assert 1 <= result.best_epoch <= result.epochs_run <= 3
    assert len(result.history) == result.epochs_run
    assert result.ranking_users == 1
    assert result.parameter_array_bytes == sum(result.parameter_array_bytes_by_name.values())
    assert all(point.training_objective is not None for point in result.history)
