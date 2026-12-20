"""Mathematical and deterministic tests for standalone explicit-feedback MF."""

import numpy as np
import pandas as pd
import pytest

from movie_recommender.explicit_mf import ExplicitMF, ExplicitMFConfig


def _ratings():
    return pd.DataFrame(
        [(1, 10, 4.0), (1, 20, 2.0), (2, 10, 3.0)],
        columns=["user_id", "movie_id", "rating"],
    )


def test_config_validates_all_numeric_parameters():
    config = ExplicitMFConfig()
    assert config.n_factors == 20
    assert config.learning_rate == 0.005
    assert config.lambda_bias == 0.01
    assert config.lambda_factor == 0.02
    assert config.epochs == 50
    assert config.seed == 42
    assert config.init_std == 0.01

    invalid = [
        {"n_factors": 0},
        {"n_factors": True},
        {"learning_rate": 0},
        {"learning_rate": np.inf},
        {"learning_rate": 10**1000},
        {"lambda_bias": -0.1},
        {"lambda_factor": np.nan},
        {"epochs": 0},
        {"epochs": False},
        {"seed": -1},
        {"init_std": 0},
    ]
    for values in invalid:
        with pytest.raises(ValueError):
            ExplicitMFConfig(**values)

    with pytest.raises(TypeError, match="ExplicitMFConfig"):
        ExplicitMF({"n_factors": 4})


def test_score_is_raw_prediction_is_clipped_and_cold_fallbacks_are_bias_based():
    model = ExplicitMF(ExplicitMFConfig(n_factors=1, epochs=1)).fit(
        pd.DataFrame(
            [(2, 10, 4.0), (7, 30, 2.0)],
            columns=["user_id", "movie_id", "rating"],
        )
    )
    np.testing.assert_array_equal(model.user_ids, [2, 7])
    np.testing.assert_array_equal(model.item_ids, [10, 30])

    model.user_bias[:] = [0.25, -3.0]
    model.item_bias[:] = [0.5, -0.2]
    model.user_factors[:] = [[2.0], [-1.0]]
    model.item_factors[:] = [[3.0], [0.5]]

    assert model.score(2, 10) == pytest.approx(9.75)
    assert model.predict(2, 10) == 5.0
    assert model.score(7, 30) == pytest.approx(-0.7)
    assert model.predict(7, 30) == 1.0
    assert model.score(2, 999) == pytest.approx(model.mean + model.user_bias[0])
    assert model.score(999, 10) == pytest.approx(model.mean + model.item_bias[0])
    assert model.score(999, 999) == pytest.approx(model.mean)


def test_training_objective_matches_observed_pair_loss_and_parameter_penalties():
    config = ExplicitMFConfig(n_factors=2, lambda_bias=0.3, lambda_factor=0.4, epochs=1)
    model = ExplicitMF(config).fit(_ratings(), epochs=1)
    model.user_bias[:] = [0.2, -0.1]
    model.item_bias[:] = [-0.15, 0.25]
    model.user_factors[:] = [[0.2, -0.1], [0.3, 0.4]]
    model.item_factors[:] = [[0.5, 0.1], [-0.2, 0.6]]

    predictions = np.array(
        [model.score(row.user_id, row.movie_id) for row in _ratings().itertuples()]
    )
    residuals = _ratings().rating.to_numpy() - predictions
    expected = (
        0.5 * np.sum(residuals**2)
        + 0.5 * config.lambda_bias * (np.sum(model.user_bias**2) + np.sum(model.item_bias**2))
        + 0.5
        * config.lambda_factor
        * (np.sum(model.user_factors**2) + np.sum(model.item_factors**2))
    )

    assert model.training_objective() == pytest.approx(expected)
    assert len(model._ratings) == len(_ratings())


def test_one_observed_rating_update_matches_parameterwise_sgd_equations():
    config = ExplicitMFConfig(
        n_factors=2,
        learning_rate=0.05,
        lambda_bias=0.2,
        lambda_factor=0.4,
        epochs=1,
    )
    model = ExplicitMF(config).fit(_ratings(), epochs=1)
    model.user_bias[:] = [0.1, -0.1]
    model.item_bias[:] = [-0.2, 0.3]
    model.user_factors[:] = [[0.2, -0.1], [0.05, 0.1]]
    model.item_factors[:] = [[0.3, 0.4], [-0.2, 0.5]]

    user_row, item_row = 0, 0
    user_bias_old = model.user_bias[user_row]
    item_bias_old = model.item_bias[item_row]
    user_factor_old = model.user_factors[user_row].copy()
    item_factor_old = model.item_factors[item_row].copy()
    error = model._ratings[0] - (
        model.mean + user_bias_old + item_bias_old + np.dot(user_factor_old, item_factor_old)
    )
    rate = config.learning_rate
    expected_user_bias = user_bias_old + rate * (
        error - config.lambda_bias * user_bias_old / model._user_counts[user_row]
    )
    expected_item_bias = item_bias_old + rate * (
        error - config.lambda_bias * item_bias_old / model._item_counts[item_row]
    )
    expected_user_factor = user_factor_old + rate * (
        error * item_factor_old
        - config.lambda_factor * user_factor_old / model._user_counts[user_row]
    )
    expected_item_factor = item_factor_old + rate * (
        error * user_factor_old
        - config.lambda_factor * item_factor_old / model._item_counts[item_row]
    )
    untouched_user_factor = model.user_factors[1].copy()
    untouched_item_factor = model.item_factors[1].copy()

    model._update_observation(0)

    assert model.user_bias[user_row] == pytest.approx(expected_user_bias)
    assert model.item_bias[item_row] == pytest.approx(expected_item_bias)
    np.testing.assert_allclose(model.user_factors[user_row], expected_user_factor)
    np.testing.assert_allclose(model.item_factors[item_row], expected_item_factor)
    np.testing.assert_array_equal(model.user_factors[1], untouched_user_factor)
    np.testing.assert_array_equal(model.item_factors[1], untouched_item_factor)


def test_count_scaled_regularization_has_the_parameterwise_gradient_expectation():
    config = ExplicitMFConfig(n_factors=2, lambda_bias=0.2, lambda_factor=0.4, epochs=1)
    model = ExplicitMF(config).fit(_ratings(), epochs=1)
    n_observations = len(model._ratings)
    user_row, item_row = 0, 0
    user_bias = 0.7
    item_bias = -0.3
    user_factor = np.array([0.2, -0.4])
    item_factor = np.array([0.5, 0.1])

    user_mask = model._user_rows == user_row
    item_mask = model._item_rows == item_row
    expected_user_bias_gradient = -config.lambda_bias * user_bias / n_observations
    expected_item_bias_gradient = -config.lambda_bias * item_bias / n_observations
    expected_user_factor_gradient = -config.lambda_factor * user_factor / n_observations
    expected_item_factor_gradient = -config.lambda_factor * item_factor / n_observations

    mean_user_bias_update = np.mean(
        np.where(user_mask, -config.lambda_bias * user_bias / model._user_counts[user_row], 0.0)
    )
    mean_item_bias_update = np.mean(
        np.where(item_mask, -config.lambda_bias * item_bias / model._item_counts[item_row], 0.0)
    )
    mean_user_factor_update = np.mean(
        np.where(
            user_mask[:, None],
            -config.lambda_factor * user_factor / model._user_counts[user_row],
            0.0,
        ),
        axis=0,
    )
    mean_item_factor_update = np.mean(
        np.where(
            item_mask[:, None],
            -config.lambda_factor * item_factor / model._item_counts[item_row],
            0.0,
        ),
        axis=0,
    )

    assert mean_user_bias_update == pytest.approx(expected_user_bias_gradient)
    assert mean_item_bias_update == pytest.approx(expected_item_bias_gradient)
    np.testing.assert_allclose(mean_user_factor_update, expected_user_factor_gradient)
    np.testing.assert_allclose(mean_item_factor_update, expected_item_factor_gradient)


def test_fit_uses_only_supplied_observations_and_rejects_invalid_training_rows():
    train = pd.DataFrame([(51, 10, 4.0)], columns=["user_id", "movie_id", "rating"])
    model = ExplicitMF(ExplicitMFConfig(n_factors=2, epochs=1)).fit(train)

    assert len(model._ratings) == 1
    assert model._ratings.tolist() == [4.0]
    assert model.training_objective() >= 0
    assert model.score(51, 999) == pytest.approx(model.mean + model.user_bias[0])

    invalid_frames = [
        train.iloc[:0],
        train.drop(columns=["rating"]),
        pd.concat([train, train], ignore_index=True),
        pd.DataFrame([(51, 10, np.nan)], columns=train.columns),
        pd.DataFrame([(51, 10, True)], columns=train.columns),
        pd.DataFrame([(51, 10, 3.0 + 1.0j)], columns=train.columns),
        pd.DataFrame([(51, 10, 0.0)], columns=train.columns),
        pd.DataFrame([(51, 10, 5.1)], columns=train.columns),
    ]
    for invalid in invalid_frames:
        with pytest.raises(ValueError):
            ExplicitMF(ExplicitMFConfig(n_factors=2, epochs=1)).fit(invalid)


def test_initialization_training_and_input_order_are_deterministic():
    config = ExplicitMFConfig(n_factors=4, epochs=4, seed=17)
    train = _ratings()
    first = ExplicitMF(config).fit(train)
    shuffled = ExplicitMF(config).fit(train.sample(frac=1, random_state=23))

    np.testing.assert_array_equal(first.user_factors, shuffled.user_factors)
    np.testing.assert_array_equal(first.item_factors, shuffled.item_factors)
    np.testing.assert_array_equal(first.user_bias, shuffled.user_bias)
    np.testing.assert_array_equal(first.item_bias, shuffled.item_bias)
    assert first.score(1, 10) == shuffled.score(1, 10)
    assert first.epochs_trained == shuffled.epochs_trained == config.epochs


def test_continuing_training_matches_a_single_fit_for_the_same_epoch_count():
    config = ExplicitMFConfig(n_factors=3, epochs=3, seed=8)
    continuous = ExplicitMF(config).fit(_ratings())
    staged = ExplicitMF(config).fit(_ratings(), epochs=1).continue_training(epochs=2)

    np.testing.assert_array_equal(continuous.user_factors, staged.user_factors)
    np.testing.assert_array_equal(continuous.item_factors, staged.item_factors)
    np.testing.assert_array_equal(continuous.user_bias, staged.user_bias)
    np.testing.assert_array_equal(continuous.item_bias, staged.item_bias)
    assert continuous.training_objective() == staged.training_objective()


def test_objective_gradients_match_central_finite_differences():
    config = ExplicitMFConfig(
        n_factors=2,
        lambda_bias=0.23,
        lambda_factor=0.37,
        epochs=1,
        seed=11,
    )
    model = ExplicitMF(config).fit(_ratings(), epochs=1)
    model.user_bias[:] = [0.17, -0.21]
    model.item_bias[:] = [-0.13, 0.29]
    model.user_factors[:] = [[0.2, -0.3], [0.4, 0.1]]
    model.item_factors[:] = [[-0.2, 0.5], [0.3, -0.4]]

    raw_predictions = (
        model.mean
        + model.user_bias[model._user_rows]
        + model.item_bias[model._item_rows]
        + np.einsum(
            "ij,ij->i",
            model.user_factors[model._user_rows],
            model.item_factors[model._item_rows],
        )
    )
    errors = model._ratings - raw_predictions
    analytic_gradients = {
        "user_bias": np.array(
            [
                -errors[model._user_rows == row].sum() + config.lambda_bias * model.user_bias[row]
                for row in range(len(model.user_bias))
            ]
        ),
        "item_bias": np.array(
            [
                -errors[model._item_rows == row].sum() + config.lambda_bias * model.item_bias[row]
                for row in range(len(model.item_bias))
            ]
        ),
        "user_factors": np.vstack(
            [
                -np.einsum(
                    "i,ij->j",
                    errors[model._user_rows == row],
                    model.item_factors[model._item_rows[model._user_rows == row]],
                )
                + config.lambda_factor * model.user_factors[row]
                for row in range(len(model.user_factors))
            ]
        ),
        "item_factors": np.vstack(
            [
                -np.einsum(
                    "i,ij->j",
                    errors[model._item_rows == row],
                    model.user_factors[model._user_rows[model._item_rows == row]],
                )
                + config.lambda_factor * model.item_factors[row]
                for row in range(len(model.item_factors))
            ]
        ),
    }
    parameters = {
        "user_bias": model.user_bias,
        "item_bias": model.item_bias,
        "user_factors": model.user_factors,
        "item_factors": model.item_factors,
    }
    epsilon = 1e-6

    for name, values in parameters.items():
        for index in np.ndindex(values.shape):
            original = values[index]
            values[index] = original + epsilon
            objective_plus = model.training_objective()
            values[index] = original - epsilon
            objective_minus = model.training_objective()
            values[index] = original
            numerical = (objective_plus - objective_minus) / (2 * epsilon)
            assert numerical == pytest.approx(analytic_gradients[name][index], rel=1e-5, abs=1e-6)


def test_training_and_scoring_require_a_fitted_model():
    model = ExplicitMF()
    with pytest.raises(RuntimeError, match="Call fit"):
        model.score(1, 10)
    with pytest.raises(RuntimeError, match="Call fit"):
        model.training_objective()
    with pytest.raises(RuntimeError, match="Call fit"):
        model.continue_training()
