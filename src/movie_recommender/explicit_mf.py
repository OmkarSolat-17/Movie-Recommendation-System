"""Observed-only biased explicit-feedback matrix factorization with SGD."""

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd


def _positive_integer(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _nonnegative_integer(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def _finite_real(name, value, *, allow_zero):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result) or result < 0 or (result == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return result


@dataclass(frozen=True)
class ExplicitMFConfig:
    """Validated SGD settings for biased explicit-feedback factorization."""

    n_factors: int = 20
    learning_rate: float = 0.005
    lambda_bias: float = 0.01
    lambda_factor: float = 0.02
    epochs: int = 50
    seed: int = 42
    init_std: float = 0.01

    def __post_init__(self):
        object.__setattr__(self, "n_factors", _positive_integer("n_factors", self.n_factors))
        object.__setattr__(self, "epochs", _positive_integer("epochs", self.epochs))
        object.__setattr__(self, "seed", _nonnegative_integer("seed", self.seed))
        object.__setattr__(
            self,
            "learning_rate",
            _finite_real("learning_rate", self.learning_rate, allow_zero=False),
        )
        object.__setattr__(
            self, "lambda_bias", _finite_real("lambda_bias", self.lambda_bias, allow_zero=True)
        )
        object.__setattr__(
            self,
            "lambda_factor",
            _finite_real("lambda_factor", self.lambda_factor, allow_zero=True),
        )
        object.__setattr__(
            self, "init_std", _finite_real("init_std", self.init_std, allow_zero=False)
        )


class ExplicitMF:
    """Biased matrix factorization trained only on observed rating pairs.

    The parameter-wise objective is

    ``0.5 * sum(e_ui**2) + 0.5 * lambda_bias * sum(bias**2)``
    ``+ 0.5 * lambda_factor * sum(factor**2)``

    where the data sum contains only the supplied training interactions. One
    uniformly sampled observed pair is used per SGD step. Its active-parameter
    regularization terms are divided by the corresponding training interaction
    counts, making the expected update an unbiased stochastic gradient step for
    the objective divided by the number of observed pairs.

    ``score`` returns the raw estimate for ranking; ``predict`` clips that value
    to the 1-to-5 rating scale. The class is intentionally standalone and does not
    modify the existing six-model ``Recommender`` interface.
    """

    def __init__(self, config=None):
        if config is None:
            config = ExplicitMFConfig()
        if not isinstance(config, ExplicitMFConfig):
            raise TypeError("config must be an ExplicitMFConfig")
        self.config = config
        self._is_fitted = False
        self.epochs_trained = 0

    def fit(self, train, *, epochs=None):
        """Initialize from observed rows, then train for ``epochs`` SGD epochs.

        Each epoch draws ``len(train)`` observed rows uniformly with replacement.
        Passing ``epochs`` allows a future tuning harness to inspect checkpoints
        between calls to :meth:`continue_training`; it does not change the stored
        configuration.
        """
        n_epochs = self.config.epochs if epochs is None else _positive_integer("epochs", epochs)
        self._prepare_training_data(train)
        self._rng = np.random.default_rng(self.config.seed)
        self.user_factors = self._rng.normal(
            0.0, self.config.init_std, size=(len(self.user_ids), self.config.n_factors)
        )
        self.item_factors = self._rng.normal(
            0.0, self.config.init_std, size=(len(self.item_ids), self.config.n_factors)
        )
        self.user_bias = np.zeros(len(self.user_ids), dtype=np.float64)
        self.item_bias = np.zeros(len(self.item_ids), dtype=np.float64)
        self.epochs_trained = 0
        self._is_fitted = True
        return self.continue_training(n_epochs)

    def continue_training(self, epochs=1):
        """Continue the initialized model for a positive number of SGD epochs."""
        if not self._is_fitted:
            raise RuntimeError("Call fit before continuing training")
        n_epochs = _positive_integer("epochs", epochs)
        for _ in range(n_epochs):
            self._train_epoch()
        return self

    def _prepare_training_data(self, train):
        if not isinstance(train, pd.DataFrame):
            raise TypeError("train must be a pandas DataFrame")
        required = ("user_id", "movie_id", "rating")
        missing = [column for column in required if column not in train.columns]
        if missing:
            raise ValueError(f"train is missing required columns: {', '.join(missing)}")
        if train.empty:
            raise ValueError("Training ratings must not be empty")

        data = train.loc[:, required].copy()
        if data.isna().any().any():
            raise ValueError("Training user IDs, movie IDs, and ratings must not be missing")
        if data.duplicated(["user_id", "movie_id"]).any():
            raise ValueError("Training data must contain at most one rating per user/movie pair")
        try:
            data.sort_values(["user_id", "movie_id"], kind="mergesort", inplace=True)
            user_ids = sorted(data["user_id"].unique())
            item_ids = sorted(data["movie_id"].unique())
        except (TypeError, ValueError) as exc:
            raise ValueError("Training user and movie IDs must be consistently sortable") from exc

        if any(isinstance(value, (bool, np.bool_)) for value in data["rating"].array):
            raise ValueError("Training ratings must be real numeric values between 1 and 5")
        try:
            numeric_ratings = pd.to_numeric(data["rating"], errors="raise")
            if pd.api.types.is_complex_dtype(numeric_ratings.dtype):
                raise ValueError("Training ratings must be real numeric values")
            rating_values = numeric_ratings.to_numpy(dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "Training ratings must be finite numeric values between 1 and 5"
            ) from exc
        if (
            not np.isfinite(rating_values).all()
            or not ((rating_values >= 1) & (rating_values <= 5)).all()
        ):
            raise ValueError("Training ratings must be finite and between 1 and 5")

        self.user_ids = np.asarray(user_ids)
        self.item_ids = np.asarray(item_ids)
        self.user_index = {user_id: index for index, user_id in enumerate(user_ids)}
        self.item_index = {item_id: index for index, item_id in enumerate(item_ids)}
        self._user_rows = np.fromiter(
            (self.user_index[user_id] for user_id in data["user_id"]),
            dtype=np.int64,
            count=len(data),
        )
        self._item_rows = np.fromiter(
            (self.item_index[item_id] for item_id in data["movie_id"]),
            dtype=np.int64,
            count=len(data),
        )
        self._ratings = rating_values
        self._user_counts = np.bincount(self._user_rows, minlength=len(self.user_ids))
        self._item_counts = np.bincount(self._item_rows, minlength=len(self.item_ids))
        self.mean = float(np.mean(self._ratings))

    def _train_epoch(self):
        n_observations = len(self._ratings)
        sampled_rows = self._rng.integers(0, n_observations, size=n_observations)
        for row in sampled_rows:
            self._update_observation(int(row))
        self.epochs_trained += 1

    def _update_observation(self, row):
        """Apply one count-normalized SGD step for an observed training pair."""
        user_row = self._user_rows[row]
        item_row = self._item_rows[row]
        user_factor_old = self.user_factors[user_row].copy()
        item_factor_old = self.item_factors[item_row].copy()
        user_bias_old = self.user_bias[user_row]
        item_bias_old = self.item_bias[item_row]
        error = self._ratings[row] - (
            self.mean
            + user_bias_old
            + item_bias_old
            + float(np.dot(user_factor_old, item_factor_old))
        )
        rate = self.config.learning_rate
        bias_regularization = self.config.lambda_bias
        factor_regularization = self.config.lambda_factor

        self.user_bias[user_row] = user_bias_old + rate * (
            error - bias_regularization * user_bias_old / self._user_counts[user_row]
        )
        self.item_bias[item_row] = item_bias_old + rate * (
            error - bias_regularization * item_bias_old / self._item_counts[item_row]
        )
        self.user_factors[user_row] = user_factor_old + rate * (
            error * item_factor_old
            - factor_regularization * user_factor_old / self._user_counts[user_row]
        )
        self.item_factors[item_row] = item_factor_old + rate * (
            error * user_factor_old
            - factor_regularization * item_factor_old / self._item_counts[item_row]
        )

    def score(self, user_id, movie_id):
        """Return an unclipped raw rating estimate for ranking."""
        self._require_fitted()
        user_row = self.user_index.get(user_id)
        item_row = self.item_index.get(movie_id)
        result = self.mean
        if user_row is not None:
            result += self.user_bias[user_row]
        if item_row is not None:
            result += self.item_bias[item_row]
        if user_row is not None and item_row is not None:
            result += float(np.dot(self.user_factors[user_row], self.item_factors[item_row]))
        return float(result)

    def predict(self, user_id, movie_id):
        """Return the raw estimate clipped to the MovieLens rating scale [1, 5]."""
        return float(np.clip(self.score(user_id, movie_id), 1.0, 5.0))

    def training_objective(self):
        """Return the stated parameter-wise objective over observed fit rows only."""
        self._require_fitted()
        raw = (
            self.mean
            + self.user_bias[self._user_rows]
            + self.item_bias[self._item_rows]
            + np.einsum(
                "ij,ij->i",
                self.user_factors[self._user_rows],
                self.item_factors[self._item_rows],
            )
        )
        residuals = self._ratings - raw
        bias_penalty = self.config.lambda_bias * (
            np.dot(self.user_bias, self.user_bias) + np.dot(self.item_bias, self.item_bias)
        )
        factor_penalty = self.config.lambda_factor * (
            np.sum(self.user_factors**2) + np.sum(self.item_factors**2)
        )
        return float(0.5 * np.dot(residuals, residuals) + 0.5 * bias_penalty + 0.5 * factor_penalty)

    def _require_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("Call fit before requesting scores or the training objective")


__all__ = ["ExplicitMF", "ExplicitMFConfig"]
