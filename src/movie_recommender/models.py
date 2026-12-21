"""Models share one explicit user/item coordinate system, built from training only."""

import math
from numbers import Integral, Real

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .explicit_mf import ExplicitMF, ExplicitMFConfig

LEGACY_MODEL_KINDS = ("global_mean", "item_mean", "popularity", "svd", "content", "hybrid")
EXPLICIT_MODEL_KIND = "explicit_mf"
MODEL_KINDS = (*LEGACY_MODEL_KINDS, EXPLICIT_MODEL_KIND)
EXPLICIT_MF_FROZEN_CONFIG = ExplicitMFConfig(
    n_factors=10,
    learning_rate=0.002,
    lambda_bias=0.01,
    lambda_factor=0.1,
    epochs=1,
    seed=42,
    init_std=0.01,
)

_FIT_STATE_FIELDS = (
    "movie_ids",
    "user_ids",
    "item_index",
    "user_index",
    "mean",
    "item_means",
    "counts",
    "seen",
    "explicit_mf",
    "_explicit_catalog_item_rows",
    "cf",
    "content",
    "_fitted_kind",
)


def _positive_integer(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _is_missing_scalar(value):
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return isinstance(result, (bool, np.bool_)) and bool(result)


def _is_finite_integer_id(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return False
    if isinstance(value, Integral):
        return True
    try:
        return math.isfinite(float(value)) and bool(value == int(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _validate_id_column(values, label):
    if values.isna().any():
        raise ValueError(f"{label} IDs must not be missing")
    if any(not _is_finite_integer_id(value) for value in values.array):
        raise ValueError(f"{label} IDs must be finite integers")


def _validated_rating_values(values):
    if values.isna().any():
        raise ValueError("Training ratings must not be missing")
    result = np.empty(len(values), dtype=np.float64)
    for index, value in enumerate(values.array):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError("Training ratings must be real numeric values between 1 and 5")
        try:
            rating = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Training ratings must be finite and between 1 and 5") from exc
        if not math.isfinite(rating) or not 1 <= rating <= 5:
            raise ValueError("Training ratings must be finite and between 1 and 5")
        result[index] = rating
    return result


def _validate_query_id(value, name):
    if _is_missing_scalar(value):
        raise ValueError(f"{name} must not be missing")
    if not _is_finite_integer_id(value):
        raise ValueError(f"{name} must be a finite integer ID")
    return value


def _checked_index(index, size, label):
    if index is None:
        return None
    if (
        isinstance(index, (bool, np.bool_))
        or not isinstance(index, Integral)
        or not 0 <= index < size
    ):
        raise RuntimeError(f"Fitted {label} index is inconsistent; call fit again")
    return int(index)


def _lookup_index(index, identifier, ids, label):
    if identifier not in index:
        return None
    row = _checked_index(index[identifier], len(ids), label)
    if row is None or ids[row] != identifier:
        raise RuntimeError(f"Fitted {label} index is inconsistent; call fit again")
    return row


class Recommender:
    """Global mean, item mean, popularity, SVD, content, hybrid, and Explicit MF.

    SVD reconstructs the zero-filled TRAIN matrix only. Content profiles are
    rating-weighted genre vectors. Hybrid combines rating-scale SVD and content
    scores; it never compares user coordinates with item coordinates.
    """

    def __init__(self, kind="hybrid", factors=20, seed=42, alpha=0.7):
        if not isinstance(kind, str) or kind not in MODEL_KINDS:
            raise ValueError(f"kind must be one of: {', '.join(MODEL_KINDS)}")
        factors = _positive_integer("factors", factors)
        if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, Real):
            raise TypeError("alpha must be a finite real number in [0, 1]")
        try:
            alpha_is_valid = math.isfinite(float(alpha)) and 0 <= alpha <= 1
        except (OverflowError, TypeError, ValueError):
            alpha_is_valid = False
        if not alpha_is_valid:
            raise ValueError("alpha must be a finite real number in [0, 1]")
        self.kind, self.factors, self.seed, self.alpha = kind, factors, seed, alpha
        self._is_fitted = False
        if kind == EXPLICIT_MODEL_KIND:
            self.explicit_mf_config = EXPLICIT_MF_FROZEN_CONFIG

    def _validate_fit_inputs(self, train, movies):
        if not isinstance(self.kind, str) or self.kind not in MODEL_KINDS:
            raise ValueError(f"kind must be one of: {', '.join(MODEL_KINDS)}")
        if not isinstance(train, pd.DataFrame):
            raise TypeError("train must be a pandas DataFrame")
        if not isinstance(movies, pd.DataFrame):
            raise TypeError("movies must be a pandas DataFrame")
        if not train.columns.is_unique:
            raise ValueError("train must not contain duplicate column names")
        if not movies.columns.is_unique:
            raise ValueError("movies must not contain duplicate column names")

        training_columns = ("user_id", "movie_id", "rating")
        catalog_columns = ["movie_id"]
        if self.kind in {"content", "hybrid"}:
            catalog_columns.append("genres")
        missing_training = [column for column in training_columns if column not in train.columns]
        missing_catalog = [column for column in catalog_columns if column not in movies.columns]
        if missing_training:
            raise ValueError(f"train is missing required columns: {', '.join(missing_training)}")
        if missing_catalog:
            raise ValueError(f"movies is missing required columns: {', '.join(missing_catalog)}")
        if train.empty:
            raise ValueError("Training ratings must not be empty")
        if movies.empty:
            raise ValueError("Movie catalog must not be empty")

        _validate_id_column(train["user_id"], "Training user")
        _validate_id_column(train["movie_id"], "Training movie")
        _validate_id_column(movies["movie_id"], "Movie catalog")
        if movies["movie_id"].duplicated().any():
            raise ValueError("Movie catalog IDs must be unique")
        if train.duplicated(["user_id", "movie_id"]).any():
            raise ValueError("Training data must contain at most one rating per user/movie pair")

        if self.kind in {"content", "hybrid"}:
            genres = movies["genres"]
            if genres.isna().any() or any(
                not isinstance(value, (str, np.str_)) for value in genres.array
            ):
                raise ValueError(
                    "movies.genres must contain nonmissing strings for content and hybrid models"
                )

        try:
            catalog_movie_ids = set(movies["movie_id"])
            training_movie_ids = set(train["movie_id"])
        except TypeError as exc:
            raise ValueError(
                "Training and catalog movie IDs must be hashable numeric values"
            ) from exc
        if not training_movie_ids.issubset(catalog_movie_ids):
            raise ValueError("Training ratings reference movie IDs missing from the catalog")

        training = train.loc[:, training_columns].copy()
        training["rating"] = _validated_rating_values(training["rating"])
        return training, movies

    def _clear_fit_state(self):
        self._is_fitted = False
        for name in _FIT_STATE_FIELDS:
            self.__dict__.pop(name, None)

    def _mark_fitted(self):
        self._fitted_kind = self.kind
        self._is_fitted = True

    def fit(self, train, movies):
        """Fit from ratings and a catalog using only the columns each model needs.

        ``train`` requires numeric ``user_id``, ``movie_id``, and ``rating``
        columns; ``movies`` requires a numeric ``movie_id`` column. Content and
        hybrid models additionally require nonmissing string ``genres`` values.
        Timestamps and movie titles are not used by this API.
        """
        train, movies = self._validate_fit_inputs(train, movies)
        self._clear_fit_state()
        self.movie_ids = np.sort(movies.movie_id.unique())
        self.user_ids = np.sort(train.user_id.unique())
        self.item_index = {mid: i for i, mid in enumerate(self.movie_ids)}
        self.user_index = {uid: i for i, uid in enumerate(self.user_ids)}
        self.mean = float(train.rating.mean())
        self.item_means = (
            train.groupby("movie_id")
            .rating.mean()
            .reindex(self.movie_ids)
            .fillna(self.mean)
            .to_numpy()
        )
        self.counts = (
            train.groupby("movie_id").size().reindex(self.movie_ids, fill_value=0).to_numpy()
        )
        self.seen = {uid: set(group.movie_id) for uid, group in train.groupby("user_id")}
        if self.kind == EXPLICIT_MODEL_KIND:
            self.explicit_mf_config = EXPLICIT_MF_FROZEN_CONFIG
            self.explicit_mf = ExplicitMF(self.explicit_mf_config).fit(
                train, epochs=self.explicit_mf_config.epochs
            )
            self._explicit_catalog_item_rows = np.fromiter(
                (self.explicit_mf.item_index.get(movie_id, -1) for movie_id in self.movie_ids),
                dtype=np.int64,
                count=len(self.movie_ids),
            )
            self._mark_fitted()
            return self

        if self.kind in {"svd", "content", "hybrid"}:
            matrix = np.zeros((len(self.user_ids), len(self.movie_ids)))
            for row in train.itertuples():
                matrix[self.user_index[row.user_id], self.item_index[row.movie_id]] = row.rating
        if self.kind in {"content", "hybrid"}:
            genres = movies.set_index("movie_id").loc[self.movie_ids, "genres"]
            # Explicit empty token supports catalogs with no genre annotations.
            vectors = TfidfVectorizer(
                tokenizer=str.split, token_pattern=None, lowercase=False
            ).fit_transform(genres.replace("", "unknown"))
            profiles = normalize(matrix @ vectors, copy=False)
            if self.kind == "content":
                del matrix

        if self.kind in {"svd", "hybrid"}:
            if min(matrix.shape) < 2:
                self.cf = np.broadcast_to(self.item_means, matrix.shape).copy()
                del matrix
            else:
                rank = min(self.factors, min(matrix.shape) - 1)
                svd = TruncatedSVD(n_components=rank, random_state=self.seed)
                transformed = svd.fit_transform(matrix)
                del matrix
                self.cf = svd.inverse_transform(transformed)
                del transformed, svd
            # No evidence for a cold item: use training global mean, not arbitrary factors.
            self.cf[:, self.counts == 0] = self.mean
        if self.kind in {"content", "hybrid"}:
            self.content = np.asarray(profiles @ vectors.T.toarray())
        self._mark_fitted()
        return self

    def scores(self, user_id):
        """Return catalog-aligned scores; unknown integer users retain cold-start fallbacks."""
        self._require_fitted()
        user_id = _validate_query_id(user_id, "user_id")
        if self.kind == EXPLICIT_MODEL_KIND:
            return self._explicit_scores(user_id)
        row = _lookup_index(self.user_index, user_id, self.user_ids, "user")
        if row is None:
            return self.item_means.copy()
        if self.kind == "global_mean":
            return np.full(len(self.movie_ids), self.mean)
        if self.kind == "item_mean":
            return self.item_means.copy()
        if self.kind == "popularity":
            return self.counts.astype(float).copy()
        if self.kind == "svd":
            return np.clip(self.cf[row], 1, 5)
        content = 4 * self.content[row]
        np.add(1, content, out=content)
        if self.kind == "content":
            return content
        cf_scores = np.clip(self.cf[row], 1, 5)
        np.multiply(self.alpha, cf_scores, out=cf_scores)
        np.multiply(1 - self.alpha, content, out=content)
        np.add(cf_scores, content, out=cf_scores)
        return cf_scores

    def _legacy_score_at_index(self, user_id, index):
        """Return the scalar equivalent of ``scores(user_id)[index]``."""
        row = _lookup_index(self.user_index, user_id, self.user_ids, "user")
        if row is None:
            return float(self.item_means[index])
        if self.kind == "global_mean":
            return float(self.mean)
        if self.kind == "item_mean":
            return float(self.item_means[index])
        if self.kind == "popularity":
            return float(self.counts[index])

        if self.kind == "svd":
            return float(np.clip(self.cf[row, index], 1, 5))
        content = 1 + 4 * self.content[row, index]
        if self.kind == "content":
            return float(content)
        return float(self.alpha * np.clip(self.cf[row, index], 1, 5) + (1 - self.alpha) * content)

    def _explicit_scores(self, user_id):
        """Score the full catalog with WP1 raw-score and cold-start behavior."""
        model = self.explicit_mf
        result = np.full(len(self.movie_ids), model.mean, dtype=np.float64)
        user_row = _lookup_index(self.user_index, user_id, self.user_ids, "user")
        explicit_user_row = _lookup_index(
            model.user_index, user_id, model.user_ids, "Explicit MF user"
        )
        if user_row != explicit_user_row:
            raise RuntimeError("Fitted Explicit MF user index is inconsistent; call fit again")
        if user_row is not None:
            result += model.user_bias[user_row]
        expected_rows = np.fromiter(
            (model.item_index.get(movie_id, -1) for movie_id in self.movie_ids),
            dtype=np.int64,
            count=len(self.movie_ids),
        )
        if not np.array_equal(self._explicit_catalog_item_rows, expected_rows):
            raise RuntimeError("Fitted Explicit MF catalog mapping is inconsistent; call fit again")
        known_items = self._explicit_catalog_item_rows >= 0
        item_rows = self._explicit_catalog_item_rows[known_items]
        result[known_items] += model.item_bias[item_rows]
        if user_row is not None:
            result[known_items] += model.item_factors[item_rows] @ model.user_factors[user_row]
        return result

    def score(self, user_id, movie_id):
        """Return one catalog ranking score, raw for ExplicitMF."""
        self._require_fitted()
        user_id = _validate_query_id(user_id, "user_id")
        movie_id = _validate_query_id(movie_id, "movie_id")
        if self.kind == EXPLICIT_MODEL_KIND:
            model = self.explicit_mf
            _lookup_index(self.user_index, user_id, self.user_ids, "user")
            _lookup_index(model.user_index, user_id, model.user_ids, "Explicit MF user")
            _lookup_index(self.item_index, movie_id, self.movie_ids, "movie")
            _lookup_index(model.item_index, movie_id, model.item_ids, "Explicit MF movie")
            return model.score(user_id, movie_id)
        index = _lookup_index(self.item_index, movie_id, self.movie_ids, "movie")
        return float(self.mean) if index is None else float(self.scores(user_id)[index])

    def predict(self, user_id, movie_id):
        """Predict an observed pair; unknown items fall back to training global mean."""
        self._require_fitted()
        user_id = _validate_query_id(user_id, "user_id")
        movie_id = _validate_query_id(movie_id, "movie_id")
        if self.kind == EXPLICIT_MODEL_KIND:
            model = self.explicit_mf
            _lookup_index(self.user_index, user_id, self.user_ids, "user")
            _lookup_index(model.user_index, user_id, model.user_ids, "Explicit MF user")
            _lookup_index(self.item_index, movie_id, self.movie_ids, "movie")
            _lookup_index(model.item_index, movie_id, model.item_ids, "Explicit MF movie")
            return model.predict(user_id, movie_id)
        index = _lookup_index(self.item_index, movie_id, self.movie_ids, "movie")
        return self.mean if index is None else self._legacy_score_at_index(user_id, index)

    def recommend(self, user_id, k=10):
        """Rank all unseen catalog items, breaking score ties by ascending movie ID."""
        self._require_fitted()
        user_id = _validate_query_id(user_id, "user_id")
        k = _positive_integer("k", k)
        user_row = _lookup_index(self.user_index, user_id, self.user_ids, "user")
        if user_row is None:
            seen = set()
        else:
            if user_id not in self.seen:
                raise RuntimeError("Fitted seen-item index is inconsistent; call fit again")
            seen = self.seen[user_id]
            if not isinstance(seen, set):
                raise RuntimeError("Fitted seen-item index is inconsistent; call fit again")
        candidates = [i for i, mid in enumerate(self.movie_ids) if mid not in seen]
        if not candidates:
            return []
        scores = self.scores(user_id)
        candidates.sort(key=lambda i: (-scores[i], self.movie_ids[i]))
        return [int(self.movie_ids[i]) for i in candidates[:k]]

    def _require_fitted(self):
        if not getattr(self, "_is_fitted", False):
            raise RuntimeError("Call fit before scores, score, predict, or recommend")
        if getattr(self, "_fitted_kind", None) != getattr(self, "kind", None):
            raise RuntimeError("Fitted model state is inconsistent; call fit again")

        try:
            n_users = len(self.user_ids)
            n_movies = len(self.movie_ids)
            consistent = (
                isinstance(self.user_ids, np.ndarray)
                and self.user_ids.ndim == 1
                and isinstance(self.movie_ids, np.ndarray)
                and self.movie_ids.ndim == 1
                and isinstance(self.user_index, dict)
                and isinstance(self.item_index, dict)
                and isinstance(self.seen, dict)
                and len(self.user_index) == n_users
                and len(self.item_index) == n_movies
                and isinstance(self.item_means, np.ndarray)
                and self.item_means.shape == (n_movies,)
                and isinstance(self.counts, np.ndarray)
                and self.counts.shape == (n_movies,)
                and n_users > 0
                and n_movies > 0
                and math.isfinite(float(self.mean))
            )
            if self.kind in {"svd", "hybrid"}:
                consistent = consistent and isinstance(self.cf, np.ndarray)
                consistent = consistent and self.cf.shape == (n_users, n_movies)
            if self.kind in {"content", "hybrid"}:
                consistent = consistent and isinstance(self.content, np.ndarray)
                consistent = consistent and self.content.shape == (n_users, n_movies)
            if self.kind == EXPLICIT_MODEL_KIND:
                model = getattr(self, "explicit_mf", None)
                if not isinstance(model, ExplicitMF):
                    consistent = False
                else:
                    rows = getattr(self, "_explicit_catalog_item_rows", None)
                    n_explicit_items = len(model.item_ids)
                    n_factors = model.config.n_factors
                    consistent = (
                        consistent
                        and getattr(model, "_is_fitted", False)
                        and isinstance(model.user_ids, np.ndarray)
                        and model.user_ids.ndim == 1
                        and len(model.user_ids) == n_users
                        and np.array_equal(model.user_ids, self.user_ids)
                        and isinstance(model.item_ids, np.ndarray)
                        and model.item_ids.ndim == 1
                        and isinstance(model.user_index, dict)
                        and len(model.user_index) == n_users
                        and isinstance(model.item_index, dict)
                        and len(model.item_index) == n_explicit_items
                        and isinstance(rows, np.ndarray)
                        and rows.shape == (n_movies,)
                        and np.issubdtype(rows.dtype, np.integer)
                        and isinstance(model.user_factors, np.ndarray)
                        and model.user_factors.shape == (n_users, n_factors)
                        and isinstance(model.item_factors, np.ndarray)
                        and model.item_factors.shape == (n_explicit_items, n_factors)
                        and isinstance(model.user_bias, np.ndarray)
                        and model.user_bias.shape == (n_users,)
                        and isinstance(model.item_bias, np.ndarray)
                        and model.item_bias.shape == (n_explicit_items,)
                        and math.isfinite(float(model.mean))
                    )
        except (AttributeError, TypeError, ValueError):
            consistent = False

        if not consistent:
            raise RuntimeError("Fitted model state is incomplete or inconsistent; call fit again")
