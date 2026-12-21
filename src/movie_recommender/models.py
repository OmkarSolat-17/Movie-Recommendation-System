"""Models share one explicit user/item coordinate system, built from training only."""

import numpy as np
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


class Recommender:
    """Global mean, item mean, popularity, SVD, content, hybrid, and Explicit MF.

    SVD reconstructs the zero-filled TRAIN matrix only. Content profiles are
    rating-weighted genre vectors. Hybrid combines rating-scale SVD and content
    scores; it never compares user coordinates with item coordinates.
    """

    def __init__(self, kind="hybrid", factors=20, seed=42, alpha=0.7):
        if kind not in MODEL_KINDS:
            raise ValueError("Unknown model kind")
        if factors < 1 or not 0 <= alpha <= 1:
            raise ValueError("factors must be positive and alpha must be in [0, 1]")
        self.kind, self.factors, self.seed, self.alpha = kind, factors, seed, alpha
        if kind == EXPLICIT_MODEL_KIND:
            self.explicit_mf_config = EXPLICIT_MF_FROZEN_CONFIG

    def fit(self, train, movies):
        if train.empty:
            raise ValueError("Training ratings must not be empty")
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
        return self

    def scores(self, user_id):
        """Return catalog-aligned scores; unknown users fall back to item means."""
        if self.kind == EXPLICIT_MODEL_KIND:
            return self._explicit_scores(user_id)
        if user_id not in self.user_index:
            return self.item_means.copy()
        if self.kind == "global_mean":
            return np.full(len(self.movie_ids), self.mean)
        if self.kind == "item_mean":
            return self.item_means.copy()
        if self.kind == "popularity":
            return self.counts.astype(float).copy()
        row = self.user_index[user_id]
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
        if user_id not in self.user_index:
            return float(self.item_means[index])
        if self.kind == "global_mean":
            return float(self.mean)
        if self.kind == "item_mean":
            return float(self.item_means[index])
        if self.kind == "popularity":
            return float(self.counts[index])

        row = self.user_index[user_id]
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
        user_row = model.user_index.get(user_id)
        if user_row is not None:
            result += model.user_bias[user_row]
        known_items = self._explicit_catalog_item_rows >= 0
        item_rows = self._explicit_catalog_item_rows[known_items]
        result[known_items] += model.item_bias[item_rows]
        if user_row is not None:
            result[known_items] += model.item_factors[item_rows] @ model.user_factors[user_row]
        return result

    def score(self, user_id, movie_id):
        """Return one catalog ranking score, raw for ExplicitMF."""
        if self.kind == EXPLICIT_MODEL_KIND:
            return self.explicit_mf.score(user_id, movie_id)
        index = self.item_index.get(movie_id)
        return float(self.mean) if index is None else float(self.scores(user_id)[index])

    def predict(self, user_id, movie_id):
        """Predict an observed pair; unknown items fall back to training global mean."""
        if self.kind == EXPLICIT_MODEL_KIND:
            return self.explicit_mf.predict(user_id, movie_id)
        index = self.item_index.get(movie_id)
        return self.mean if index is None else self._legacy_score_at_index(user_id, index)

    def recommend(self, user_id, k=10):
        """Rank all unseen catalog items, breaking score ties by ascending movie ID."""
        if k < 1:
            raise ValueError("k must be positive")
        seen = self.seen.get(user_id, set())
        candidates = [i for i, mid in enumerate(self.movie_ids) if mid not in seen]
        if not candidates:
            return []
        scores = self.scores(user_id)
        candidates.sort(key=lambda i: (-scores[i], self.movie_ids[i]))
        return [int(self.movie_ids[i]) for i in candidates[:k]]
