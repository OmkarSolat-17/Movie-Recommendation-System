import numpy as np
import pandas as pd

from movie_recommender.cli import MODELS
from movie_recommender.models import (
    EXPLICIT_MF_FROZEN_CONFIG,
    LEGACY_MODEL_KINDS,
    MODEL_KINDS,
    Recommender,
)


def _small_data():
    movies = pd.DataFrame(
        {
            "movie_id": [30, 10, 25, 20],
            "title": ["Known candidate", "Seen A", "Cold catalog item", "Seen B"],
            "genres": ["Drama", "Comedy", "", "Action"],
        }
    )
    train = pd.DataFrame(
        [(1, 10, 3.0, 1), (1, 20, 4.0, 2), (2, 30, 5.0, 1)],
        columns=["user_id", "movie_id", "rating", "timestamp"],
    )
    return train, movies


def test_public_registry_adds_explicit_mf_without_changing_six_model_defaults():
    assert LEGACY_MODEL_KINDS == (
        "global_mean",
        "item_mean",
        "popularity",
        "svd",
        "content",
        "hybrid",
    )
    assert MODEL_KINDS == (*LEGACY_MODEL_KINDS, "explicit_mf")
    assert tuple(MODELS) == LEGACY_MODEL_KINDS
    assert Recommender().kind == "hybrid"
    assert Recommender("svd").kind == "svd"


def test_explicit_mf_freezes_wp3_config_and_uses_raw_scores_for_ranking():
    train, movies = _small_data()
    model = Recommender("explicit_mf", factors=99, seed=3, alpha=0.1).fit(train, movies)

    assert model.explicit_mf.config == EXPLICIT_MF_FROZEN_CONFIG
    assert model.explicit_mf.epochs_trained == 1
    assert model.explicit_mf.user_factors.shape == (2, 10)
    assert model.explicit_mf.item_factors.shape == (3, 10)

    explicit = model.explicit_mf
    explicit.user_bias[:] = [2.0, -1.0]
    explicit.item_bias[:] = [0.0, 0.0, 1.0]
    explicit.user_factors[:] = 0.0
    explicit.item_factors[:] = 0.0

    assert model.score(1, 30) == 7.0
    assert model.score(1, 25) == 6.0
    assert model.predict(1, 30) == 5.0
    assert model.predict(1, 25) == 5.0
    assert model.recommend(1, 2) == [30, 25]
    assert not set(model.recommend(1, 10)) & model.seen[1]


def test_explicit_mf_cold_start_uses_only_known_biases_and_no_untrained_factors():
    train, movies = _small_data()
    model = Recommender("explicit_mf").fit(train, movies)
    explicit = model.explicit_mf
    explicit.user_bias[:] = [0.75, -0.5]
    explicit.item_bias[:] = [0.25, -0.25, 0.5]
    explicit.user_factors[:] = 1000.0
    explicit.item_factors[:] = -1000.0

    assert model.score(999, 30) == explicit.mean + explicit.item_bias[explicit.item_index[30]]
    assert model.score(1, 25) == explicit.mean + explicit.user_bias[explicit.user_index[1]]
    assert model.score(999, 25) == explicit.mean
    assert model.predict(999, 30) == 4.5
    assert model.predict(1, 25) == 4.75
    assert model.predict(999, 25) == explicit.mean
    assert np.isfinite(model.scores(999)).all()
    assert model.recommend(999, 20) == [30, 10, 25, 20]


def test_explicit_mf_recommendation_ties_use_ascending_movie_id():
    train, movies = _small_data()
    model = Recommender("explicit_mf").fit(train, movies)
    model.explicit_mf.user_bias[:] = 0.0
    model.explicit_mf.item_bias[:] = 0.0
    model.explicit_mf.user_factors[:] = 0.0
    model.explicit_mf.item_factors[:] = 0.0

    assert model.recommend(1, 10) == [25, 30]


def test_explicit_mf_fit_is_reproducible_after_input_reordering():
    train, movies = _small_data()
    first = Recommender("explicit_mf").fit(train, movies)
    shuffled = Recommender("explicit_mf").fit(
        train.sample(frac=1, random_state=17), movies.iloc[::-1]
    )

    np.testing.assert_array_equal(first.explicit_mf.user_factors, shuffled.explicit_mf.user_factors)
    np.testing.assert_array_equal(first.explicit_mf.item_factors, shuffled.explicit_mf.item_factors)
    np.testing.assert_array_equal(first.explicit_mf.user_bias, shuffled.explicit_mf.user_bias)
    np.testing.assert_array_equal(first.explicit_mf.item_bias, shuffled.explicit_mf.item_bias)
    np.testing.assert_array_equal(first.scores(1), shuffled.scores(1))
    assert first.predict(1, 30) == shuffled.predict(1, 30)
