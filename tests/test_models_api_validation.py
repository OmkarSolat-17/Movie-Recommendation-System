import numpy as np
import pandas as pd
import pytest

import movie_recommender.models as models_module
from movie_recommender.models import MODEL_KINDS, Recommender


def _synthetic_data():
    train = pd.DataFrame(
        [(1, 10, 4.0), (1, 20, 3.5), (2, 20, 5.0)],
        columns=["user_id", "movie_id", "rating"],
    )
    movies = pd.DataFrame(
        [(10, "Action"), (20, ""), (30, "Comedy")],
        columns=["movie_id", "genres"],
    )
    return train, movies


@pytest.mark.parametrize("which", ["train", "movies"])
def test_fit_requires_dataframes(which):
    train, movies = _synthetic_data()
    if which == "train":
        train = [(1, 10, 4.0)]
    else:
        movies = {"movie_id": [10, 20, 30]}

    with pytest.raises(TypeError, match=f"{which} must be a pandas DataFrame"):
        Recommender("global_mean").fit(train, movies)


@pytest.mark.parametrize(
    ("which", "columns", "missing"),
    [
        ("train", ["movie_id", "rating"], "user_id"),
        ("train", ["user_id", "rating"], "movie_id"),
        ("train", ["user_id", "movie_id"], "rating"),
        ("movies", ["genres"], "movie_id"),
    ],
)
def test_fit_reports_required_columns(which, columns, missing):
    train, movies = _synthetic_data()
    if which == "train":
        train = pd.DataFrame([[1] * len(columns)], columns=columns)
    else:
        movies = pd.DataFrame([["Action"]], columns=columns)

    with pytest.raises(ValueError, match=f"missing required columns: .*{missing}"):
        Recommender("global_mean").fit(train, movies)


def test_content_models_require_genres_but_other_unused_columns_are_optional():
    train, movies = _synthetic_data()
    without_genres = movies.drop(columns="genres")

    with pytest.raises(ValueError, match="movies is missing required columns: genres"):
        Recommender("content").fit(train, without_genres)
    with pytest.raises(ValueError, match="movies is missing required columns: genres"):
        Recommender("hybrid").fit(train, without_genres)

    # The API consumes only these columns; timestamp and title are not required.
    fitted = Recommender("global_mean").fit(train, without_genres)
    assert fitted.mean == pytest.approx(4.166666666666667)
    assert fitted.score(1, 10) == pytest.approx(4.166666666666667)


@pytest.mark.parametrize("bad_genre", [None, np.nan, 3, True])
@pytest.mark.parametrize("kind", ["content", "hybrid"])
def test_content_models_reject_missing_or_nonstring_genres(kind, bad_genre):
    train, movies = _synthetic_data()
    movies["genres"] = movies["genres"].astype(object)
    movies.loc[0, "genres"] = bad_genre

    with pytest.raises(ValueError, match="movies.genres must contain nonmissing strings"):
        Recommender(kind).fit(train, movies)


def test_fit_rejects_duplicate_column_labels():
    train, movies = _synthetic_data()
    duplicate_train = pd.concat([train, train["rating"]], axis=1)
    duplicate_train.columns = ["user_id", "movie_id", "rating", "rating"]

    with pytest.raises(ValueError, match="train must not contain duplicate column names"):
        Recommender("global_mean").fit(duplicate_train, movies)


def test_fit_rejects_empty_training_or_catalog():
    train, movies = _synthetic_data()

    with pytest.raises(ValueError, match="Training ratings must not be empty"):
        Recommender("global_mean").fit(train.iloc[:0], movies)
    with pytest.raises(ValueError, match="Movie catalog must not be empty"):
        Recommender("global_mean").fit(train, movies.iloc[:0])


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("user_id", None),
        ("user_id", 1.5),
        ("user_id", np.inf),
        ("user_id", "1"),
        ("user_id", True),
        ("movie_id", np.nan),
        ("movie_id", 20.5),
        ("movie_id", "10"),
        ("movie_id", False),
    ],
)
def test_fit_rejects_missing_or_invalid_training_ids(column, value):
    train, movies = _synthetic_data()
    train[column] = train[column].astype(object)
    train.loc[0, column] = value
    label = "user" if column == "user_id" else "movie"

    with pytest.raises(ValueError, match=f"Training {label} IDs"):
        Recommender("global_mean").fit(train, movies)


@pytest.mark.parametrize("value", [None, np.nan, np.inf, 10.5, "30", True])
def test_fit_rejects_missing_or_invalid_catalog_ids(value):
    train, movies = _synthetic_data()
    movies["movie_id"] = movies["movie_id"].astype(object)
    movies.loc[0, "movie_id"] = value

    with pytest.raises(ValueError, match="Movie catalog IDs"):
        Recommender("global_mean").fit(train, movies)


def test_fit_accepts_zero_and_negative_integer_ids():
    train = pd.DataFrame([(0, -7, 4.0)], columns=["user_id", "movie_id", "rating"])
    movies = pd.DataFrame({"movie_id": [-7, 0]})
    model = Recommender("item_mean").fit(train, movies)

    assert model.predict(0, -7) == 4.0
    assert model.recommend(0, 5) == [0]
    np.testing.assert_array_equal(model.scores(-1), [4.0, 4.0])


@pytest.mark.parametrize(
    ("rating", "error"),
    [
        (None, ValueError),
        (np.nan, ValueError),
        (np.inf, ValueError),
        (0, ValueError),
        (6, ValueError),
        ("not-a-rating", TypeError),
        (True, TypeError),
        (1 + 2j, TypeError),
    ],
)
def test_fit_rejects_missing_or_invalid_ratings(rating, error):
    train, movies = _synthetic_data()
    train["rating"] = train["rating"].astype(object)
    train.loc[0, "rating"] = rating

    with pytest.raises(error, match="Training ratings"):
        Recommender("global_mean").fit(train, movies)


def test_fit_preserves_fractional_rating_values():
    train, movies = _synthetic_data()
    model = Recommender("global_mean").fit(train, movies)

    assert model.mean == pytest.approx((4.0 + 3.5 + 5.0) / 3)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("duplicate_pair", "at most one rating per user/movie pair"),
        ("duplicate_catalog", "Movie catalog IDs must be unique"),
        ("missing_catalog_movie", "movie IDs missing from the catalog"),
    ],
)
def test_fit_rejects_inconsistent_training_and_catalog(change, message):
    train, movies = _synthetic_data()
    if change == "duplicate_pair":
        train = pd.concat([train, train.iloc[[0]]], ignore_index=True)
    elif change == "duplicate_catalog":
        movies = pd.concat([movies, movies.iloc[[0]]], ignore_index=True)
    else:
        train.loc[0, "movie_id"] = 999

    with pytest.raises(ValueError, match=message):
        Recommender("global_mean").fit(train, movies)


@pytest.mark.parametrize("bad_id", [None, pd.NA, np.nan, np.inf, 1.5, "1", True, []])
@pytest.mark.parametrize("kind", ["hybrid", "explicit_mf"])
def test_scoring_and_recommendation_reject_invalid_query_ids(kind, bad_id):
    train, movies = _synthetic_data()
    model = Recommender(kind).fit(train, movies)

    operations = (
        lambda: model.scores(bad_id),
        lambda: model.score(bad_id, 10),
        lambda: model.score(1, bad_id),
        lambda: model.predict(bad_id, 10),
        lambda: model.predict(1, bad_id),
        lambda: model.recommend(bad_id),
    )
    for operation in operations:
        with pytest.raises(ValueError, match="missing|finite integer ID"):
            operation()


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "2", None])
def test_recommend_requires_positive_integer_k(k):
    train, movies = _synthetic_data()
    model = Recommender("global_mean").fit(train, movies)

    with pytest.raises(ValueError, match="k must be a positive integer"):
        model.recommend(1, k)


def test_numpy_integer_k_is_accepted():
    train, movies = _synthetic_data()
    model = Recommender("global_mean").fit(train, movies)

    assert len(model.recommend(1, np.int64(1))) == 1


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_public_scoring_and_recommendation_methods_require_fit(kind):
    model = Recommender(kind)

    for operation in (
        lambda: model.scores(1),
        lambda: model.score(1, 10),
        lambda: model.predict(1, 10),
        lambda: model.recommend(1),
    ):
        with pytest.raises(RuntimeError, match="Call fit"):
            operation()


def test_fitted_state_is_checked_before_argument_validation():
    model = Recommender("hybrid")

    with pytest.raises(RuntimeError, match="Call fit"):
        model.recommend(np.nan, 0)


def test_fitted_state_mismatch_fails_clearly():
    train, movies = _synthetic_data()
    model = Recommender("svd").fit(train, movies)
    model.cf = np.zeros((1, 1))

    with pytest.raises(RuntimeError, match="incomplete or inconsistent"):
        model.scores(1)


def test_corrupt_index_is_rejected_with_runtime_error():
    train, movies = _synthetic_data()
    model = Recommender("global_mean").fit(train, movies)
    model.item_index[10] = model.item_index[20]

    with pytest.raises(RuntimeError, match="Fitted movie index is inconsistent"):
        model.predict(1, 10)


def test_corrupt_explicit_mf_index_is_rejected_with_runtime_error():
    train, movies = _synthetic_data()
    model = Recommender("explicit_mf").fit(train, movies)
    model.explicit_mf.user_index[1] = len(model.explicit_mf.user_ids)

    with pytest.raises(RuntimeError, match="Fitted Explicit MF user index is inconsistent"):
        model.score(1, 10)


def test_corrupt_seen_items_are_rejected_with_runtime_error():
    train, movies = _synthetic_data()
    model = Recommender("global_mean").fit(train, movies)
    del model.seen[1]

    with pytest.raises(RuntimeError, match="Fitted seen-item index is inconsistent"):
        model.recommend(1)


def test_failed_refit_cannot_leave_a_usable_partial_model(monkeypatch):
    train, movies = _synthetic_data()
    model = Recommender("svd").fit(train, movies)

    def fail_fit_transform(*args, **kwargs):
        raise ValueError("synthetic factorization failure")

    monkeypatch.setattr(models_module.TruncatedSVD, "fit_transform", fail_fit_transform)
    with pytest.raises(ValueError, match="synthetic factorization failure"):
        model.fit(train, movies)

    with pytest.raises(RuntimeError, match="Call fit"):
        model.score(1, 10)


def test_invalid_refit_input_keeps_previous_valid_fit():
    train, movies = _synthetic_data()
    model = Recommender("global_mean").fit(train, movies)
    expected = model.predict(1, 10)
    invalid = train.drop(columns="rating")

    with pytest.raises(ValueError, match="missing required columns"):
        model.fit(invalid, movies)

    assert model.predict(1, 10) == expected
