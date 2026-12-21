import json
import weakref

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as sklearn_normalize

import movie_recommender.models as models_module
from movie_recommender.cli import MODELS, main
from movie_recommender.data import GENRES, load_movielens, split_interactions, validate
from movie_recommender.evaluation import evaluate
from movie_recommender.models import Recommender

BASELINE_KINDS = ("global_mean", "item_mean", "popularity")


def _legacy_content_scores(train, movies, model):
    """Reproduce the pre-optimization dense content-profile path."""
    matrix = np.zeros((len(model.user_ids), len(model.movie_ids)))
    for row in train.itertuples():
        matrix[model.user_index[row.user_id], model.item_index[row.movie_id]] = row.rating
    genres = movies.set_index("movie_id").loc[model.movie_ids, "genres"]
    vectors = TfidfVectorizer(
        tokenizer=str.split, token_pattern=None, lowercase=False
    ).fit_transform(genres.replace("", "unknown"))
    profiles = sklearn_normalize(matrix @ vectors)
    return np.asarray(profiles @ vectors.T.toarray())


def _legacy_svd_reconstruction(train, model):
    """Reproduce the original full-matrix SVD reconstruction and cold-item fill."""
    matrix = np.zeros((len(model.user_ids), len(model.movie_ids)))
    for row in train.itertuples():
        matrix[model.user_index[row.user_id], model.item_index[row.movie_id]] = row.rating
    if min(matrix.shape) < 2:
        reconstructed = np.broadcast_to(model.item_means, matrix.shape).copy()
    else:
        rank = min(model.factors, min(matrix.shape) - 1)
        svd = TruncatedSVD(n_components=rank, random_state=model.seed)
        reconstructed = svd.inverse_transform(svd.fit_transform(matrix))
    reconstructed[:, model.counts == 0] = model.mean
    return reconstructed


@pytest.mark.parametrize("strategy", ["temporal", "random"])
def test_split_is_disjoint_reproducible_and_train_covered(frames, strategy):
    ratings, _ = frames
    train, test = split_interactions(ratings, strategy=strategy)
    again = split_interactions(ratings.sample(frac=1, random_state=9), strategy=strategy)
    pd.testing.assert_frame_equal(train, again[0])
    pd.testing.assert_frame_equal(test, again[1])
    assert len(train) + len(test) == len(ratings)
    assert not set(zip(train.user_id, train.movie_id)) & set(zip(test.user_id, test.movie_id))
    assert set(test.user_id) <= set(train.user_id)
    assert 3 not in set(test.user_id)
    if strategy == "temporal":
        for uid in test.user_id.unique():
            assert (
                train[train.user_id == uid].timestamp.max()
                <= test[test.user_id == uid].timestamp.min()
            )


@pytest.mark.parametrize("kind", MODELS)
def test_ids_seen_exclusion_cold_start_and_determinism(frames, kind):
    ratings, movies = frames
    train, test = split_interactions(ratings)
    model = Recommender(kind, factors=50).fit(train, movies)
    assert model.movie_ids.tolist() == [10, 70, 400, 900, 2000]
    for uid in [51, 800, 3, -100]:
        recs = model.recommend(uid, 100)
        assert set(recs) <= set(movies.movie_id)
        assert not set(recs) & model.seen.get(uid, set())
        assert len(recs) == len(set(recs))
        assert np.isfinite(model.scores(uid)).all()
    assert model.predict(51, -123) == model.mean
    np.testing.assert_array_equal(model.scores(-100), model.item_means)
    shuffled = Recommender(kind, factors=50).fit(train, movies.iloc[::-1])
    np.testing.assert_allclose(model.scores(51), shuffled.scores(51))
    assert evaluate(model, test)["test_interactions"] == 2


@pytest.mark.parametrize("kind", MODELS)
def test_recommend_skips_scoring_when_every_catalog_item_is_seen(monkeypatch, frames, kind):
    _, movies = frames
    train = pd.DataFrame(
        [
            (51, int(movie_id), 4, timestamp)
            for timestamp, movie_id in enumerate(movies.movie_id, start=1)
        ],
        columns=["user_id", "movie_id", "rating", "timestamp"],
    )
    model = Recommender(kind, factors=2, seed=7).fit(train, movies)

    def reject_full_catalog_scoring(*args, **kwargs):
        pytest.fail("recommend() should skip scoring when no unseen items remain")

    monkeypatch.setattr(model, "scores", reject_full_catalog_scoring)
    assert model.recommend(51, 10) == []


@pytest.mark.parametrize("kind", BASELINE_KINDS)
def test_legacy_baseline_outputs_match_expected_behavior(frames, kind):
    ratings, movies = frames
    model = Recommender(kind).fit(ratings, movies)

    mean = 26 / 7
    item_means = np.array([5.0, 3.5, 4.0, 3.0, mean])
    known_user_scores = {
        "global_mean": np.full(5, mean),
        "item_mean": item_means,
        "popularity": np.array([1.0, 2.0, 2.0, 2.0, 0.0]),
    }
    np.testing.assert_allclose(model.scores(51), known_user_scores[kind])
    np.testing.assert_array_equal(model.scores(999), item_means)

    expected_pairs = (
        (51, 400, {"global_mean": mean, "item_mean": 4.0, "popularity": 2.0}[kind]),
        (51, 2000, {"global_mean": mean, "item_mean": mean, "popularity": 0.0}[kind]),
        (999, 400, 4.0),
        (999, 2000, mean),
        (51, -123, mean),
        (999, -123, mean),
    )
    for user_id, movie_id, expected in expected_pairs:
        assert model.score(user_id, movie_id) == pytest.approx(expected)
        assert model.predict(user_id, movie_id) == pytest.approx(expected)

    # User 51 has seen 10, 70, and 900; movie 2000 is a cold catalog item.
    assert model.recommend(51, 2) == [400, 2000]
    # Unknown users retain the existing item-mean fallback for all three models.
    assert model.recommend(999, 5) == [10, 400, 2000, 70, 900]


@pytest.mark.parametrize("kind", ["content", "hybrid"])
def test_in_place_content_profiles_match_legacy_scores_and_order(monkeypatch, frames, kind):
    ratings, movies = frames
    alpha = 0.35
    original_normalize = models_module.normalize
    normalization_calls = []

    def record_normalize(values, *args, **kwargs):
        result = original_normalize(values, *args, **kwargs)
        normalization_calls.append((values, result, kwargs.get("copy")))
        return result

    monkeypatch.setattr(models_module, "normalize", record_normalize)
    model = Recommender(kind, factors=2, seed=7, alpha=alpha).fit(ratings, movies)
    legacy_content = _legacy_content_scores(ratings, movies, model)

    assert len(normalization_calls) == 1
    profile_input, profile_output, copy = normalization_calls[0]
    assert copy is False
    assert profile_output is profile_input
    np.testing.assert_array_equal(model.content, legacy_content)
    original_content = model.content.copy()
    original_cf = model.cf.copy() if kind == "hybrid" else None

    for user_id in [*model.user_ids.tolist(), 999]:
        if user_id not in model.user_index:
            expected_scores = model.item_means
        else:
            row = model.user_index[user_id]
            content_scores = 1.0 + 4.0 * legacy_content[row]
            if kind == "content":
                expected_scores = content_scores
            else:
                expected_scores = alpha * np.clip(model.cf[row], 1, 5) + (1 - alpha) * (
                    content_scores
                )
        actual_scores = model.scores(user_id)
        np.testing.assert_array_equal(actual_scores, expected_scores)
        if user_id in model.user_index:
            assert not np.shares_memory(actual_scores, model.content)
            if kind == "hybrid":
                assert not np.shares_memory(actual_scores, model.cf)

        candidate_indices = [
            index
            for index, movie_id in enumerate(model.movie_ids)
            if movie_id not in model.seen.get(user_id, set())
        ]
        candidate_indices.sort(key=lambda index: (-expected_scores[index], model.movie_ids[index]))
        expected_recommendations = [int(model.movie_ids[index]) for index in candidate_indices[:10]]
        assert model.recommend(user_id, 10) == expected_recommendations

    np.testing.assert_array_equal(model.content, original_content)
    if kind == "hybrid":
        np.testing.assert_array_equal(model.cf, original_cf)


@pytest.mark.parametrize("kind", ["svd", "hybrid"])
def test_svd_releases_input_before_reconstruction_and_matches_legacy(monkeypatch, frames, kind):
    ratings, movies = frames
    model = Recommender(kind, factors=2, seed=7, alpha=0.35)
    rating_matrix_refs = []
    original_fit_transform = models_module.TruncatedSVD.fit_transform
    original_inverse_transform = models_module.TruncatedSVD.inverse_transform

    def track_fit_transform(svd, matrix):
        rating_matrix_refs.append(weakref.ref(matrix))
        return original_fit_transform(svd, matrix)

    def check_matrix_released(svd, transformed):
        assert rating_matrix_refs[-1]() is None
        return original_inverse_transform(svd, transformed)

    with monkeypatch.context() as patcher:
        patcher.setattr(models_module.TruncatedSVD, "fit_transform", track_fit_transform)
        patcher.setattr(models_module.TruncatedSVD, "inverse_transform", check_matrix_released)
        model.fit(ratings, movies)

    legacy_cf = _legacy_svd_reconstruction(ratings, model)
    np.testing.assert_array_equal(model.cf, legacy_cf)
    assert np.all(model.cf[:, model.counts == 0] == model.mean)
    if kind == "hybrid":
        legacy_content = _legacy_content_scores(ratings, movies, model)
        np.testing.assert_array_equal(model.content, legacy_content)

    for user_id in [*model.user_ids.tolist(), 999]:
        if user_id not in model.user_index:
            expected_scores = model.item_means
        else:
            row = model.user_index[user_id]
            clipped_cf = np.clip(legacy_cf[row], 1, 5)
            if kind == "svd":
                expected_scores = clipped_cf
            else:
                content_scores = 1.0 + 4.0 * legacy_content[row]
                expected_scores = model.alpha * clipped_cf + (1 - model.alpha) * content_scores
        np.testing.assert_array_equal(model.scores(user_id), expected_scores)

        candidate_indices = [
            index
            for index, movie_id in enumerate(model.movie_ids)
            if movie_id not in model.seen.get(user_id, set())
        ]
        candidate_indices.sort(key=lambda index: (-expected_scores[index], model.movie_ids[index]))
        expected_recommendations = [int(model.movie_ids[index]) for index in candidate_indices[:10]]
        assert model.recommend(user_id, 10) == expected_recommendations


@pytest.mark.parametrize("kind", BASELINE_KINDS)
def test_simple_baseline_fit_does_not_allocate_user_item_matrix(monkeypatch, frames, kind):
    ratings, movies = frames
    matrix_shape = (ratings.user_id.nunique(), movies.movie_id.nunique())
    allocated_shapes = []
    original_zeros = models_module.np.zeros

    def recording_zeros(shape, *args, **kwargs):
        try:
            normalized_shape = tuple(shape)
        except TypeError:
            normalized_shape = (shape,)
        allocated_shapes.append(normalized_shape)
        return original_zeros(shape, *args, **kwargs)

    monkeypatch.setattr(models_module.np, "zeros", recording_zeros)
    Recommender(kind).fit(ratings, movies)

    assert matrix_shape not in allocated_shapes


@pytest.mark.parametrize("kind", MODELS)
def test_legacy_predict_matches_scores_without_full_catalog_scoring(monkeypatch, frames, kind):
    ratings, movies = frames
    model = Recommender(kind, alpha=0.35).fit(ratings, movies)
    pairs = (
        (51, 400),
        (999, 400),
        (51, 2000),
        (999, 2000),
        (51, -123),
        (999, -123),
    )
    expected = []
    for user_id, movie_id in pairs:
        index = model.item_index.get(movie_id)
        expected.append(model.mean if index is None else float(model.scores(user_id)[index]))

    def reject_full_catalog_scoring(*args, **kwargs):
        pytest.fail("predict() must not call scores() for a single item")

    monkeypatch.setattr(model, "scores", reject_full_catalog_scoring)
    # Scalar and vector paths use the same float64 values and arithmetic; this
    # tolerance permits harmless scalar/vector rounding without hiding score changes.
    for (user_id, movie_id), expected_score in zip(pairs, expected, strict=True):
        assert model.predict(user_id, movie_id) == pytest.approx(
            expected_score, rel=1e-12, abs=1e-12
        )


@pytest.mark.parametrize(
    ("kind", "raw_cf", "clipped_cf"),
    [
        ("svd", -2.0, 1.0),
        ("svd", 7.0, 5.0),
        ("hybrid", -2.0, 1.0),
        ("hybrid", 7.0, 5.0),
    ],
)
def test_scalar_prediction_preserves_svd_clipping_and_hybrid_weighting(
    monkeypatch, frames, kind, raw_cf, clipped_cf
):
    ratings, movies = frames
    alpha = 0.35
    model = Recommender(kind, alpha=alpha).fit(ratings, movies)
    user_row = model.user_index[51]
    item_index = model.item_index[400]
    model.cf[user_row, item_index] = raw_cf

    if kind == "svd":
        expected = clipped_cf
    else:
        content_score = 1 + 4 * model.content[user_row, item_index]
        expected = alpha * clipped_cf + (1 - alpha) * content_score
    vector_score = float(model.scores(51)[item_index])
    assert vector_score == pytest.approx(expected, rel=1e-12, abs=1e-12)

    def reject_full_catalog_scoring(*args, **kwargs):
        pytest.fail("predict() must not call scores() for a single item")

    monkeypatch.setattr(model, "scores", reject_full_catalog_scoring)
    assert model.predict(51, 400) == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_popularity_scalar_prediction_does_not_clip_raw_counts(monkeypatch, frames):
    ratings, movies = frames
    additional_ratings = pd.DataFrame(
        [(user_id, 400, 3, 10) for user_id in range(100, 106)], columns=ratings.columns
    )
    train = pd.concat([ratings, additional_ratings], ignore_index=True)
    model = Recommender("popularity").fit(train, movies)
    expected = float(model.scores(51)[model.item_index[400]])
    assert expected == 8.0

    def reject_full_catalog_scoring(*args, **kwargs):
        pytest.fail("predict() must not call scores() for a single item")

    monkeypatch.setattr(model, "scores", reject_full_catalog_scoring)
    assert model.predict(51, 400) == expected


@pytest.mark.parametrize("kind", MODELS)
def test_holdout_changes_cannot_change_predictions(frames, kind):
    ratings, movies = frames
    train, test = split_interactions(ratings)
    before = Recommender(kind).fit(train, movies).scores(51)
    altered = ratings.copy()
    for row in test.itertuples():
        altered.loc[
            (altered.user_id == row.user_id) & (altered.movie_id == row.movie_id), "rating"
        ] = 1
    altered_train, _ = split_interactions(altered)
    after = Recommender(kind).fit(altered_train, movies).scores(51)
    np.testing.assert_array_equal(before, after)


def test_ranking_and_rating_metrics_by_hand(frames):
    _, movies = frames
    train = pd.DataFrame([(51, 10, 3, 1)], columns=["user_id", "movie_id", "rating", "timestamp"])
    test = pd.DataFrame([(51, 400, 5, 2), (51, 900, 4, 3)], columns=train.columns)
    model = Recommender("global_mean").fit(train, movies)
    # Equal scores rank IDs 70,400,900,2000. One of two relevant items at K=2.
    metrics = evaluate(model, test, k=2)
    assert metrics["precision@2"] == 0.5
    assert metrics["recall@2"] == 0.5
    assert metrics["ndcg@2"] == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))
    assert metrics["rmse"] == pytest.approx(np.sqrt(2.5))
    assert metrics["mae"] == 1.5
    test.rating = 1
    assert evaluate(model, test)["ndcg@10"] is None
    with pytest.raises(ValueError, match="overlap"):
        evaluate(model, train)
    with pytest.raises(ValueError, match="held-out"):
        evaluate(model, test.iloc[:0])


def test_validation_metrics_are_partition_labeled_and_legacy_test_call_is_unchanged(frames):
    ratings, movies = frames
    train, held_out = split_interactions(ratings)
    model = Recommender("item_mean").fit(train, movies)

    test_metrics = evaluate(model, held_out)
    legacy_keyword_metrics = evaluate(model, test=held_out)
    validation_metrics = evaluate(model, held_out, partition="validation")

    assert test_metrics == legacy_keyword_metrics
    assert test_metrics["test_interactions"] == len(held_out)
    assert test_metrics["test_users"] == held_out.user_id.nunique()
    assert validation_metrics["validation_interactions"] == len(held_out)
    assert validation_metrics["validation_users"] == held_out.user_id.nunique()
    assert "test_interactions" not in validation_metrics
    assert "test_users" not in validation_metrics
    for metric in (
        "rmse",
        "mae",
        "ranking_users",
        "precision@10",
        "recall@10",
        "ndcg@10",
    ):
        assert validation_metrics[metric] == test_metrics[metric]

    with pytest.raises(ValueError, match="Train/validation overlap"):
        evaluate(model, train, partition="validation")
    with pytest.raises(ValueError, match="partition"):
        evaluate(model, held_out, partition="train")


@pytest.mark.parametrize("problem", ["duplicate", "missing_movie", "range", "nan", "fractional"])
def test_validation_rejects_bad_data(frames, problem):
    ratings, movies = frames
    if problem == "duplicate":
        ratings = pd.concat([ratings, ratings.iloc[:1]])
    elif problem == "missing_movie":
        movies = movies[movies.movie_id != 10]
    elif problem == "range":
        ratings.loc[0, "rating"] = 6
    elif problem == "nan":
        ratings.loc[0, "rating"] = np.nan
    else:
        ratings = ratings.astype({"user_id": float})
        ratings.loc[0, "user_id"] = 1.5
    with pytest.raises(ValueError):
        validate(ratings, movies)


def test_tiny_catalog_and_invalid_parameters(frames):
    ratings, movies = frames
    tiny = Recommender("hybrid").fit(ratings.iloc[:1], movies.iloc[[1]])
    assert tiny.recommend(51) == []
    assert np.isfinite(tiny.scores(51)).all()
    for fraction in [0, 1, -1]:
        with pytest.raises(ValueError):
            split_interactions(ratings, fraction)
    with pytest.raises(ValueError):
        Recommender(alpha=2)
    with pytest.raises(ValueError):
        tiny.recommend(51, 0)


def test_movielens_loader_and_cli(tmp_path, frames, capsys):
    ratings, movies = frames
    ratings.to_csv(tmp_path / "u.data", sep="\t", header=False, index=False)
    rows = []
    for movie in movies.itertuples():
        rows.append(
            [
                movie.movie_id,
                movie.title + "é",
                "",
                "",
                "",
                *[int(g == movie.genres) for g in GENRES],
            ]
        )
    pd.DataFrame(rows).to_csv(
        tmp_path / "u.item", sep="|", header=False, index=False, encoding="latin-1"
    )
    loaded, catalog = load_movielens(tmp_path)
    assert len(loaded) == 7
    assert catalog.title.str.endswith("é").all()
    output = tmp_path / "nested" / "report.json"
    args = ["--data-dir", str(tmp_path), "--output", str(output), "--user-id", "51"]
    markdown = tmp_path / "summary" / "results.md"
    args.extend(["--markdown", str(markdown)])
    main(args)
    assert "| hybrid |" in markdown.read_text()
    assert "Recommendations for user 51" in markdown.read_text()
    first = json.loads(output.read_text())
    main(args)
    assert first == json.loads(output.read_text())
    assert set(first["models"]) == set(MODELS)
    assert "rmse" not in first["models"]["popularity"]
    assert set(first) == {
        "config",
        "source",
        "environment",
        "data_sha256",
        "train_interactions",
        "test_interactions",
        "cold_test_items",
        "models",
    }
    assert set(first["config"]) == {
        "data_dir",
        "output",
        "markdown",
        "seed",
        "split",
        "test_fraction",
        "k",
        "factors",
        "alpha",
        "relevance_threshold",
        "user_id",
    }
    assert first["config"]["test_fraction"] == 0.2
    assert len(first["data_sha256"]["u.data"]) == 64
    assert set(first["source"]) == {"git_available", "commit", "working_tree_dirty"}
    capsys.readouterr()
