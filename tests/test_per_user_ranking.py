import pandas as pd

from movie_recommender.evaluation import evaluate, per_user_ranking_metrics
from movie_recommender.models import Recommender


def _fixture():
    train = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 3, 3],
            "movie_id": [10, 11, 10, 12, 11, 13],
            "rating": [5.0, 3.0, 4.0, 2.0, 5.0, 4.0],
            "timestamp": [1, 2, 3, 4, 5, 6],
        }
    )
    movies = pd.DataFrame(
        {"movie_id": [10, 11, 12, 13, 14], "title": list("abcde"), "genres": [["Drama"]] * 5}
    )
    validation = pd.DataFrame(
        {
            "user_id": [1, 2, 3, 3],
            "movie_id": [14, 13, 14, 12],
            "rating": [5.0, 1.0, 4.0, 5.0],
            "timestamp": [7, 8, 9, 10],
        }
    )
    return train, movies, validation


def test_per_user_metrics_average_to_evaluate_output():
    train, movies, validation = _fixture()
    model = Recommender(kind="popularity").fit(train, movies)
    rows = per_user_ranking_metrics(model, validation, k=2, relevance_threshold=4)
    summary = evaluate(model, validation, k=2, relevance_threshold=4, partition="validation")
    assert summary["ranking_users"] == len(rows) == 2
    for column, name in enumerate(("precision", "recall", "ndcg")):
        mean = sum(row[column + 1] for row in rows) / len(rows)
        assert abs(mean - summary[f"{name}@2"]) < 1e-12


def test_per_user_rows_exclude_users_without_relevant_items():
    train, movies, validation = _fixture()
    model = Recommender(kind="popularity").fit(train, movies)
    users = [row[0] for row in per_user_ranking_metrics(model, validation, k=2)]
    assert 2 not in users  # user 2's only held-out item has rating 1.0
