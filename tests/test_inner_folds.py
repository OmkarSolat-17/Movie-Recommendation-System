import hashlib

import pandas as pd
import pytest

from movie_recommender.data import (
    load_movielens_outer_training,
    split_expanding_chronological_folds,
)


def _history(n_interactions, user_id=1):
    return pd.DataFrame(
        {
            "user_id": [user_id] * n_interactions,
            "movie_id": [100 + n_interactions - index for index in range(n_interactions)],
            "rating": [index % 5 + 1 for index in range(n_interactions)],
            "timestamp": list(range(1, n_interactions + 1)),
            "row_id": [f"{user_id}-{index}" for index in range(n_interactions)],
            "source": [f"source-{index}" for index in range(n_interactions)],
        }
    )


def test_expanding_folds_use_expected_prefixes_windows_and_small_history_policy():
    expected = {
        1: ((1, 0, 0), (1, 0, 0), (1, 0, 0)),
        2: ((1, 1, 0), (1, 1, 0), (1, 1, 0)),
        3: ((1, 1, 1), (2, 1, 0), (2, 1, 0)),
        4: ((2, 1, 1), (2, 1, 1), (3, 1, 0)),
        5: ((3, 1, 1), (3, 1, 1), (4, 1, 0)),
        8: ((4, 2, 2), (5, 2, 1), (6, 2, 0)),
        20: ((12, 3, 5), (14, 3, 3), (16, 3, 1)),
        90: ((54, 14, 22), (63, 14, 13), (72, 14, 4)),
        180: ((108, 27, 45), (126, 27, 27), (144, 27, 9)),
    }

    for n_interactions, expected_partitions in expected.items():
        ratings = _history(n_interactions)
        original = ratings.copy(deep=True)
        folds = split_expanding_chronological_folds(ratings)

        assert [fold.fold_id for fold in folds] == [
            "train_60_next_15",
            "train_70_next_15",
            "train_80_next_15",
        ]
        assert len(folds) == 3
        for fold, (n_train, n_validation, n_excluded) in zip(
            folds, expected_partitions, strict=True
        ):
            assert (len(fold.train), len(fold.validation), fold.excluded_interactions) == (
                n_train,
                n_validation,
                n_excluded,
            )
            assert list(fold.train.columns) == list(ratings.columns)
            assert list(fold.validation.columns) == list(ratings.columns)
            assert fold.train.row_id.tolist() == [f"1-{index}" for index in range(n_train)]
            assert fold.validation.row_id.tolist() == [
                f"1-{index}" for index in range(n_train, n_train + n_validation)
            ]
            assert (
                len(fold.train) + len(fold.validation) + fold.excluded_interactions
                == n_interactions
            )

        pd.testing.assert_frame_equal(ratings, original)


def test_inner_folds_sort_timestamp_ties_by_movie_id_and_preserve_extra_columns():
    ratings = pd.DataFrame(
        {
            "user_id": [7, 7, 7, 7],
            "movie_id": [40, 20, 10, 30],
            "rating": [3, 4, 5, 2],
            "timestamp": [2, 1, 1, 3],
            "row_id": ["later", "tie-high", "tie-low", "last"],
            "payload": ["d", "b", "a", "c"],
        }
    ).sample(frac=1, random_state=31)

    fold = split_expanding_chronological_folds(ratings)[0]

    assert fold.train.row_id.tolist() == ["tie-low", "tie-high"]
    assert fold.validation.row_id.tolist() == ["later"]
    assert fold.excluded_interactions == 1
    assert list(fold.train.columns) == list(ratings.columns)
    assert list(fold.validation.columns) == list(ratings.columns)


def test_inner_fold_split_rejects_ambiguous_keys_duplicate_movies_and_bad_input():
    duplicate_keys = _history(3)
    duplicate_keys.loc[1, ["movie_id", "timestamp"]] = duplicate_keys.loc[
        0, ["movie_id", "timestamp"]
    ]
    with pytest.raises(ValueError, match="duplicate user/movie"):
        split_expanding_chronological_folds(duplicate_keys)

    missing_timestamp = _history(3).drop(columns="timestamp")
    with pytest.raises(ValueError, match="timestamp"):
        split_expanding_chronological_folds(missing_timestamp)

    with pytest.raises(ValueError, match="empty"):
        split_expanding_chronological_folds(_history(1).iloc[:0])

    with pytest.raises(TypeError, match="pandas DataFrame"):
        split_expanding_chronological_folds([])


def test_outer_training_loader_does_not_parse_held_out_rating_values(tmp_path):
    data_path = tmp_path / "u.data"
    lines = [
        b"1\t10\t4\t10\n",
        b"1\t20\t2\t20\n",
        b"1\t30\tNOT_A_RATING\t30\n",
        b"1\t40\tALSO_NOT_A_RATING\t40\n",
    ]
    data_path.write_bytes(b"".join(lines))

    train, fingerprint = load_movielens_outer_training(data_path)

    assert train[["user_id", "movie_id", "rating", "timestamp"]].to_records(
        index=False
    ).tolist() == [
        (1, 10, 4.0, 10),
        (1, 20, 2.0, 20),
    ]
    assert fingerprint == hashlib.sha256(b"".join(lines[:2])).hexdigest()
    assert set(train.movie_id) == {10, 20}


def test_outer_training_loader_fails_if_an_outer_training_rating_is_invalid(tmp_path):
    data_path = tmp_path / "u.data"
    data_path.write_text(
        "1\t10\tNOT_A_RATING\t10\n1\t20\t2\t20\n1\t30\t3\t30\n1\t40\t4\t40\n",
        encoding="ascii",
    )

    with pytest.raises(ValueError, match="Invalid outer-training rating"):
        load_movielens_outer_training(data_path)
