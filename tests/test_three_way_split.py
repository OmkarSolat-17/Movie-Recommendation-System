from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from movie_recommender.data import split_train_validation_test


def _history(n_interactions, user_id=1):
    """Build one user's history with movie IDs deliberately opposite to time order."""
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


def test_default_split_is_chronological_and_uses_contiguous_partitions():
    ratings = _history(8, user_id=42).sample(frac=1, random_state=7)

    train, validation, test = split_train_validation_test(ratings)

    assert train.timestamp.tolist() == [1, 2, 3, 4]
    assert validation.timestamp.tolist() == [5, 6]
    assert test.timestamp.tolist() == [7, 8]
    assert train.movie_id.tolist() == [108, 107, 106, 105]
    assert validation.movie_id.tolist() == [104, 103]
    assert test.movie_id.tolist() == [102, 101]


def test_small_histories_follow_the_documented_allocation_policy():
    expected_counts = {
        1: (1, 0, 0),
        2: (1, 0, 1),
        3: (1, 1, 1),
        4: (2, 1, 1),
        5: (3, 1, 1),
    }

    for n_interactions, expected in expected_counts.items():
        train, validation, test = split_train_validation_test(_history(n_interactions))
        assert (len(train), len(validation), len(test)) == expected
        assert train.timestamp.tolist() == list(range(1, expected[0] + 1))
        assert validation.timestamp.tolist() == list(
            range(expected[0] + 1, expected[0] + expected[1] + 1)
        )
        assert test.timestamp.tolist() == list(
            range(expected[0] + expected[1] + 1, n_interactions + 1)
        )


def test_larger_history_uses_ceiling_of_target_holdout_fractions():
    train, validation, test = split_train_validation_test(_history(20))

    assert (len(train), len(validation), len(test)) == (14, 3, 3)
    assert train.timestamp.max() < validation.timestamp.min()
    assert validation.timestamp.max() < test.timestamp.min()


def test_equal_timestamps_are_ordered_by_movie_id():
    ratings = pd.DataFrame(
        {
            "user_id": [7, 7, 7, 7],
            "movie_id": [30, 20, 10, 40],
            "rating": [3, 4, 5, 2],
            "timestamp": [2, 1, 1, 3],
            "row_id": ["later", "tie-high", "tie-low", "last"],
        }
    )

    train, validation, test = split_train_validation_test(ratings)

    assert train.row_id.tolist() == ["tie-low", "tie-high"]
    assert validation.row_id.tolist() == ["later"]
    assert test.row_id.tolist() == ["last"]


def test_holdout_rounding_is_reduced_deterministically_to_keep_training_rows():
    ratings = _history(4)

    # Raw counts would be 4 validation + 1 test; reduce the larger holdout to
    # leave one training row. Equal counts reduce test first, as documented.
    train, validation, test = split_train_validation_test(
        ratings, validation_fraction=0.8, test_fraction=0.1
    )
    assert (len(train), len(validation), len(test)) == (1, 2, 1)

    train, validation, test = split_train_validation_test(
        ratings, validation_fraction=0.4, test_fraction=0.4
    )
    assert train.timestamp.tolist() == [1]
    assert validation.timestamp.tolist() == [2, 3]
    assert test.timestamp.tolist() == [4]


def test_row_conservation_disjointness_training_coverage_and_extra_columns():
    ratings = pd.concat(
        [_history(1, 1), _history(2, 2), _history(3, 3), _history(9, 4)],
        ignore_index=True,
    ).sample(frac=1, random_state=13)
    original = ratings.copy(deep=True)

    train, validation, test = split_train_validation_test(ratings)
    parts = (train, validation, test)
    combined = pd.concat(parts, ignore_index=True)

    assert len(combined) == len(ratings)
    assert combined.row_id.nunique() == len(ratings)
    assert set(combined.row_id) == set(ratings.row_id)
    assert set(train.user_id) == set(ratings.user_id)
    assert all(list(part.columns) == list(ratings.columns) for part in parts)
    for first_index in range(len(parts)):
        for second_index in range(first_index + 1, len(parts)):
            assert set(parts[first_index].row_id).isdisjoint(parts[second_index].row_id)

    pd.testing.assert_frame_equal(
        combined.sort_values("row_id").reset_index(drop=True),
        ratings.sort_values("row_id").reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(ratings, original)

    for user_id in ratings.user_id.unique():
        user_rows = ratings[ratings.user_id == user_id]
        expected_order = user_rows.sort_values(["timestamp", "movie_id"]).row_id.tolist()
        actual_order = pd.concat(
            [part[part.user_id == user_id] for part in parts], ignore_index=True
        ).row_id.tolist()
        assert actual_order == expected_order


def test_results_are_identical_for_repeated_calls_and_shuffled_input():
    ratings = pd.concat([_history(8, 3), _history(5, 1), _history(2, 2)], ignore_index=True)

    first = split_train_validation_test(ratings)
    repeated = split_train_validation_test(ratings)
    shuffled = split_train_validation_test(ratings.sample(frac=1, random_state=91))

    for expected, same, reordered in zip(first, repeated, shuffled, strict=True):
        pd.testing.assert_frame_equal(expected, same)
        pd.testing.assert_frame_equal(expected, reordered)


@pytest.mark.parametrize("bad_fraction", [0, -0.1, np.nan, np.inf, -np.inf])
def test_nonpositive_or_nonfinite_validation_fraction_is_rejected(bad_fraction):
    with pytest.raises(ValueError, match="validation_fraction"):
        split_train_validation_test(_history(5), validation_fraction=bad_fraction)


@pytest.mark.parametrize("bad_fraction", [None, "0.15", True])
def test_nonnumeric_validation_fraction_is_rejected(bad_fraction):
    with pytest.raises(TypeError, match="validation_fraction"):
        split_train_validation_test(_history(5), validation_fraction=bad_fraction)


@pytest.mark.parametrize("bad_fraction", [0, -0.1, np.nan, np.inf, -np.inf])
def test_nonpositive_or_nonfinite_test_fraction_is_rejected(bad_fraction):
    with pytest.raises(ValueError, match="test_fraction"):
        split_train_validation_test(_history(5), test_fraction=bad_fraction)


@pytest.mark.parametrize("bad_fraction", [None, "0.15", False])
def test_nonnumeric_test_fraction_is_rejected(bad_fraction):
    with pytest.raises(TypeError, match="test_fraction"):
        split_train_validation_test(_history(5), test_fraction=bad_fraction)


def test_real_numeric_fraction_types_are_accepted():
    train, validation, test = split_train_validation_test(
        _history(4), validation_fraction=Decimal("0.25"), test_fraction=Decimal("0.25")
    )

    assert (len(train), len(validation), len(test)) == (2, 1, 1)


@pytest.mark.parametrize("fractions", [(0.5, 0.5), (0.7, 0.3), (0.8, 0.4)])
def test_validation_and_test_fractions_must_sum_to_less_than_one(fractions):
    validation_fraction, test_fraction = fractions
    with pytest.raises(ValueError, match="sum to less than 1"):
        split_train_validation_test(
            _history(5),
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
        )


def test_empty_input_is_rejected():
    empty = pd.DataFrame(columns=["user_id", "movie_id", "timestamp"])

    with pytest.raises(ValueError, match="empty"):
        split_train_validation_test(empty)


@pytest.mark.parametrize("missing_column", ["user_id", "movie_id", "timestamp"])
def test_missing_required_columns_are_rejected(missing_column):
    ratings = _history(3).drop(columns=missing_column)

    with pytest.raises(ValueError, match=missing_column):
        split_train_validation_test(ratings)


@pytest.mark.parametrize(
    "timestamps",
    [
        [1, np.inf],
        ["not-a-date", "also-not-a-date"],
        [pd.Timestamp("2025-01-01"), "not-a-date"],
    ],
)
def test_unusable_timestamps_are_rejected(timestamps):
    ratings = _history(2)
    ratings["timestamp"] = timestamps

    with pytest.raises(ValueError, match="timestamp"):
        split_train_validation_test(ratings)


def test_missing_required_values_are_rejected():
    for column in ("user_id", "movie_id", "timestamp"):
        ratings = _history(3)
        ratings.loc[0, column] = np.nan
        with pytest.raises(ValueError, match=column):
            split_train_validation_test(ratings)


def test_exact_ordering_key_ties_are_rejected_as_ambiguous():
    ratings = _history(2)
    ratings.loc[1, ["movie_id", "timestamp"]] = ratings.loc[0, ["movie_id", "timestamp"]]

    with pytest.raises(ValueError, match="ordering keys must be unique"):
        split_train_validation_test(ratings)


def test_object_dtype_numeric_timestamps_are_sorted_numerically():
    ratings = _history(4)
    ratings["timestamp"] = pd.Series([40, 10, 30, 20], dtype=object)
    assert ratings["timestamp"].dtype == object

    train, validation, test = split_train_validation_test(ratings)

    assert train.timestamp.tolist() == [10, 20]
    assert validation.timestamp.tolist() == [30]
    assert test.timestamp.tolist() == [40]


@pytest.mark.parametrize(
    "timestamps",
    [
        [10, pd.Timestamp("2025-01-02"), 20, pd.Timestamp("2025-01-01")],
        [10, "2025-01-02", 20, "2025-01-01"],
    ],
)
def test_mixed_numeric_and_datetime_timestamps_are_rejected(timestamps):
    ratings = _history(4)
    ratings["timestamp"] = pd.Series(timestamps, dtype=object)

    with pytest.raises(ValueError, match="mixed representations are not supported"):
        split_train_validation_test(ratings)


def test_object_dtype_datetime_timestamps_with_different_timezones_are_sorted_by_instant():
    ratings = _history(4)
    ratings["timestamp"] = pd.Series(
        [
            pd.Timestamp("2025-01-01T01:00:00+01:00"),
            pd.Timestamp("2025-01-01T00:30:00+00:00"),
            pd.Timestamp("2025-01-01T02:00:00+02:00"),
            pd.Timestamp("2025-01-01T01:00:00+00:00"),
        ],
        dtype=object,
    )
    assert ratings["timestamp"].dtype == object

    train, validation, test = split_train_validation_test(ratings)

    assert train.movie_id.tolist() == [102, 104]
    assert validation.movie_id.tolist() == [103]
    assert test.movie_id.tolist() == [101]


def test_parseable_datetime_timestamps_are_sorted_chronologically():
    ratings = _history(4)
    ratings["timestamp"] = [
        "2025-01-04T00:00:00Z",
        "2025-01-01T00:00:00Z",
        "2025-01-03T00:00:00Z",
        "2025-01-02T00:00:00Z",
    ]

    train, validation, test = split_train_validation_test(ratings)

    assert train.timestamp.tolist() == ["2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z"]
    assert validation.timestamp.tolist() == ["2025-01-03T00:00:00Z"]
    assert test.timestamp.tolist() == ["2025-01-04T00:00:00Z"]
