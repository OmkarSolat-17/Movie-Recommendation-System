import hashlib

import pandas as pd
import pytest

from movie_recommender.data import (
    GENRES,
    load_movielens_catalog,
    load_movielens_outer_train_validation,
    split_train_validation_metadata,
    split_train_validation_test,
)


def _u_data(lines, tmp_path):
    path = tmp_path / "u.data"
    path.write_bytes(b"".join(lines))
    return path


def test_metadata_split_matches_existing_outer_train_validation_partitions():
    metadata = pd.DataFrame(
        {
            "user_id": [2, 1, 1, 2, 1, 2, 1, 2],
            "movie_id": [80, 40, 20, 70, 30, 60, 10, 50],
            "timestamp": [4, 4, 2, 3, 3, 2, 1, 1],
            "source_row": list("abcdefgh"),
        }
    )

    expected_train, expected_validation, _ = split_train_validation_test(metadata)
    train, validation = split_train_validation_metadata(metadata)

    pd.testing.assert_frame_equal(train, expected_train)
    pd.testing.assert_frame_equal(validation, expected_validation)
    assert "rating" not in train.columns
    assert "rating" not in validation.columns


def test_safe_outer_loader_does_not_parse_test_rating_values(tmp_path):
    lines = [
        b"1\t30\t5\t30\n",
        b"1\t10\t4\t10\n",
        b"1\t40\tNOT_A_TEST_RATING\t40\n",
        b"1\t20\t3\t20\n",
    ]
    path = _u_data(lines, tmp_path)

    train, validation, fingerprints = load_movielens_outer_train_validation(path)

    assert train.movie_id.tolist() == [10, 20]
    assert validation.movie_id.tolist() == [30]
    assert set(train.movie_id).isdisjoint(validation.movie_id)
    assert 40 not in set(train.movie_id) | set(validation.movie_id)
    assert fingerprints == {
        "outer_training_sha256": hashlib.sha256(lines[1] + lines[3]).hexdigest(),
        "outer_validation_sha256": hashlib.sha256(lines[0]).hexdigest(),
    }


def test_safe_outer_loader_rejects_invalid_train_or_validation_ratings(tmp_path):
    lines = [
        b"1\t10\t4\t10\n",
        b"1\t20\t3\t20\n",
        b"1\t30\tBAD_VALIDATION_RATING\t30\n",
        b"1\t40\tNOT_A_TEST_RATING\t40\n",
    ]
    path = _u_data(lines, tmp_path)

    with pytest.raises(ValueError, match="Invalid train/validation rating"):
        load_movielens_outer_train_validation(path)


def test_catalog_loader_reads_static_catalog_without_loading_ratings(tmp_path):
    catalog_row = [10, "A Film", "", "", "", *([0] * len(GENRES))]
    pd.DataFrame([catalog_row]).to_csv(
        tmp_path / "u.item", sep="|", header=False, index=False, encoding="latin-1"
    )

    catalog = load_movielens_catalog(tmp_path)

    assert catalog[["movie_id", "title", "genres"]].to_records(index=False).tolist() == [
        (10, "A Film", "")
    ]
