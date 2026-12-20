"""MovieLens loading, validation, and deterministic interaction splits."""

import math
from numbers import Number
from pathlib import Path

import numpy as np
import pandas as pd

GENRES = [
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]


def validate(ratings, movies):
    """Fail instead of silently dropping malformed or unmatched interactions."""
    if ratings.empty or movies.empty:
        raise ValueError("Ratings and movie catalog must not be empty")
    if ratings[["user_id", "movie_id", "rating", "timestamp"]].isna().any().any():
        raise ValueError("Ratings contain missing values")
    for frame, columns in ((ratings, ["user_id", "movie_id", "timestamp"]), (movies, ["movie_id"])):
        for column in columns:
            values = frame[column]
            if not np.isfinite(values).all() or not (values % 1 == 0).all():
                raise ValueError(f"{column} must contain finite integer IDs/timestamps")
    if not ratings.rating.between(1, 5).all():
        raise ValueError("Ratings must be finite and between 1 and 5")
    if ratings.duplicated(["user_id", "movie_id"]).any():
        raise ValueError("Duplicate user/movie interactions are not supported")
    if movies.movie_id.duplicated().any() or movies.movie_id.isna().any():
        raise ValueError("Movie IDs must be unique and nonmissing")
    if not set(ratings.movie_id).issubset(set(movies.movie_id)):
        raise ValueError("Ratings reference movies missing from catalog")
    if movies[["title", "genres"]].isna().any().any():
        raise ValueError("Movie titles and genres must be nonmissing")


def load_movielens(path):
    """Read official MovieLens 100K u.data and Latin-1 u.item; no user PII needed."""
    path = Path(path).expanduser()
    ratings = pd.read_csv(
        path / "u.data", sep="\t", header=None, names=["user_id", "movie_id", "rating", "timestamp"]
    )
    movies = pd.read_csv(
        path / "u.item",
        sep="|",
        encoding="latin-1",
        header=None,
        names=["movie_id", "title", "release", "video", "url", *GENRES],
    )
    # Validate before converting flags to strings: otherwise NaN, text, or 2
    # silently become an absent genre, corrupting downstream content profiles.
    if not movies[GENRES].isin([0, 1]).all().all():
        raise ValueError("Genre flags must be nonmissing binary values (0 or 1)")
    movies["genres"] = movies[GENRES].apply(
        lambda row: " ".join(genre for genre in GENRES if row[genre] == 1), axis=1
    )
    movies = movies[["movie_id", "title", "genres"]]
    validate(ratings, movies)
    return ratings, movies


def split_interactions(ratings, test_fraction=0.2, seed=42, strategy="temporal"):
    """Hold out per-user interactions, preserving at least one training observation.

    Single-interaction users remain train-only. Temporal ordering breaks timestamp
    ties by movie ID. Random splitting uses a seeded generator and stable ID order.
    """
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be strictly between 0 and 1")
    if strategy not in {"temporal", "random"}:
        raise ValueError("strategy must be temporal or random")
    rng = np.random.default_rng(seed)
    train, test = [], []
    for _, group in ratings.groupby("user_id", sort=True):
        group = group.sort_values(["timestamp", "movie_id"]).reset_index(drop=True)
        order = np.arange(len(group))
        if strategy == "random":
            order = rng.permutation(order)
        n = min(len(group) - 1, max(1, int(np.ceil(len(group) * test_fraction))))
        train.append(group.iloc[order[:-n]] if n else group)
        test.append(group.iloc[order[-n:]] if n else group.iloc[:0])
    if not train:
        raise ValueError("Cannot split empty ratings")
    return pd.concat(train, ignore_index=True), pd.concat(test, ignore_index=True)


def split_train_validation_test(
    ratings: pd.DataFrame,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split interactions chronologically per user into train, validation, and test.

    The training target is implicit: ``1 - validation_fraction - test_fraction``
    (0.70 by default). Fractions are per-user targets; rounding can change the
    aggregate proportions, which callers should calculate from the returned frames.
    Rows are ordered by timestamp, with movie ID ascending as a
    deterministic tie-breaker. Exact ties on user, timestamp, and movie ID are
    rejected because the specified keys cannot order them deterministically. For
    histories of at least three interactions, the validation and test counts are the
    ceiling of their target fractions times the history length, with at least one in
    each partition. If those counts would leave no training row, the larger holdout
    is reduced one row at a time; ties reduce test first. Histories of one interaction
    are train-only. Histories of two use the earliest row for training and the latest
    for testing, with no validation row. These small-history rules apply regardless
    of the target fractions. With defaults, histories of one through five rows
    allocate as (train, validation, test): (1, 0, 0), (1, 0, 1), (1, 1, 1),
    (2, 1, 1), and (3, 1, 1).

    Returns three DataFrames in train, validation, test order. Original columns are
    preserved, output indexes are reset, and the input DataFrame is not modified.
    """
    if not isinstance(ratings, pd.DataFrame):
        raise TypeError("ratings must be a pandas DataFrame")
    if ratings.empty:
        raise ValueError("Cannot split empty ratings")

    required_columns = ("user_id", "movie_id", "timestamp")
    missing_columns = [column for column in required_columns if column not in ratings.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"ratings is missing required columns: {missing}")
    if ratings.loc[:, required_columns].isna().any().any():
        raise ValueError("user_id, movie_id, and timestamp must not contain missing values")

    def checked_fraction(name: str, value: object) -> float:
        if isinstance(value, (bool, np.bool_, complex, np.complexfloating)) or not isinstance(
            value, Number
        ):
            raise TypeError(f"{name} must be a real numeric fraction")
        try:
            fraction = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite positive number") from exc
        if not math.isfinite(fraction) or fraction <= 0:
            raise ValueError(f"{name} must be a finite positive number")
        return fraction

    validation_fraction = checked_fraction("validation_fraction", validation_fraction)
    test_fraction = checked_fraction("test_fraction", test_fraction)
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction and test_fraction must sum to less than 1")

    timestamps = ratings["timestamp"]
    if pd.api.types.is_bool_dtype(timestamps.dtype) or pd.api.types.is_complex_dtype(
        timestamps.dtype
    ):
        raise ValueError("timestamp must contain finite numeric or datetime-like values")
    timestamp_values = timestamps.to_numpy()
    if any(
        isinstance(value, (bool, np.bool_, complex, np.complexfloating))
        for value in timestamp_values
    ):
        raise ValueError("timestamp must contain finite numeric or datetime-like values")

    if pd.api.types.is_numeric_dtype(timestamps.dtype):
        numeric_timestamps = timestamps
    elif pd.api.types.is_datetime64_any_dtype(timestamps.dtype):
        numeric_timestamps = None
    else:
        numeric_timestamps = pd.to_numeric(timestamps, errors="coerce")
        numeric_mask = numeric_timestamps.notna()
        if numeric_mask.any() and not numeric_mask.all():
            raise ValueError(
                "timestamp values must be consistently numeric or datetime-like; "
                "mixed representations are not supported"
            )
        if not numeric_mask.any():
            numeric_timestamps = None

    if numeric_timestamps is not None:
        try:
            finite_values = numeric_timestamps.to_numpy(dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("timestamp must contain finite numeric values") from exc
        if not np.isfinite(finite_values).all():
            raise ValueError("timestamp must contain finite numeric values")
        timestamp_order = numeric_timestamps.to_numpy()
    else:
        try:
            timestamp_order = pd.to_datetime(
                timestamps, format="mixed", errors="raise", utc=True
            ).to_numpy()
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "timestamp must contain finite numeric or parseable datetime-like values"
            ) from exc

    sort_keys = pd.DataFrame(
        {
            "_user_id": ratings["user_id"].to_numpy(),
            "_timestamp": timestamp_order,
            "_movie_id": ratings["movie_id"].to_numpy(),
            "_position": np.arange(len(ratings)),
        }
    )
    if sort_keys.duplicated(["_user_id", "_timestamp", "_movie_id"]).any():
        raise ValueError("user/timestamp/movie_id ordering keys must be unique")
    try:
        row_order = sort_keys.sort_values(
            ["_user_id", "_timestamp", "_movie_id"], kind="mergesort"
        )["_position"].to_numpy()
    except (TypeError, ValueError) as exc:
        raise ValueError("user_id, timestamp, and movie_id values must be sortable") from exc

    ordered = ratings.iloc[row_order]
    train_parts = []
    validation_parts = []
    test_parts = []
    for _, group in ordered.groupby("user_id", sort=False):
        n_interactions = len(group)
        if n_interactions == 1:
            n_validation = 0
            n_test = 0
        elif n_interactions == 2:
            n_validation = 0
            n_test = 1
        else:
            n_validation = max(1, math.ceil(validation_fraction * n_interactions))
            n_test = max(1, math.ceil(test_fraction * n_interactions))
            while n_validation + n_test > n_interactions - 1:
                if n_validation > n_test:
                    n_validation -= 1
                else:
                    n_test -= 1

        n_train = n_interactions - n_validation - n_test
        train_parts.append(group.iloc[:n_train])
        validation_parts.append(group.iloc[n_train : n_train + n_validation])
        test_parts.append(group.iloc[n_train + n_validation :])

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(validation_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )
