"""MovieLens loading, validation, and deterministic interaction splits."""

import hashlib
import math
from dataclasses import dataclass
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


def _read_movielens_catalog(path: Path) -> pd.DataFrame:
    """Read and normalize only the static MovieLens movie catalog."""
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
    return movies[["movie_id", "title", "genres"]]


def load_movielens_catalog(path) -> pd.DataFrame:
    """Read the static catalog without opening or parsing ``u.data``."""
    path = Path(path).expanduser()
    movies = _read_movielens_catalog(path)
    if movies.empty:
        raise ValueError("Movie catalog must not be empty")
    if movies.movie_id.isna().any() or movies.movie_id.duplicated().any():
        raise ValueError("Movie IDs must be unique and nonmissing")
    movie_ids = movies.movie_id.to_numpy()
    if not np.isfinite(movie_ids).all() or not (movie_ids % 1 == 0).all():
        raise ValueError("movie_id must contain finite integer IDs")
    if movies[["title", "genres"]].isna().any().any():
        raise ValueError("Movie titles and genres must be nonmissing")
    return movies


def load_movielens(path):
    """Read official MovieLens 100K u.data and Latin-1 u.item; no user PII needed."""
    path = Path(path).expanduser()
    ratings = pd.read_csv(
        path / "u.data", sep="\t", header=None, names=["user_id", "movie_id", "rating", "timestamp"]
    )
    movies = _read_movielens_catalog(path)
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


def _order_chronologically(ratings: pd.DataFrame) -> pd.DataFrame:
    """Apply the shared timestamp-then-movie ordering and tie validation."""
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
    return ratings.iloc[row_order]


def _outer_partition_counts(
    n_interactions: int, validation_fraction: float, test_fraction: float
) -> tuple[int, int, int]:
    """Return the existing per-user train/validation/test counts."""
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
    return n_train, n_validation, n_test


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

    ordered = _order_chronologically(ratings)
    train_parts = []
    validation_parts = []
    test_parts = []
    for _, group in ordered.groupby("user_id", sort=False):
        n_train, n_validation, _n_test = _outer_partition_counts(
            len(group), validation_fraction, test_fraction
        )
        train_parts.append(group.iloc[:n_train])
        validation_parts.append(group.iloc[n_train : n_train + n_validation])
        test_parts.append(group.iloc[n_train + n_validation :])

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(validation_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )


def split_train_validation_metadata(
    metadata: pd.DataFrame,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split metadata into the existing outer train and validation prefixes only.

    The test slice is used only to determine the same per-user boundary counts as
    :func:`split_train_validation_test`; it is never materialized or returned. This
    helper is intended for workflows that must not load test rating values.
    """
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a pandas DataFrame")
    if metadata.empty:
        raise ValueError("Cannot split empty metadata")
    required_columns = ("user_id", "movie_id", "timestamp")
    missing_columns = [column for column in required_columns if column not in metadata.columns]
    if missing_columns:
        raise ValueError(f"metadata is missing required columns: {', '.join(missing_columns)}")
    if metadata.loc[:, required_columns].isna().any().any():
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

    ordered = _order_chronologically(metadata)
    train_parts = []
    validation_parts = []
    for _, group in ordered.groupby("user_id", sort=False):
        n_train, n_validation, _ = _outer_partition_counts(
            len(group), validation_fraction, test_fraction
        )
        train_parts.append(group.iloc[:n_train])
        validation_parts.append(group.iloc[n_train : n_train + n_validation])
    return pd.concat(train_parts, ignore_index=True), pd.concat(validation_parts, ignore_index=True)


@dataclass(frozen=True)
class InnerChronologicalFold:
    """One outer-training-only expanding fold with excluded later-row count."""

    fold_id: str
    train_fraction: float
    validation_fraction: float
    train: pd.DataFrame
    validation: pd.DataFrame
    excluded_interactions: int


def split_expanding_chronological_folds(
    outer_train: pd.DataFrame,
) -> tuple[InnerChronologicalFold, ...]:
    """Create 60/70/80-percent per-user chronological training prefixes.

    Each validation window is the next target 15 percent of that user's history
    within ``outer_train``. For histories of one row, that row is train-only. For
    histories of two or more rows, the training prefix is ``floor(fraction * n)``
    clipped to leave at least one validation row and at least one training row;
    validation receives ``ceil(0.15 * n)`` rows, clipped to the remaining history.
    Every still-later row is excluded from both partitions. Timestamp ties are
    ordered by ascending movie ID, exactly as in
    :func:`split_train_validation_test`.

    Original columns and values are preserved, output indexes are reset, and the
    input frame is not modified.
    """
    if not isinstance(outer_train, pd.DataFrame):
        raise TypeError("outer_train must be a pandas DataFrame")
    if outer_train.empty:
        raise ValueError("Cannot split empty outer-training ratings")
    required_columns = ("user_id", "movie_id", "timestamp")
    missing_columns = [column for column in required_columns if column not in outer_train.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"outer_train is missing required columns: {missing}")
    if outer_train.loc[:, required_columns].isna().any().any():
        raise ValueError("user_id, movie_id, and timestamp must not contain missing values")
    if outer_train.duplicated(["user_id", "movie_id"]).any():
        raise ValueError("Outer-training ratings contain duplicate user/movie interactions")

    ordered = _order_chronologically(outer_train)
    folds = []
    validation_fraction = 0.15
    for train_fraction, train_numerator, train_denominator in (
        (0.60, 3, 5),
        (0.70, 7, 10),
        (0.80, 4, 5),
    ):
        train_parts = []
        validation_parts = []
        excluded_interactions = 0
        for _, group in ordered.groupby("user_id", sort=False):
            n_interactions = len(group)
            if n_interactions == 1:
                n_train = 1
                n_validation = 0
            else:
                n_train = max(
                    1,
                    min(
                        n_interactions - 1,
                        train_numerator * n_interactions // train_denominator,
                    ),
                )
                n_validation = min(
                    n_interactions - n_train,
                    max(1, (3 * n_interactions + 19) // 20),
                )
            validation_end = n_train + n_validation
            train_parts.append(group.iloc[:n_train])
            validation_parts.append(group.iloc[n_train:validation_end])
            excluded_interactions += n_interactions - validation_end

        folds.append(
            InnerChronologicalFold(
                fold_id=f"train_{int(train_fraction * 100):02d}_next_15",
                train_fraction=train_fraction,
                validation_fraction=validation_fraction,
                train=pd.concat(train_parts, ignore_index=True),
                validation=pd.concat(validation_parts, ignore_index=True),
                excluded_interactions=excluded_interactions,
            )
        )
    return tuple(folds)


def load_movielens_outer_train_validation(
    path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Load outer train and validation ratings without parsing test rating values.

    A metadata-only pass over user, movie, and timestamp fields reconstructs the
    exact existing per-user 70/15/15 split. The test slice is never materialized.
    In the raw-row pass, rating bytes are converted only for train/validation keys;
    the returned fingerprints cover only those selected rows. No whole-file hash
    is produced because it would read test rating bytes into the fingerprint.
    """
    path = Path(path).expanduser()
    metadata = pd.read_csv(
        path,
        sep="\t",
        header=None,
        usecols=[0, 1, 3],
        dtype={0: "int64", 1: "int64", 3: "int64"},
    )
    metadata.columns = ["user_id", "movie_id", "timestamp"]
    if metadata.duplicated(["user_id", "movie_id"]).any():
        raise ValueError("MovieLens ratings contain duplicate user/movie interactions")
    train_metadata, validation_metadata = split_train_validation_metadata(metadata)

    def key_set(frame):
        return {
            (int(user_id), int(movie_id), int(timestamp))
            for user_id, movie_id, timestamp in frame.itertuples(index=False, name=None)
        }

    train_keys = key_set(train_metadata)
    validation_keys = key_set(validation_metadata)
    if train_keys.intersection(validation_keys):
        raise ValueError("Outer train and validation metadata overlap")

    train_records = []
    validation_records = []
    found_train_keys = set()
    found_validation_keys = set()
    train_digest = hashlib.sha256()
    validation_digest = hashlib.sha256()
    with path.open("rb") as source:
        for line_number, line in enumerate(source, start=1):
            first_tab = line.find(b"\t")
            second_tab = line.find(b"\t", first_tab + 1)
            third_tab = line.find(b"\t", second_tab + 1)
            if min(first_tab, second_tab, third_tab) < 0:
                raise ValueError(f"Malformed MovieLens u.data row at line {line_number}")
            try:
                user_id = int(line[:first_tab])
                movie_id = int(line[first_tab + 1 : second_tab])
                timestamp = int(line[third_tab + 1 :].strip())
            except ValueError as exc:
                raise ValueError(f"Malformed MovieLens u.data key at line {line_number}") from exc
            key = (user_id, movie_id, timestamp)
            if key not in train_keys and key not in validation_keys:
                continue
            try:
                rating = float(line[second_tab + 1 : third_tab])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid train/validation rating at MovieLens u.data line {line_number}"
                ) from exc
            if not math.isfinite(rating) or not 1 <= rating <= 5:
                raise ValueError(
                    "Train/validation ratings must be finite and in [1, 5] "
                    f"at MovieLens u.data line {line_number}"
                )
            if key in train_keys:
                if key in found_train_keys:
                    raise ValueError(f"Duplicate outer-training key at line {line_number}")
                train_records.append((user_id, movie_id, rating, timestamp))
                found_train_keys.add(key)
                train_digest.update(line)
            else:
                if key in found_validation_keys:
                    raise ValueError(f"Duplicate outer-validation key at line {line_number}")
                validation_records.append((user_id, movie_id, rating, timestamp))
                found_validation_keys.add(key)
                validation_digest.update(line)

    if found_train_keys != train_keys:
        raise ValueError("Could not recover every outer-training interaction from MovieLens u.data")
    if found_validation_keys != validation_keys:
        raise ValueError(
            "Could not recover every outer-validation interaction from MovieLens u.data"
        )
    columns = ["user_id", "movie_id", "rating", "timestamp"]
    ordering = ["user_id", "timestamp", "movie_id"]
    train = pd.DataFrame(train_records, columns=columns).sort_values(ordering, kind="mergesort")
    validation = pd.DataFrame(validation_records, columns=columns).sort_values(
        ordering, kind="mergesort"
    )
    train.reset_index(drop=True, inplace=True)
    validation.reset_index(drop=True, inplace=True)
    return (
        train,
        validation,
        {
            "outer_training_sha256": train_digest.hexdigest(),
            "outer_validation_sha256": validation_digest.hexdigest(),
        },
    )


def load_movielens_outer_training(path: str | Path) -> tuple[pd.DataFrame, str]:
    """Read only ratings assigned to the current chronological outer training set.

    The MovieLens ``u.data`` rating column is intentionally omitted while the
    existing 70/15/15 per-user outer split is reconstructed from user, movie, and
    timestamp metadata. In a second pass, the rating field is parsed only for rows
    assigned to outer training. Later/held-out rating values are never converted or
    returned to the caller. The SHA-256 digest is over the exact selected raw rows
    in source-file order.
    """
    path = Path(path).expanduser()
    metadata = pd.read_csv(
        path,
        sep="\t",
        header=None,
        usecols=[0, 1, 3],
        dtype={0: "int64", 1: "int64", 3: "int64"},
    )
    metadata.columns = ["user_id", "movie_id", "timestamp"]
    outer_train_keys = split_train_validation_test(metadata)[0]
    train_keys = {
        (int(user_id), int(movie_id), int(timestamp))
        for user_id, movie_id, timestamp in outer_train_keys.itertuples(index=False, name=None)
    }

    records = []
    found_keys = set()
    training_digest = hashlib.sha256()
    with path.open("rb") as source:
        for line_number, line in enumerate(source, start=1):
            first_tab = line.find(b"\t")
            second_tab = line.find(b"\t", first_tab + 1)
            third_tab = line.find(b"\t", second_tab + 1)
            if min(first_tab, second_tab, third_tab) < 0:
                raise ValueError(f"Malformed MovieLens u.data row at line {line_number}")
            try:
                user_id = int(line[:first_tab])
                movie_id = int(line[first_tab + 1 : second_tab])
                timestamp = int(line[third_tab + 1 :].strip())
            except ValueError as exc:
                raise ValueError(f"Malformed MovieLens u.data key at line {line_number}") from exc
            key = (user_id, movie_id, timestamp)
            if key not in train_keys:
                continue
            if key in found_keys:
                raise ValueError(f"Duplicate MovieLens outer-training key at line {line_number}")
            try:
                rating = float(line[second_tab + 1 : third_tab])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid outer-training rating at MovieLens u.data line {line_number}"
                ) from exc
            if not math.isfinite(rating) or not 1 <= rating <= 5:
                raise ValueError(
                    f"Outer-training rating must be finite and in [1, 5] at line {line_number}"
                )
            records.append((user_id, movie_id, rating, timestamp))
            found_keys.add(key)
            training_digest.update(line)

    if found_keys != train_keys:
        raise ValueError("Could not recover every outer-training interaction from MovieLens u.data")
    ratings = pd.DataFrame(records, columns=["user_id", "movie_id", "rating", "timestamp"])
    if ratings.duplicated(["user_id", "movie_id"]).any():
        raise ValueError("MovieLens outer-training data contain duplicate user/movie interactions")
    return ratings, training_digest.hexdigest()
