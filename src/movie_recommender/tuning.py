"""Inner-fold evaluation and leakage-aware tuning for explicit-feedback MF."""

import math
import statistics
import sys
import time
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from .data import InnerChronologicalFold
from .explicit_mf import ExplicitMF, ExplicitMFConfig

FACTOR_GRID = (10, 20, 40)
LEARNING_RATE_GRID = (0.002, 0.005)
LAMBDA_BIAS_GRID = (0.01, 0.05)
LAMBDA_FACTOR_GRID = (0.02, 0.1)
SEED = 42
MAX_EPOCHS = 50
PATIENCE = 5
RANKING_K = 10
RELEVANCE_THRESHOLD = 4


@dataclass(frozen=True)
class RankingCohort:
    """Compact full-catalog cohort with lazily materialized mask compatibility."""

    user_ids: tuple
    catalog_movie_ids: np.ndarray
    seen_item_positions: tuple[np.ndarray, ...]
    relevant_item_positions: tuple[np.ndarray, ...]
    candidate_counts: np.ndarray
    relevant_counts: np.ndarray

    @property
    def candidate_mask(self) -> np.ndarray:
        """Materialize the legacy candidate mask without retaining it on the cohort."""
        mask = np.ones((len(self.user_ids), len(self.catalog_movie_ids)), dtype=bool)
        for row, seen_positions in enumerate(self.seen_item_positions):
            mask[row, seen_positions] = False
        return mask

    @property
    def relevant_mask(self) -> np.ndarray:
        """Materialize the legacy relevant mask without retaining it on the cohort."""
        mask = np.zeros((len(self.user_ids), len(self.catalog_movie_ids)), dtype=bool)
        for row, relevant_positions in enumerate(self.relevant_item_positions):
            mask[row, relevant_positions] = True
        return mask


@dataclass(frozen=True)
class EpochObservation:
    """One post-epoch objective, validation checkpoint, and timing observation."""

    epoch: int
    training_objective: float | None
    training_seconds: float
    evaluation_seconds: float
    objective_seconds: float
    rmse: float
    ndcg_at_10: float


@dataclass(frozen=True)
class FoldTuningResult:
    """Best checkpoint and cost summary for one configuration/fold pair."""

    fold_id: str
    config: ExplicitMFConfig
    best_epoch: int
    epochs_run: int
    best_ndcg_at_10: float
    best_rmse: float
    ranking_users: int
    total_training_seconds: float
    total_evaluation_seconds: float
    parameter_array_bytes: int
    parameter_array_bytes_by_name: dict[str, int]
    history: tuple[EpochObservation, ...] = ()


@dataclass(frozen=True)
class ConfigurationSummary:
    """Three-fold aggregate used by the deterministic configuration selector."""

    config: ExplicitMFConfig
    fold_results: tuple[FoldTuningResult, ...]
    mean_ndcg_at_10: float
    sample_std_ndcg_at_10: float
    mean_rmse: float


class FullCatalogEvaluator:
    """Evaluate clipped rating RMSE and macro NDCG over unseen catalog items."""

    def __init__(
        self,
        fold: InnerChronologicalFold,
        catalog_movie_ids,
        *,
        k: int = RANKING_K,
        relevance_threshold: int = RELEVANCE_THRESHOLD,
    ):
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if (
            isinstance(relevance_threshold, bool)
            or not isinstance(relevance_threshold, int)
            or not 1 <= relevance_threshold <= 5
        ):
            raise ValueError("relevance_threshold must be an integer in [1, 5]")
        for name, frame in (("train", fold.train), ("validation", fold.validation)):
            missing = [
                column
                for column in ("user_id", "movie_id", "rating")
                if column not in frame.columns
            ]
            if missing:
                raise ValueError(f"Fold {name} is missing required columns: {', '.join(missing)}")
            if frame.duplicated(["user_id", "movie_id"]).any():
                raise ValueError(f"Fold {name} contains duplicate user/movie interactions")

        train_pairs = set(zip(fold.train["user_id"], fold.train["movie_id"], strict=True))
        validation_pairs = set(
            zip(fold.validation["user_id"], fold.validation["movie_id"], strict=True)
        )
        overlap_count = len(train_pairs.intersection(validation_pairs))
        if overlap_count:
            raise ValueError(
                f"Fold {fold.fold_id} has train/validation overlap: {overlap_count} shared "
                "(user_id, movie_id) pair(s)"
            )

        try:
            catalog = np.asarray(sorted(set(catalog_movie_ids)))
        except (TypeError, ValueError) as exc:
            raise ValueError("Catalog movie IDs must be unique and consistently sortable") from exc
        if catalog.size == 0:
            raise ValueError("The recommendation catalog must not be empty")

        validation_ratings = self._checked_rating_values(fold.validation, "validation")
        self.fold_id = fold.fold_id
        self.k = k
        self.validation = fold.validation.reset_index(drop=True).copy()
        self.validation["rating"] = validation_ratings
        self._validation_ratings = validation_ratings
        self._catalog_movie_ids = catalog
        self._catalog_position = {
            movie_id: position for position, movie_id in enumerate(catalog.tolist())
        }
        self.cohort = self._build_cohort(fold, relevance_threshold)

    @staticmethod
    def _checked_rating_values(frame: pd.DataFrame, label: str) -> np.ndarray:
        try:
            values = pd.to_numeric(frame["rating"], errors="raise").to_numpy(dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Fold {label} ratings must be finite numeric values in [1, 5]"
            ) from exc
        if not np.isfinite(values).all() or not ((values >= 1) & (values <= 5)).all():
            raise ValueError(f"Fold {label} ratings must be finite numeric values in [1, 5]")
        return values

    @staticmethod
    def _map_ids(values, index: dict) -> np.ndarray:
        return np.fromiter(
            (index.get(value, -1) for value in values), dtype=np.int64, count=len(values)
        )

    def _build_cohort(
        self, fold: InnerChronologicalFold, relevance_threshold: int
    ) -> RankingCohort:
        seen_by_user = {
            user_id: set(group["movie_id"])
            for user_id, group in fold.train.groupby("user_id", sort=False)
        }
        relevant_by_user = {}
        for user_id, group in self.validation.groupby("user_id", sort=True):
            relevant = set(group.loc[group["rating"] >= relevance_threshold, "movie_id"])
            if relevant:
                relevant_by_user[user_id] = relevant

        eligible = []
        candidate_counts = []
        seen_item_positions = []
        relevant_item_positions = []
        for user_id in sorted(relevant_by_user):
            relevant = relevant_by_user[user_id]
            missing = relevant.difference(self._catalog_position)
            if missing:
                raise ValueError(
                    f"Fold {fold.fold_id} has relevant validation items absent from the catalog"
                )
            seen = seen_by_user.get(user_id, set())
            if relevant.intersection(seen):
                raise ValueError(
                    f"Fold {fold.fold_id} has relevant validation items already seen in training"
                )
            n_candidates = sum(movie_id not in seen for movie_id in self._catalog_movie_ids)
            if n_candidates:
                eligible.append(user_id)
                candidate_counts.append(n_candidates)

                seen_positions = np.fromiter(
                    (
                        self._catalog_position[movie_id]
                        for movie_id in seen
                        if movie_id in self._catalog_position
                    ),
                    dtype=np.int64,
                )
                seen_positions.sort()
                relevant_positions = np.fromiter(
                    (self._catalog_position[movie_id] for movie_id in relevant),
                    dtype=np.int64,
                    count=len(relevant),
                )
                relevant_positions.sort()
                seen_item_positions.append(seen_positions)
                relevant_item_positions.append(relevant_positions)

        if not eligible:
            raise ValueError(
                f"Fold {fold.fold_id} has no eligible ranking users; each fold requires at least "
                "one user with a validation rating >= 4 and one unseen catalog candidate"
            )

        return RankingCohort(
            user_ids=tuple(eligible),
            catalog_movie_ids=self._catalog_movie_ids.copy(),
            seen_item_positions=tuple(seen_item_positions),
            relevant_item_positions=tuple(relevant_item_positions),
            candidate_counts=np.asarray(candidate_counts, dtype=np.int64),
            relevant_counts=np.fromiter(
                (len(positions) for positions in relevant_item_positions),
                dtype=np.int64,
                count=len(relevant_item_positions),
            ),
        )

    def evaluate(self, model: ExplicitMF) -> tuple[float, float]:
        """Return validation RMSE and macro NDCG@k; no outer holdout is accepted."""
        if not isinstance(model, ExplicitMF):
            raise TypeError("model must be an ExplicitMF instance")
        model._require_fitted()

        user_rows = self._map_ids(self.validation["user_id"].to_numpy(), model.user_index)
        item_rows = self._map_ids(self.validation["movie_id"].to_numpy(), model.item_index)
        raw_predictions = np.full(len(self.validation), model.mean, dtype=np.float64)
        known_users = user_rows >= 0
        known_items = item_rows >= 0
        raw_predictions[known_users] += model.user_bias[user_rows[known_users]]
        raw_predictions[known_items] += model.item_bias[item_rows[known_items]]
        known_pairs = known_users & known_items
        if known_pairs.any():
            raw_predictions[known_pairs] += np.einsum(
                "ij,ij->i",
                model.user_factors[user_rows[known_pairs]],
                model.item_factors[item_rows[known_pairs]],
            )
        if not np.isfinite(raw_predictions).all():
            raise FloatingPointError("ExplicitMF produced a non-finite validation prediction")
        # Reuse the prediction buffer through the same clip-residual-square sequence.
        np.clip(raw_predictions, 1.0, 5.0, out=raw_predictions)
        np.subtract(raw_predictions, self._validation_ratings, out=raw_predictions)
        np.power(raw_predictions, 2, out=raw_predictions)
        rmse = float(np.sqrt(np.mean(raw_predictions)))

        cohort_user_rows = self._map_ids(self.cohort.user_ids, model.user_index)
        catalog_item_rows = self._map_ids(self.cohort.catalog_movie_ids, model.item_index)
        unknown_cohort_users = cohort_user_rows < 0
        unknown_catalog_items = catalog_item_rows < 0

        # Gather directly into the arrays needed by matmul, then zero unknown IDs;
        # this avoids separate zero-filled arrays plus masked gather temporaries.
        user_factors = model.user_factors[cohort_user_rows]
        user_factors[unknown_cohort_users] = 0.0
        user_bias = model.user_bias[cohort_user_rows]
        user_bias[unknown_cohort_users] = 0.0
        item_factors = model.item_factors[catalog_item_rows]
        item_factors[unknown_catalog_items] = 0.0
        item_bias = model.item_bias[catalog_item_rows]
        item_bias[unknown_catalog_items] = 0.0

        scores = user_factors @ item_factors.T
        scores += model.mean
        scores += user_bias[:, None]
        scores += item_bias[None, :]
        candidate_row_mask = np.ones(len(self.cohort.catalog_movie_ids), dtype=bool)
        candidate_finiteness = np.empty_like(candidate_row_mask)
        for row, seen_positions in enumerate(self.cohort.seen_item_positions):
            candidate_row_mask.fill(True)
            candidate_row_mask[seen_positions] = False
            candidate_finiteness.fill(True)
            np.isfinite(scores[row], out=candidate_finiteness, where=candidate_row_mask)
            if not candidate_finiteness.all():
                raise FloatingPointError("ExplicitMF produced a non-finite recommendation score")
        for row, seen_positions in enumerate(self.cohort.seen_item_positions):
            scores[row, seen_positions] = -np.inf

        # The catalog is sorted by movie ID. Negate in place to avoid a full score
        # copy, then retain the legacy stable descending-score full-catalog sort.
        np.negative(scores, out=scores)
        ranked_columns = np.argsort(scores, axis=1, kind="stable")[:, : self.k]
        hits = np.empty(ranked_columns.shape, dtype=bool)
        for row, relevant_positions in enumerate(self.cohort.relevant_item_positions):
            hits[row] = np.isin(ranked_columns[row], relevant_positions)
        discounts = 1.0 / np.log2(np.arange(self.k, dtype=np.float64) + 2.0)
        dcg = hits @ discounts[: hits.shape[1]]
        ideal_lengths = np.minimum(self.k, self.cohort.relevant_counts)
        idcg = np.fromiter(
            (discounts[:length].sum() for length in ideal_lengths),
            dtype=np.float64,
            count=len(ideal_lengths),
        )
        ndcg_at_k = float(np.mean(dcg / idcg))
        if not math.isfinite(rmse) or not math.isfinite(ndcg_at_k):
            raise FloatingPointError("Validation metrics must be finite")
        return rmse, ndcg_at_k


def build_configuration_grid() -> tuple[ExplicitMFConfig, ...]:
    """Return the canonical 24-setting grid using WP1's remaining defaults."""
    return tuple(
        ExplicitMFConfig(
            n_factors=n_factors,
            learning_rate=learning_rate,
            lambda_bias=lambda_bias,
            lambda_factor=lambda_factor,
            epochs=MAX_EPOCHS,
            seed=SEED,
        )
        for n_factors, learning_rate, lambda_bias, lambda_factor in product(
            FACTOR_GRID, LEARNING_RATE_GRID, LAMBDA_BIAS_GRID, LAMBDA_FACTOR_GRID
        )
    )


def checkpoint_is_better(
    ndcg_at_10: float, rmse: float, best_ndcg_at_10: float | None, best_rmse: float | None
) -> bool:
    """Compare checkpoints by NDCG, then RMSE on exact NDCG ties.

    An exact tie on both metrics retains the earlier checkpoint.
    """
    if best_ndcg_at_10 is None:
        return True
    if ndcg_at_10 > best_ndcg_at_10:
        return True
    return ndcg_at_10 == best_ndcg_at_10 and rmse < best_rmse


def fit_configuration_on_fold(
    fold: InnerChronologicalFold,
    evaluator: FullCatalogEvaluator,
    config: ExplicitMFConfig,
    *,
    max_epochs: int | None = None,
    patience: int = PATIENCE,
    record_curve: bool = False,
) -> FoldTuningResult:
    """Fit from scratch, score every epoch, and stop after ``patience`` stale epochs."""
    if evaluator.fold_id != fold.fold_id:
        raise ValueError("Evaluator and fold IDs do not match")
    if not isinstance(config, ExplicitMFConfig):
        raise TypeError("config must be an ExplicitMFConfig")
    if max_epochs is None:
        max_epochs = config.epochs
    if isinstance(max_epochs, bool) or not isinstance(max_epochs, int) or max_epochs < 1:
        raise ValueError("max_epochs must be a positive integer")
    if max_epochs > config.epochs:
        raise ValueError("max_epochs must not exceed the configuration epoch limit")
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < 1:
        raise ValueError("patience must be a positive integer")

    model = ExplicitMF(config)
    best_epoch = 0
    best_ndcg_at_10 = None
    best_rmse = None
    stale_epochs = 0
    total_training_seconds = 0.0
    total_evaluation_seconds = 0.0
    history = []
    parameter_bytes_by_name = {}

    for epoch in range(1, max_epochs + 1):
        train_started = time.perf_counter()
        if epoch == 1:
            model.fit(fold.train, epochs=1)
            parameter_bytes_by_name = {
                "user_factors": int(model.user_factors.nbytes),
                "item_factors": int(model.item_factors.nbytes),
                "user_bias": int(model.user_bias.nbytes),
                "item_bias": int(model.item_bias.nbytes),
            }
        else:
            model.continue_training(epochs=1)
        training_seconds = time.perf_counter() - train_started
        total_training_seconds += training_seconds

        evaluation_started = time.perf_counter()
        rmse, ndcg_at_10 = evaluator.evaluate(model)
        evaluation_seconds = time.perf_counter() - evaluation_started
        total_evaluation_seconds += evaluation_seconds

        objective = None
        objective_seconds = 0.0
        if record_curve:
            objective_started = time.perf_counter()
            objective = model.training_objective()
            objective_seconds = time.perf_counter() - objective_started
            if not math.isfinite(objective):
                raise FloatingPointError("ExplicitMF training objective became non-finite")
            history.append(
                EpochObservation(
                    epoch=epoch,
                    training_objective=objective,
                    training_seconds=training_seconds,
                    evaluation_seconds=evaluation_seconds,
                    objective_seconds=objective_seconds,
                    rmse=rmse,
                    ndcg_at_10=ndcg_at_10,
                )
            )

        if checkpoint_is_better(ndcg_at_10, rmse, best_ndcg_at_10, best_rmse):
            best_epoch = epoch
            best_ndcg_at_10 = ndcg_at_10
            best_rmse = rmse
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    if best_epoch == 0 or best_ndcg_at_10 is None or best_rmse is None:
        raise RuntimeError("Tuning did not produce a valid validation checkpoint")
    return FoldTuningResult(
        fold_id=fold.fold_id,
        config=config,
        best_epoch=best_epoch,
        epochs_run=epoch,
        best_ndcg_at_10=float(best_ndcg_at_10),
        best_rmse=float(best_rmse),
        ranking_users=len(evaluator.cohort.user_ids),
        total_training_seconds=total_training_seconds,
        total_evaluation_seconds=total_evaluation_seconds,
        parameter_array_bytes=sum(parameter_bytes_by_name.values()),
        parameter_array_bytes_by_name=parameter_bytes_by_name,
        history=tuple(history),
    )


def run_benchmark_preflight(
    fold: InnerChronologicalFold,
    evaluator: FullCatalogEvaluator,
) -> tuple[FoldTuningResult, ...]:
    """Warm up and benchmark the actual first fold at 10, 20, and 40 factors."""
    results = []
    for n_factors in FACTOR_GRID:
        config = ExplicitMFConfig(
            n_factors=n_factors,
            learning_rate=0.005,
            lambda_bias=0.01,
            lambda_factor=0.02,
            epochs=MAX_EPOCHS,
            seed=SEED,
        )
        results.append(
            fit_configuration_on_fold(
                fold,
                evaluator,
                config,
                max_epochs=MAX_EPOCHS,
                patience=PATIENCE,
                record_curve=True,
            )
        )
    return tuple(results)


def summarize_configurations(
    fold_results: tuple[FoldTuningResult, ...] | list[FoldTuningResult],
    expected_fold_ids: tuple[str, ...] | list[str],
) -> tuple[ConfigurationSummary, ...]:
    """Aggregate exactly one best checkpoint per configuration and expected fold."""
    grouped = {}
    configs = {}
    for result in fold_results:
        key = configuration_key(result.config)
        configs[key] = result.config
        grouped.setdefault(key, {})
        if result.fold_id in grouped[key]:
            raise ValueError(f"Duplicate result for configuration {key} and fold {result.fold_id}")
        grouped[key][result.fold_id] = result

    expected_ids = tuple(expected_fold_ids)
    summaries = []
    for key, by_fold in grouped.items():
        if set(by_fold) != set(expected_ids):
            raise ValueError(f"Configuration {key} does not have one result for every fold")
        ordered = tuple(by_fold[fold_id] for fold_id in expected_ids)
        ndcgs = [result.best_ndcg_at_10 for result in ordered]
        rmses = [result.best_rmse for result in ordered]
        summaries.append(
            ConfigurationSummary(
                config=configs[key],
                fold_results=ordered,
                mean_ndcg_at_10=float(statistics.fmean(ndcgs)),
                sample_std_ndcg_at_10=float(statistics.stdev(ndcgs)),
                mean_rmse=float(statistics.fmean(rmses)),
            )
        )
    if len(summaries) != len(build_configuration_grid()):
        raise ValueError("Expected one complete three-fold result set for all 24 configurations")
    return tuple(sorted(summaries, key=lambda summary: configuration_key(summary.config)))


def configuration_key(config: ExplicitMFConfig) -> tuple[int, float, float, float]:
    """Canonical ascending order: factors, learning rate, bias lambda, factor lambda."""
    return (
        config.n_factors,
        config.learning_rate,
        config.lambda_bias,
        config.lambda_factor,
    )


def select_configuration(
    summaries: tuple[ConfigurationSummary, ...] | list[ConfigurationSummary],
) -> ConfigurationSummary:
    """Select by mean NDCG, sample SD, mean RMSE, factors, then canonical order."""
    if len(summaries) != len(build_configuration_grid()):
        raise ValueError("Configuration selection requires all 24 complete grid summaries")
    return min(
        summaries,
        key=lambda summary: (
            -summary.mean_ndcg_at_10,
            summary.sample_std_ndcg_at_10,
            summary.mean_rmse,
            *configuration_key(summary.config),
        ),
    )


def median_best_epoch(summary: ConfigurationSummary) -> int:
    """Return the median of the three fold-specific best epochs as an integer."""
    epochs = [result.best_epoch for result in summary.fold_results]
    if len(epochs) != 3:
        raise ValueError("The final epoch count requires exactly three inner folds")
    return int(statistics.median(epochs))


def estimate_full_run_seconds(
    benchmark_results: tuple[FoldTuningResult, ...],
    folds: tuple[InnerChronologicalFold, ...],
    evaluators: tuple[FullCatalogEvaluator, ...],
    *,
    outer_train_interactions: int,
    benchmark_wall_seconds: float,
    setup_seconds: float,
    max_epochs: int = MAX_EPOCHS,
    safety_factor: float = 1.2,
) -> dict[str, float | int]:
    """Conservatively estimate all 72 fits plus the selected full-train refit.

    For each factor count, the estimate uses the slowest measured post-warmup
    training epoch and validation pass, scales training by interaction count and
    validation by cohort size, assumes all 50 epochs for every grid fit and the
    final refit, then applies a 20 percent margin to projected work.
    """
    if len(folds) != 3 or len(evaluators) != 3:
        raise ValueError("Runtime estimation requires all three expanding folds")
    if outer_train_interactions < 1 or benchmark_wall_seconds < 0 or setup_seconds < 0:
        raise ValueError("Runtime estimation inputs must be non-negative")
    if max_epochs < 1 or safety_factor < 1:
        raise ValueError("max_epochs must be positive and safety_factor must be at least one")

    benchmark_by_factors = {result.config.n_factors: result for result in benchmark_results}
    if set(benchmark_by_factors) != set(FACTOR_GRID):
        raise ValueError("Preflight must include factors 10, 20, and 40")
    pilot_fold = folds[0]
    pilot_evaluator = evaluators[0]
    pilot_train_count = len(pilot_fold.train)
    pilot_ranking_users = len(pilot_evaluator.cohort.user_ids)
    if pilot_train_count < 1 or pilot_ranking_users < 1:
        raise ValueError("Preflight fold must have training rows and eligible ranking users")

    profiles = {}
    for n_factors, result in benchmark_by_factors.items():
        if len(result.history) < 2:
            raise ValueError("Preflight needs a warmup and at least one timed epoch")
        profiles[n_factors] = {
            "warmup_training_seconds": result.history[0].training_seconds,
            "steady_training_seconds": max(point.training_seconds for point in result.history[1:]),
            "validation_seconds": max(point.evaluation_seconds for point in result.history),
        }

    fits_per_factor = len(build_configuration_grid()) // len(FACTOR_GRID)
    search_seconds = 0.0
    for fold, evaluator in zip(folds, evaluators, strict=True):
        train_scale = len(fold.train) / pilot_train_count
        cohort_scale = len(evaluator.cohort.user_ids) / pilot_ranking_users
        for profile in profiles.values():
            per_fit = (
                profile["warmup_training_seconds"] * train_scale
                + (max_epochs - 1) * profile["steady_training_seconds"] * train_scale
                + max_epochs * profile["validation_seconds"] * cohort_scale
            )
            search_seconds += fits_per_factor * per_fit

    slowest_profile = profiles[max(FACTOR_GRID)]
    final_train_scale = outer_train_interactions / pilot_train_count
    final_refit_seconds = (
        slowest_profile["warmup_training_seconds"] * final_train_scale
        + (max_epochs - 1) * slowest_profile["steady_training_seconds"] * final_train_scale
    )
    projected_work_seconds = search_seconds + final_refit_seconds
    estimated_total_seconds = (
        setup_seconds + benchmark_wall_seconds + safety_factor * projected_work_seconds
    )
    return {
        "setup_seconds": float(setup_seconds),
        "benchmark_wall_seconds": float(benchmark_wall_seconds),
        "estimated_72_fit_search_seconds_before_margin": float(search_seconds),
        "estimated_final_refit_seconds_before_margin": float(final_refit_seconds),
        "safety_factor": float(safety_factor),
        "estimated_full_run_seconds": float(estimated_total_seconds),
        "runtime_limit_seconds": 3600,
        "max_epochs_assumed_per_fit": int(max_epochs),
        "full_search_fit_count": int(len(build_configuration_grid()) * len(folds)),
        "final_refit_included": 1,
        "runtime_gate_passed": bool(estimated_total_seconds <= 3600),
    }


def peak_process_rss_bytes() -> int | None:
    """Return process high-water RSS in bytes on platforms exposing ``resource``."""
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    multiplier = 1024 if sys.platform.startswith("linux") else 1
    return int(peak * multiplier)
