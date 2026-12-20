"""Validation-only model selection, freezing, and train-plus-validation refitting.

Candidate recommendations use each fitted model's full catalog, minus items seen
by that user during fitting. Catalog metadata is treated as static and available
at fit time; the workflow does not construct a time-varying catalog.
"""

import math
from dataclasses import dataclass

import pandas as pd

from . import models
from .evaluation import evaluate

MODEL_KINDS = models.LEGACY_MODEL_KINDS
EXPLICIT_MODEL_KIND = models.EXPLICIT_MODEL_KIND
ALL_MODEL_KINDS = models.MODEL_KINDS
# Keep the selection module's original model-class alias for integrations/tests.
Recommender = models.Recommender

SELECTION_K = 10
SELECTION_METRIC = "ndcg@10"
RELEVANCE_THRESHOLD = 4
CANDIDATE_POLICY = (
    "full catalog minus items seen by that user during fitting; "
    "supplied catalog metadata is treated as static and available at fit time"
)
TIE_BREAKER = (
    "highest unrounded validation NDCG@10; exact ties use the lexicographically "
    "smallest model identifier"
)


@dataclass(frozen=True)
class FrozenSelection:
    """Immutable record of the validation-only choice and its fixed protocol."""

    model_kind: str
    configuration: tuple[tuple[str, int | float], ...]
    selection_metric: str
    selection_score: float
    relevance_threshold: int
    candidate_policy: str
    tie_breaker: str

    def as_dict(self):
        """Return a JSON-friendly copy without rounding the selection score."""
        return {
            "model_kind": self.model_kind,
            "configuration": dict(self.configuration),
            "selection_metric": self.selection_metric,
            "selection_score": self.selection_score,
            "relevance_threshold": self.relevance_threshold,
            "candidate_policy": self.candidate_policy,
            "tie_breaker": self.tie_breaker,
        }


@dataclass(frozen=True)
class SelectionOutcome:
    """Validation comparisons, frozen choice, and its final refitted model."""

    validation_comparisons: dict[str, dict]
    frozen_selection: FrozenSelection
    refitted_model: Recommender


def train_validate_select_refit(train, validation, movies, *, include_explicit_mf=False):
    """Compare defaults on validation, freeze the winner, then refit on train + validation.

    This API intentionally accepts no test partition. All candidates are fitted
    on ``train`` and evaluated on ``validation`` with fixed NDCG@10 and rating
    relevance threshold 4. Exact metric ties are resolved by ascending lexical
    model identifier. Only the selected model/configuration is then refitted on the
    concatenated train and validation data. ExplicitMF is an opt-in candidate and
    always uses its frozen WP3 configuration.
    """
    if not isinstance(include_explicit_mf, bool):
        raise TypeError("include_explicit_mf must be a bool")
    model_kinds = ALL_MODEL_KINDS if include_explicit_mf else MODEL_KINDS
    if validation.empty:
        raise ValueError("Model selection requires non-empty validation interactions")
    if not (validation["rating"] >= RELEVANCE_THRESHOLD).any():
        raise ValueError(
            "Cannot select a model: the validation ranking cohort is empty "
            "(no validation ratings are >= 4)"
        )

    validation_comparisons = {}
    configurations = {}
    for kind in model_kinds:
        model = Recommender(kind)
        if kind == EXPLICIT_MODEL_KIND:
            config = model.explicit_mf_config
            configurations[kind] = (
                ("n_factors", config.n_factors),
                ("learning_rate", config.learning_rate),
                ("lambda_bias", config.lambda_bias),
                ("lambda_factor", config.lambda_factor),
                ("seed", config.seed),
                ("init_std", config.init_std),
                ("epochs", config.epochs),
            )
        else:
            configurations[kind] = (
                ("factors", model.factors),
                ("seed", model.seed),
                ("alpha", model.alpha),
            )
        model.fit(train, movies)
        metrics = evaluate(
            model,
            validation,
            k=SELECTION_K,
            relevance_threshold=RELEVANCE_THRESHOLD,
            partition="validation",
        )
        score = metrics.get(SELECTION_METRIC)
        if score is None or not math.isfinite(float(score)):
            raise ValueError(
                "Cannot select a model: validation NDCG@10 is unavailable or non-finite"
            )
        validation_comparisons[kind] = metrics

    selected_kind = min(
        model_kinds,
        key=lambda kind: (-float(validation_comparisons[kind][SELECTION_METRIC]), kind),
    )
    frozen_selection = FrozenSelection(
        model_kind=selected_kind,
        configuration=configurations[selected_kind],
        selection_metric=SELECTION_METRIC,
        selection_score=float(validation_comparisons[selected_kind][SELECTION_METRIC]),
        relevance_threshold=RELEVANCE_THRESHOLD,
        candidate_policy=CANDIDATE_POLICY,
        tie_breaker=TIE_BREAKER,
    )

    train_validation = pd.concat([train, validation], ignore_index=True)
    if selected_kind == EXPLICIT_MODEL_KIND:
        refitted_model = Recommender(EXPLICIT_MODEL_KIND).fit(train_validation, movies)
    else:
        refitted_model = Recommender(
            frozen_selection.model_kind,
            **dict(frozen_selection.configuration),
        ).fit(train_validation, movies)
    return SelectionOutcome(validation_comparisons, frozen_selection, refitted_model)
