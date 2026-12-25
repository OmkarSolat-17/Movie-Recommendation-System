"""Held-out rating errors and macro-averaged full-catalog ranking metrics."""

import numpy as np


def evaluate(
    model,
    interactions=None,
    k=10,
    relevance_threshold=4,
    *,
    partition="test",
    test=None,
):
    """Evaluate one held-out partition without coupling metrics to test data.

    ``partition`` labels the interaction/user count fields and defaults to
    ``"test"`` for compatibility with existing two-way callers. The legacy
    ``test=`` keyword remains accepted as an alias for ``interactions``.
    """
    if interactions is None:
        interactions = test
    elif test is not None:
        raise TypeError("Pass held-out interactions once, not as both interactions and test")
    if interactions is None:
        raise TypeError("Held-out interactions are required")
    if partition not in {"test", "validation"}:
        raise ValueError("partition must be 'test' or 'validation'")
    if interactions.empty:
        raise ValueError("Evaluation requires held-out interactions")
    if k < 1 or not 1 <= relevance_threshold <= 5:
        raise ValueError("k must be positive and relevance threshold must be in [1, 5]")
    for row in interactions.itertuples():
        if row.movie_id in model.seen.get(row.user_id, set()):
            raise ValueError(f"Train/{partition} overlap detected")
    result = {
        f"{partition}_interactions": len(interactions),
        f"{partition}_users": int(interactions.user_id.nunique()),
    }
    # Popularity counts are not ratings; reporting their RMSE would be misleading.
    if model.kind != "popularity":
        errors = np.array(
            [model.predict(r.user_id, r.movie_id) - r.rating for r in interactions.itertuples()]
        )
        result.update(rmse=float(np.sqrt(np.mean(errors**2))), mae=float(np.mean(np.abs(errors))))
    values = per_user_ranking_metrics(
        model, interactions, k=k, relevance_threshold=relevance_threshold
    )
    result["ranking_users"] = len(values)
    for i, name in enumerate(("precision", "recall", "ndcg")):
        result[f"{name}@{k}"] = float(np.mean([v[i + 1] for v in values])) if values else None
    return result


def per_user_ranking_metrics(model, interactions, k=10, relevance_threshold=4):
    """Return ``(user_id, precision@k, recall@k, ndcg@k)`` for each ranking user.

    A ranking user is a held-out user with at least one relevant held-out item.
    The same definitions are used by ``evaluate``; this function only exposes the
    per-user values so callers can compute uncertainty estimates.
    """
    rows = []
    for uid, group in interactions.groupby("user_id"):
        relevant = set(group.loc[group.rating >= relevance_threshold, "movie_id"])
        if not relevant:
            continue
        ranked = model.recommend(uid, k)
        hits = np.array([mid in relevant for mid in ranked], dtype=float)
        discounts = 1 / np.log2(np.arange(len(hits)) + 2)
        ideal = np.sum(1 / np.log2(np.arange(min(k, len(relevant))) + 2))
        rows.append(
            (
                int(uid),
                float(hits.sum() / k),
                float(hits.sum() / len(relevant)),
                float(np.sum(hits * discounts) / ideal),
            )
        )
    return rows
