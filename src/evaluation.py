"""Pairwise evaluation metrics for labeled duplicate-resolution benchmarks.

NOTE: The provided ``listings.csv`` dataset contains NO ground-truth labels.
Use this module only when a verified ground-truth mapping (id, true_group_id)
is supplied (e.g., from manual stratified annotation).
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import pandas as pd


def _group_pairs(df: pd.DataFrame, id_col: str, group_col: str) -> set[tuple[str, str]]:
    """Return canonical unordered pairs of IDs assigned to the same group."""
    pairs: set[tuple[str, str]] = set()
    for _, g in df.groupby(group_col):
        ids = sorted(g[id_col].astype(str).tolist())
        if len(ids) >= 2:
            for a, b in combinations(ids, 2):
                pairs.add((a, b))
    return pairs


def compute_pairwise_metrics(
    predicted_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    id_col: str = "id",
    pred_group_col: str = "group_id",
    true_group_col: str = "group_id",
) -> dict[str, Any]:
    """Compute exact pairwise Precision, Recall, and F1-score.

    Raises ValueError if listing ID sets do not match exactly.
    """
    pred_ids = set(predicted_df[id_col].astype(str))
    true_ids = set(truth_df[id_col].astype(str))
    if pred_ids != true_ids:
        raise ValueError(
            f"ID mismatch between predicted ({len(pred_ids)}) and truth ({len(true_ids)}) tables."
        )

    pred_pairs = _group_pairs(predicted_df, id_col, pred_group_col)
    true_pairs = _group_pairs(truth_df, id_col, true_group_col)

    tp = len(pred_pairs & true_pairs)
    fp = len(pred_pairs - true_pairs)
    fn = len(true_pairs - pred_pairs)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "predicted_pairs": len(pred_pairs),
        "true_pairs": len(true_pairs),
        "pairwise_precision": round(precision, 4),
        "pairwise_recall": round(recall, 4),
        "pairwise_f1": round(f1, 4),
    }
