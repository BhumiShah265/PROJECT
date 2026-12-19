"""Pairwise evaluation metrics for labeled duplicate-resolution benchmarks.

NOTE: The provided ``listings.csv`` dataset contains NO ground-truth labels.
Use this module only when a verified ground-truth mapping (id, true_group_id)
is supplied (e.g., from manual stratified annotation).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .attributes import ProductAttributes, extract_attributes
from .blocker import generate_candidate_pairs
from .normalizer import build_brand_typo_map, normalize_brand, normalize_listing_fields
from .scorer import PairScore, score_candidate_pairs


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


COMPARISON_COLUMNS = [
    "pair",
    "id_a",
    "id_b",
    "group_a",
    "group_b",
    "same_group",
    "is_conflict",
    "raw_tfidf",
    "word_tfidf",
    "char_tfidf",
    "text_score",
    "attr_match_ratio",
    "confidence",
    "score_delta",
    "conflicts",
    "agreements",
    "explanation",
    "title_a",
    "title_b",
    "details_a",
    "details_b",
    "price_a",
    "price_b",
]


@dataclass
class HybridComparisonResult:
    """Dynamic comparison of raw TF-IDF cosine similarity vs hybrid entity resolution."""

    pairs_df: pd.DataFrame
    rejected_high_tfidf_df: pd.DataFrame
    rescued_low_tfidf_df: pd.DataFrame
    summary: dict[str, Any]


def compute_hybrid_vs_raw_tfidf(
    raw_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    match_df: pd.DataFrame,
    match_threshold: float = 0.72,
    raw_high_cutoff: float | None = None,
    raw_low_cutoff: float | None = None,
) -> HybridComparisonResult:
    """Compute raw unnormalized TF-IDF cosine similarity for candidate pairs and contrast with hybrid scores.

    Dynamically surfaces:
    1. High raw-TF-IDF pairs explicitly rejected by hard attribute guards (``is_conflict``).
    2. Low raw-TF-IDF pairs that are true same-group matches with matching product attributes.
    """
    high_cut = float(match_threshold if raw_high_cutoff is None else raw_high_cutoff)
    low_cut = float(match_threshold if raw_low_cutoff is None else raw_low_cutoff)

    if raw_df.empty or pair_df.empty:
        empty_df = pd.DataFrame(columns=COMPARISON_COLUMNS)
        return HybridComparisonResult(
            pairs_df=empty_df,
            rejected_high_tfidf_df=empty_df.copy(),
            rescued_low_tfidf_df=empty_df.copy(),
            summary={
                "candidate_pairs": 0,
                "raw_tfidf_false_positives_blocked": 0,
                "raw_tfidf_high_conflicts_total": 0,
                "low_tfidf_matches_rescued": 0,
                "mean_raw_tfidf_conflicts": None,
                "mean_hybrid_score_conflicts": None,
                "mean_raw_tfidf_matches": None,
                "mean_hybrid_score_matches": None,
                "high_cutoff": high_cut,
                "low_cutoff": low_cut,
            },
        )

    work_raw = raw_df.copy()
    work_raw["id"] = work_raw["id"].astype(str)
    raw_texts = (
        work_raw["title"].fillna("").astype(str)
        + " "
        + work_raw["details"].fillna("").astype(str)
    ).str.strip().tolist()
    id_to_idx = {lid: i for i, lid in enumerate(work_raw["id"].tolist())}

    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        tfidf_matrix = vec.fit_transform(raw_texts)
    except ValueError:
        tfidf_matrix = None

    idx_a = pair_df["id_a"].astype(str).map(id_to_idx).to_numpy()
    idx_b = pair_df["id_b"].astype(str).map(id_to_idx).to_numpy()

    if tfidf_matrix is not None and len(pair_df) > 0:
        raw_sims = np.asarray(
            tfidf_matrix[idx_a].multiply(tfidf_matrix[idx_b]).sum(axis=1)
        ).ravel()
    else:
        raw_sims = np.zeros(len(pair_df), dtype=float)

    meta_src = match_df if not match_df.empty else work_raw
    meta_idx = meta_src.drop_duplicates(subset=["id"]).set_index("id")
    title_map = meta_idx["title"].to_dict() if "title" in meta_idx.columns else {}
    details_map = meta_idx["details"].to_dict() if "details" in meta_idx.columns else {}
    price_map = meta_idx["price"].to_dict() if "price" in meta_idx.columns else {}

    comp = pair_df.copy()
    comp["pair"] = comp["id_a"].astype(str) + " ↔ " + comp["id_b"].astype(str)
    comp["raw_tfidf"] = np.round(raw_sims, 4)
    comp["score_delta"] = np.round(comp["confidence"].astype(float) - comp["raw_tfidf"], 4)
    comp["title_a"] = comp["id_a"].map(title_map)
    comp["title_b"] = comp["id_b"].map(title_map)
    comp["details_a"] = comp["id_a"].map(details_map)
    comp["details_b"] = comp["id_b"].map(details_map)
    comp["price_a"] = comp["id_a"].map(price_map)
    comp["price_b"] = comp["id_b"].map(price_map)

    comp = comp[COMPARISON_COLUMNS].reset_index(drop=True)

    conflict_mask = comp["is_conflict"].fillna(False).astype(bool)
    same_group_mask = comp["same_group"].fillna(False).astype(bool)

    rejected_high = (
        comp[conflict_mask & (comp["raw_tfidf"] >= high_cut)]
        .sort_values(["raw_tfidf", "text_score"], ascending=[False, False])
        .reset_index(drop=True)
    )
    rescued_low = (
        comp[same_group_mask & (comp["raw_tfidf"] < low_cut) & (comp["attr_match_ratio"] > 0)]
        .sort_values(["raw_tfidf", "confidence"], ascending=[True, False])
        .reset_index(drop=True)
    )

    all_conflicts = comp[conflict_mask]
    all_matches = comp[same_group_mask]

    summary = {
        "candidate_pairs": int(len(comp)),
        "raw_tfidf_false_positives_blocked": int(len(rejected_high)),
        "raw_tfidf_high_conflicts_total": int(len(all_conflicts)),
        "low_tfidf_matches_rescued": int(len(rescued_low)),
        "mean_raw_tfidf_conflicts": round(float(all_conflicts["raw_tfidf"].mean()), 4)
        if not all_conflicts.empty
        else None,
        "mean_hybrid_score_conflicts": round(float(all_conflicts["confidence"].mean()), 4)
        if not all_conflicts.empty
        else None,
        "mean_raw_tfidf_matches": round(float(all_matches["raw_tfidf"].mean()), 4)
        if not all_matches.empty
        else None,
        "mean_hybrid_score_matches": round(float(all_matches["confidence"].mean()), 4)
        if not all_matches.empty
        else None,
        "high_cutoff": high_cut,
        "low_cutoff": low_cut,
    }

    return HybridComparisonResult(
        pairs_df=comp,
        rejected_high_tfidf_df=rejected_high,
        rescued_low_tfidf_df=rescued_low,
        summary=summary,
    )


def inspect_pair_with_pipeline(
    catalog_df: pd.DataFrame,
    listing_a: dict[str, object],
    listing_b: dict[str, object],
    match_threshold: float = 0.72,
) -> dict[str, object]:
    """Evaluate any two listings (original or What-if modified) using the exact pipeline functions."""
    canonical_brands = {
        normalize_brand(str(b or ""))
        for b in catalog_df["brand"].tolist()
        if normalize_brand(str(b or ""))
    }
    for extra_b in (listing_a.get("brand", ""), listing_b.get("brand", "")):
        nb = normalize_brand(str(extra_b or ""))
        if nb:
            canonical_brands.add(nb)
    brand_typo_map = build_brand_typo_map(canonical_brands)

    norm_texts: list[str] = []
    attrs_list: list[ProductAttributes] = []
    prices: list[float | None] = []
    for row in catalog_df.itertuples(index=False):
        norm = normalize_listing_fields(
            title=str(getattr(row, "title", "") or ""),
            details=str(getattr(row, "details", "") or ""),
            brand=str(getattr(row, "brand", "") or ""),
            category=str(getattr(row, "category", "") or ""),
            canonical_brands=canonical_brands,
            brand_typo_map=brand_typo_map,
        )
        norm_texts.append(norm["norm_combined"])
        attrs_list.append(extract_attributes(norm))
        p_val = getattr(row, "price", None)
        prices.append(float(p_val) if p_val is not None and pd.notna(p_val) else None)

    norm_a = normalize_listing_fields(
        title=str(listing_a.get("title", "") or ""),
        details=str(listing_a.get("details", "") or ""),
        brand=str(listing_a.get("brand", "") or ""),
        category=str(listing_a.get("category", "") or ""),
        canonical_brands=canonical_brands,
        brand_typo_map=brand_typo_map,
    )
    norm_b = normalize_listing_fields(
        title=str(listing_b.get("title", "") or ""),
        details=str(listing_b.get("details", "") or ""),
        brand=str(listing_b.get("brand", "") or ""),
        category=str(listing_b.get("category", "") or ""),
        canonical_brands=canonical_brands,
        brand_typo_map=brand_typo_map,
    )
    attr_a = extract_attributes(norm_a)
    attr_b = extract_attributes(norm_b)

    pa_raw = listing_a.get("price")
    pb_raw = listing_b.get("price")
    price_a = float(pa_raw) if pa_raw is not None and pd.notna(pa_raw) and float(pa_raw) > 0 else None
    price_b = float(pb_raw) if pb_raw is not None and pd.notna(pb_raw) and float(pb_raw) > 0 else None

    _, block_stats = generate_candidate_pairs([attr_a, attr_b])
    passes_blocking = block_stats.candidate_pairs == 1

    idx_a = len(norm_texts)
    idx_b = len(norm_texts) + 1
    norm_texts.extend([norm_a["norm_combined"], norm_b["norm_combined"]])
    attrs_list.extend([attr_a, attr_b])
    prices.extend([price_a, price_b])

    pair_score: PairScore = score_candidate_pairs(
        norm_texts=norm_texts,
        attrs_list=attrs_list,
        prices=prices,
        pairs=[(idx_a, idx_b)],
        match_threshold=match_threshold,
    )[0]

    return {
        "norm_a": norm_a,
        "norm_b": norm_b,
        "attr_a": attr_a,
        "attr_b": attr_b,
        "price_a": price_a,
        "price_b": price_b,
        "passes_blocking": passes_blocking,
        "pair_score": pair_score,
    }
