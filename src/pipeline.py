"""End-to-end Duplicate Listing Finder pipeline orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .attributes import ProductAttributes, extract_attributes
from .blocker import BlockingStats, generate_candidate_pairs
from .clusterer import ClusterInfo, cluster_listings
from .normalizer import build_brand_typo_map, normalize_brand, normalize_listing_fields
from .scorer import PairScore, score_candidate_pairs

REQUIRED_COLUMNS = ["id", "seller", "brand", "category", "title", "details", "price"]


@dataclass
class PipelineResult:
    """All structured outputs and summary metrics from a matching run."""

    groups_df: pd.DataFrame          # Exactly N rows: columns [id, group_id]
    match_results_df: pd.DataFrame   # Per-listing enriched results + explanations
    group_summary_df: pd.DataFrame   # Per-group summary with price spread & review flags
    pair_scores_df: pd.DataFrame     # Pairwise candidate comparisons
    blocking_stats: BlockingStats
    summary: dict[str, Any]


def validate_input_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean incoming marketplace listings DataFrame."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Expected: {REQUIRED_COLUMNS}")

    cleaned = df.copy()
    cleaned["id"] = cleaned["id"].astype(str).str.strip()
    if cleaned["id"].duplicated().any():
        dups = cleaned.loc[cleaned["id"].duplicated(), "id"].tolist()[:5]
        raise ValueError(f"Duplicate listing IDs detected in input: {dups}")

    for col in ["seller", "brand", "category", "title", "details"]:
        cleaned[col] = cleaned[col].fillna("").astype(str).str.strip()

    cleaned["price"] = pd.to_numeric(cleaned["price"], errors="coerce")
    return cleaned.reset_index(drop=True)


def run_pipeline(
    df: pd.DataFrame,
    match_threshold: float = 0.72,
    review_threshold: float = 0.88,
    price_spread_review_pct: float = 30.0,
) -> PipelineResult:
    """Run the full hybrid entity resolution pipeline on a listings DataFrame."""
    data = validate_input_df(df)
    n = len(data)

    canonical_brands = {
        normalize_brand(b) for b in data["brand"].tolist() if normalize_brand(b)
    }
    brand_typo_map = build_brand_typo_map(canonical_brands)

    norm_records: list[dict[str, str]] = []
    attrs_list: list[ProductAttributes] = []
    for row in data.itertuples(index=False):
        norm = normalize_listing_fields(
            title=row.title,
            details=row.details,
            brand=row.brand,
            category=row.category,
            canonical_brands=canonical_brands,
            brand_typo_map=brand_typo_map,
        )
        norm_records.append(norm)
        attrs_list.append(extract_attributes(norm))

    norm_texts = [rec["norm_combined"] for rec in norm_records]
    prices = [float(p) if pd.notna(p) else float("nan") for p in data["price"].tolist()]

    pairs, blocking_stats = generate_candidate_pairs(attrs_list)
    pair_scores = score_candidate_pairs(
        norm_texts=norm_texts,
        attrs_list=attrs_list,
        prices=prices,
        pairs=pairs,
        match_threshold=match_threshold,
    )
    clusters, blocked_transitives = cluster_listings(
        n_listings=n,
        pair_scores=pair_scores,
        attrs_list=attrs_list,
        prices=prices,
        match_threshold=match_threshold,
        review_threshold=review_threshold,
        price_spread_review_pct=price_spread_review_pct,
    )

    # Map each listing index back to its cluster metadata
    idx_to_cluster: dict[int, ClusterInfo] = {}
    for cl in clusters:
        for idx in cl.member_indices:
            idx_to_cluster[idx] = cl

    # Build mandatory groups_df (preserving original input row order)
    groups_df = pd.DataFrame(
        {
            "id": data["id"].tolist(),
            "group_id": [idx_to_cluster[i].group_id for i in range(n)],
        }
    )

    # Build enriched match_results_df
    match_rows: list[dict[str, Any]] = []
    for i in range(n):
        cl = idx_to_cluster[i]
        attr = attrs_list[i]
        row = data.iloc[i]
        match_rows.append(
            {
                "id": row["id"],
                "group_id": cl.group_id,
                "group_size": len(cl.member_indices),
                "is_duplicate_group": len(cl.member_indices) > 1,
                "seller": row["seller"],
                "brand": row["brand"],
                "category": row["category"],
                "title": row["title"],
                "details": row["details"],
                "price": row["price"],
                "normalized_text": norm_records[i]["norm_combined"],
                "extracted_model": attr.model or "",
                "extracted_compatible_with": attr.compatible_with or "",
                "extracted_ram": attr.ram or "",
                "extracted_storage": attr.storage or "",
                "extracted_color": attr.color or "",
                "raw_color": attr.raw_color or "",
                "color_alias_kind": attr.color_alias_kind or "",
                "extracted_size": attr.size or "",
                "extracted_capacity": attr.capacity_display or "",
                "extracted_wattage": attr.wattage or "",
                "extracted_condition": attr.condition or "standard",
                "extracted_pack_qty": attr.pack_qty if attr.pack_qty is not None else 1,
                "product_type": attr.product_type or "",
                "attributes_summary": attr.format_summary(),
                "confidence": cl.avg_confidence,
                "min_pair_confidence": cl.min_pair_confidence,
                "needs_review": cl.needs_review,
                "review_reasons": "; ".join(cl.review_reasons),
                "explanation": cl.explanation,
            }
        )
    match_results_df = pd.DataFrame(match_rows)

    # Build group_summary_df
    summary_rows: list[dict[str, Any]] = []
    for cl in clusters:
        members = cl.member_indices
        sub = data.iloc[members]
        valid_prices = sub["price"].dropna()
        min_p = float(valid_prices.min()) if not valid_prices.empty else np.nan
        max_p = float(valid_prices.max()) if not valid_prices.empty else np.nan
        avg_p = float(valid_prices.mean()) if not valid_prices.empty else np.nan
        spread = max_p - min_p if np.isfinite(min_p) and np.isfinite(max_p) else np.nan
        spread_pct = (spread / max_p * 100.0) if np.isfinite(spread) and max_p > 0 else 0.0

        rep_idx = members[0]
        rep_attr = attrs_list[rep_idx]
        rep_brand = sub["brand"].iloc[0]
        rep_cat = sub["category"].iloc[0]
        label_parts = [rep_brand]
        if rep_attr.compatible_with and rep_attr.product_type:
            label_parts.append(rep_attr.product_type.replace("_", " ").title())
            label_parts.append(f"for {rep_attr.compatible_with.title()}")
        elif rep_attr.product_type == "fitness_band" and rep_attr.model and rep_attr.model.isdigit():
            label_parts.append(f"Band {rep_attr.model}")
            label_parts.append("Fitness Band")
        else:
            if rep_attr.model:
                label_parts.append(rep_attr.model.title())
            if rep_attr.product_type:
                label_parts.append(rep_attr.product_type.replace("_", " ").title())
        if rep_attr.ram and rep_attr.storage:
            label_parts.append(f"{rep_attr.ram.upper()}/{rep_attr.storage.upper()}")
        if rep_attr.capacity_display:
            label_parts.append(rep_attr.capacity_display)
        if rep_attr.wattage:
            label_parts.append(rep_attr.wattage.upper())
        if rep_attr.size:
            label_parts.append(rep_attr.size.upper())
        if rep_attr.color:
            label_parts.append(rep_attr.color.replace("_", " ").title())
        if rep_attr.condition:
            label_parts.append(f"[{rep_attr.condition.title()}]")
        if rep_attr.pack_qty and rep_attr.pack_qty > 1:
            label_parts.append(f"[Pack of {rep_attr.pack_qty}]")
        canonical_label = " ".join(p for p in label_parts if p).strip()

        summary_rows.append(
            {
                "group_id": cl.group_id,
                "canonical_product": canonical_label,
                "brand": rep_brand,
                "category": rep_cat,
                "listing_count": len(members),
                "seller_count": int(sub["seller"].nunique()),
                "listing_ids": ", ".join(sub["id"].tolist()),
                "min_price": round(min_p, 2) if np.isfinite(min_p) else np.nan,
                "max_price": round(max_p, 2) if np.isfinite(max_p) else np.nan,
                "avg_price": round(avg_p, 2) if np.isfinite(avg_p) else np.nan,
                "price_spread": round(spread, 2) if np.isfinite(spread) else np.nan,
                "price_spread_pct": round(spread_pct, 2),
                "confidence": cl.avg_confidence,
                "min_pair_confidence": cl.min_pair_confidence,
                "needs_review": cl.needs_review,
                "review_reasons": "; ".join(cl.review_reasons),
                "explanation": cl.explanation,
            }
        )
    group_summary_df = pd.DataFrame(summary_rows)

    # Build pair_scores_df
    pair_rows: list[dict[str, Any]] = []
    for ps in pair_scores:
        pair_rows.append(
            {
                "id_a": data.at[ps.idx_a, "id"],
                "id_b": data.at[ps.idx_b, "id"],
                "group_a": idx_to_cluster[ps.idx_a].group_id,
                "group_b": idx_to_cluster[ps.idx_b].group_id,
                "same_group": idx_to_cluster[ps.idx_a].group_id == idx_to_cluster[ps.idx_b].group_id,
                "word_tfidf": ps.word_tfidf,
                "char_tfidf": ps.char_tfidf,
                "fuzz_sort": ps.fuzz_sort,
                "fuzz_set": ps.fuzz_set,
                "attr_match_ratio": ps.attr_match_ratio,
                "text_score": ps.text_score,
                "confidence": ps.confidence,
                "is_conflict": ps.is_conflict,
                "is_match": ps.is_match,
                "conflicts": "; ".join(ps.conflicts),
                "agreements": "; ".join(ps.agreements),
                "alias_notes": "; ".join(ps.alias_notes),
                "unknown_attrs": "; ".join(ps.unknown_attrs),
                "price_diff_pct": ps.price_diff_pct,
                "explanation": ps.explanation,
            }
        )
    pair_scores_df = pd.DataFrame(pair_rows)

    multi_groups = int((group_summary_df["listing_count"] > 1).sum())
    singleton_groups = int((group_summary_df["listing_count"] == 1).sum())
    review_groups = int(group_summary_df["needs_review"].sum())
    multi_df = group_summary_df[group_summary_df["listing_count"] > 1]
    avg_multi_conf = float(multi_df["confidence"].mean()) if not multi_df.empty else 1.0
    avg_all_conf = float(group_summary_df["confidence"].mean()) if not group_summary_df.empty else 1.0

    summary = {
        "total_listings": n,
        "distinct_product_groups": len(clusters),
        "multi_listing_groups": multi_groups,
        "singleton_groups": singleton_groups,
        "listings_in_multi_groups": int(multi_df["listing_count"].sum()) if not multi_df.empty else 0,
        "duplicate_listings_collapsed": n - len(clusters),
        "review_flagged_groups": review_groups,
        "avg_confidence_all_groups": round(avg_all_conf, 4),
        "avg_confidence_multi_groups": round(avg_multi_conf, 4),
        "blocked_transitive_merges": blocked_transitives,
        "total_possible_pairs": blocking_stats.total_possible_pairs,
        "candidate_pairs_evaluated": blocking_stats.candidate_pairs,
        "blocking_reduction_pct": blocking_stats.reduction_pct,
        "num_blocks": blocking_stats.num_blocks,
        "match_threshold": match_threshold,
        "review_threshold": review_threshold,
    }

    return PipelineResult(
        groups_df=groups_df,
        match_results_df=match_results_df,
        group_summary_df=group_summary_df,
        pair_scores_df=pair_scores_df,
        blocking_stats=blocking_stats,
        summary=summary,
    )


def save_outputs(
    result: PipelineResult,
    groups_path: Path | str = "groups.csv",
    output_dir: Path | str = "output",
) -> dict[str, Path]:
    """Write mandatory groups.csv and detailed audit CSVs to disk."""
    groups_file = Path(groups_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result.groups_df.to_csv(groups_file, index=False)

    match_path = out_dir / "match_results.csv"
    summary_path = out_dir / "group_summary.csv"
    pairs_path = out_dir / "pair_scores.csv"

    result.match_results_df.to_csv(match_path, index=False)
    result.group_summary_df.to_csv(summary_path, index=False)
    result.pair_scores_df.to_csv(pairs_path, index=False)

    return {
        "groups_csv": groups_file,
        "match_results_csv": match_path,
        "group_summary_csv": summary_path,
        "pair_scores_csv": pairs_path,
    }
