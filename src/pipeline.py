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

MATCH_RESULTS_COLUMNS = [
    "id",
    "group_id",
    "group_size",
    "is_duplicate_group",
    "seller",
    "brand",
    "category",
    "title",
    "details",
    "price",
    "normalized_text",
    "extracted_model",
    "extracted_compatible_with",
    "extracted_ram",
    "extracted_storage",
    "extracted_color",
    "raw_color",
    "color_alias_kind",
    "extracted_size",
    "extracted_capacity",
    "extracted_wattage",
    "extracted_condition",
    "extracted_pack_qty",
    "product_type",
    "attributes_summary",
    "confidence",
    "min_pair_confidence",
    "needs_review",
    "review_reasons",
    "explanation",
]

GROUP_SUMMARY_COLUMNS = [
    "group_id",
    "canonical_product",
    "brand",
    "category",
    "listing_count",
    "seller_count",
    "listing_ids",
    "min_price",
    "max_price",
    "avg_price",
    "price_spread",
    "price_spread_pct",
    "confidence",
    "min_pair_confidence",
    "needs_review",
    "review_reasons",
    "explanation",
]

PAIR_SCORES_COLUMNS = [
    "id_a",
    "id_b",
    "group_a",
    "group_b",
    "same_group",
    "word_tfidf",
    "char_tfidf",
    "fuzz_sort",
    "fuzz_set",
    "attr_match_ratio",
    "text_score",
    "confidence",
    "is_conflict",
    "is_match",
    "conflicts",
    "agreements",
    "alias_notes",
    "unknown_attrs",
    "price_diff_pct",
    "explanation",
]


def _ensure_empty_dtypes(
    df: pd.DataFrame,
    bool_cols: tuple[str, ...] = (),
    float_cols: tuple[str, ...] = (),
    int_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Assign predictable dtypes when a DataFrame has zero rows."""
    if not df.empty:
        return df
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].astype(bool)
    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].astype(float)
    for col in int_cols:
        if col in df.columns:
            df[col] = df[col].astype("int64")
    return df


@dataclass
class NewListingEvaluation:
    """Structured result for testing a single incoming listing against a resolved catalog."""

    outcome: str                     # "Match" | "Review" | "New Product"
    outcome_reason: str
    suggested_group_id: str | None
    normalized_text: str
    extracted_attributes: ProductAttributes
    candidate_groups_df: pd.DataFrame
    candidate_matches_df: pd.DataFrame
    candidates_checked: int
    total_catalog_listings: int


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
    match_results_df = _ensure_empty_dtypes(
        pd.DataFrame(match_rows, columns=MATCH_RESULTS_COLUMNS),
        bool_cols=("is_duplicate_group", "needs_review"),
        float_cols=("price", "confidence", "min_pair_confidence"),
        int_cols=("group_size", "extracted_pack_qty"),
    )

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
    group_summary_df = _ensure_empty_dtypes(
        pd.DataFrame(summary_rows, columns=GROUP_SUMMARY_COLUMNS),
        bool_cols=("needs_review",),
        float_cols=("min_price", "max_price", "avg_price", "price_spread", "price_spread_pct", "confidence", "min_pair_confidence"),
        int_cols=("listing_count", "seller_count"),
    )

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
    pair_scores_df = _ensure_empty_dtypes(
        pd.DataFrame(pair_rows, columns=PAIR_SCORES_COLUMNS),
        bool_cols=("same_group", "is_conflict", "is_match"),
        float_cols=("word_tfidf", "char_tfidf", "fuzz_sort", "fuzz_set", "attr_match_ratio", "text_score", "confidence", "price_diff_pct"),
    )

    multi_groups = int((group_summary_df["listing_count"] > 1).sum())
    singleton_groups = int((group_summary_df["listing_count"] == 1).sum())
    review_groups = int(group_summary_df["needs_review"].sum())
    multi_df = group_summary_df[group_summary_df["listing_count"] > 1]
    avg_multi_conf = round(float(multi_df["confidence"].mean()), 4) if not multi_df.empty else None
    avg_all_conf = round(float(group_summary_df["confidence"].mean()), 4) if not group_summary_df.empty else None

    summary = {
        "total_listings": n,
        "distinct_product_groups": len(clusters),
        "multi_listing_groups": multi_groups,
        "singleton_groups": singleton_groups,
        "listings_in_multi_groups": int(multi_df["listing_count"].sum()) if not multi_df.empty else 0,
        "duplicate_listings_collapsed": n - len(clusters),
        "review_flagged_groups": review_groups,
        "avg_confidence_all_groups": avg_all_conf,
        "avg_confidence_multi_groups": avg_multi_conf,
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


CANDIDATE_GROUP_COLUMNS = [
    "group_id",
    "canonical_product",
    "group_size",
    "best_heuristic_score",
    "min_member_score",
    "avg_member_score",
    "has_conflict",
    "conflicting_attributes",
    "unknown_attributes",
    "alias_notes",
    "price_spread_pct",
    "group_outcome",
]

CANDIDATE_MATCH_COLUMNS = [
    "id",
    "group_id",
    "seller",
    "title",
    "price",
    "heuristic_score",
    "text_score",
    "attr_match_ratio",
    "is_conflict",
    "conflicts",
    "agreements",
    "unknown_attrs",
    "alias_notes",
    "price_diff_pct",
    "explanation",
]


def evaluate_new_listing(
    catalog_df: pd.DataFrame,
    title: str,
    brand: str = "",
    category: str = "",
    specifications: str = "",
    price: float | None = None,
    catalog_result: PipelineResult | None = None,
    match_threshold: float = 0.72,
    review_threshold: float = 0.88,
    price_spread_review_pct: float = 30.0,
    top_k: int = 10,
) -> NewListingEvaluation:
    """Evaluate one hypothetical incoming listing against an existing catalog without mutating groups.

    Uses the exact same normalization, attribute extraction, compatible (category, brand)
    blocking, hybrid TF-IDF + RapidFuzz + conflict scoring, and complete-linkage rules
    as ``run_pipeline``.
    """
    data = validate_input_df(catalog_df)
    resolved = catalog_result or run_pipeline(
        df=data,
        match_threshold=match_threshold,
        review_threshold=review_threshold,
        price_spread_review_pct=price_spread_review_pct,
    )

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

    new_norm = normalize_listing_fields(
        title=str(title or "").strip(),
        details=str(specifications or "").strip(),
        brand=str(brand or "").strip(),
        category=str(category or "").strip(),
        canonical_brands=canonical_brands,
        brand_typo_map=brand_typo_map,
    )
    new_attr = extract_attributes(new_norm)

    empty_groups = _ensure_empty_dtypes(
        pd.DataFrame(columns=CANDIDATE_GROUP_COLUMNS),
        bool_cols=("has_conflict",),
        float_cols=("best_heuristic_score", "min_member_score", "avg_member_score", "price_spread_pct"),
        int_cols=("group_size",),
    )
    empty_matches = _ensure_empty_dtypes(
        pd.DataFrame(columns=CANDIDATE_MATCH_COLUMNS),
        bool_cols=("is_conflict",),
        float_cols=("price", "heuristic_score", "text_score", "attr_match_ratio", "price_diff_pct"),
    )

    n = len(data)
    if n == 0:
        return NewListingEvaluation(
            outcome="New Product",
            outcome_reason="Catalog is empty; no existing listings are available to compare against.",
            suggested_group_id=None,
            normalized_text=new_norm["norm_combined"],
            extracted_attributes=new_attr,
            candidate_groups_df=empty_groups,
            candidate_matches_df=empty_matches,
            candidates_checked=0,
            total_catalog_listings=0,
        )

    # Mirror src/blocker.py compatibility rules for the incoming listing
    new_brand = new_attr.brand.strip()
    new_cat = new_attr.category.strip() or "unknown"
    candidate_pairs: list[tuple[int, int]] = []
    new_idx = n
    for i, cat_attr in enumerate(attrs_list):
        c_brand = cat_attr.brand.strip()
        c_cat = cat_attr.category.strip() or "unknown"
        if c_cat != new_cat:
            continue
        if not new_brand or not c_brand or c_brand == new_brand:
            candidate_pairs.append((i, new_idx))

    if not candidate_pairs:
        return NewListingEvaluation(
            outcome="New Product",
            outcome_reason=(
                f"No compatible catalog listings found in block "
                f"(category='{new_cat}', brand='{new_brand or 'missing'}')."
            ),
            suggested_group_id=None,
            normalized_text=new_norm["norm_combined"],
            extracted_attributes=new_attr,
            candidate_groups_df=empty_groups,
            candidate_matches_df=empty_matches,
            candidates_checked=0,
            total_catalog_listings=n,
        )

    new_price = (
        float(price)
        if price is not None and np.isfinite(float(price))
        else float("nan")
    )
    all_texts = [rec["norm_combined"] for rec in norm_records] + [new_norm["norm_combined"]]
    all_attrs = attrs_list + [new_attr]
    all_prices = [float(p) if pd.notna(p) else float("nan") for p in data["price"].tolist()] + [new_price]

    scores = score_candidate_pairs(
        norm_texts=all_texts,
        attrs_list=all_attrs,
        prices=all_prices,
        pairs=candidate_pairs,
        match_threshold=match_threshold,
    )

    gid_by_idx = resolved.groups_df["group_id"].tolist()
    group_meta = resolved.group_summary_df.set_index("group_id")

    match_rows: list[dict[str, Any]] = []
    scores_by_group: dict[str, list[PairScore]] = {}
    for ps in scores:
        cat_i = ps.idx_a
        gid = gid_by_idx[cat_i]
        scores_by_group.setdefault(gid, []).append(ps)
        row = data.iloc[cat_i]
        match_rows.append(
            {
                "id": row["id"],
                "group_id": gid,
                "seller": row["seller"],
                "title": row["title"],
                "price": row["price"],
                "heuristic_score": ps.confidence,
                "text_score": ps.text_score,
                "attr_match_ratio": ps.attr_match_ratio,
                "is_conflict": ps.is_conflict,
                "conflicts": "; ".join(ps.conflicts),
                "agreements": "; ".join(ps.agreements),
                "unknown_attrs": "; ".join(ps.unknown_attrs),
                "alias_notes": "; ".join(ps.alias_notes),
                "price_diff_pct": ps.price_diff_pct,
                "explanation": ps.explanation,
            }
        )

    matches_df = pd.DataFrame(match_rows, columns=CANDIDATE_MATCH_COLUMNS)
    matches_df = matches_df.sort_values(
        ["is_conflict", "heuristic_score", "text_score"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    # Evaluate complete-linkage compatibility against every touched catalog group
    near_miss_floor = max(0.0, match_threshold - 0.14)
    group_rows: list[dict[str, Any]] = []
    for gid, g_scores in scores_by_group.items():
        if gid not in group_meta.index:
            continue
        meta = group_meta.loc[gid]
        member_count = int(meta["listing_count"])
        scored_count = len(g_scores)
        has_conflict = any(ps.is_conflict for ps in g_scores)
        all_members_scored = scored_count == member_count

        all_conflicts = sorted({c for ps in g_scores for c in ps.conflicts})
        all_unknowns = sorted({u for ps in g_scores for u in ps.unknown_attrs})
        all_aliases = sorted({a for ps in g_scores for a in ps.alias_notes})
        best_score = float(max(ps.confidence for ps in g_scores))
        min_score = float(min(ps.confidence for ps in g_scores))
        avg_score = float(np.mean([ps.confidence for ps in g_scores]))

        member_prices = resolved.match_results_df.loc[
            resolved.match_results_df["group_id"] == gid, "price"
        ].dropna().astype(float).tolist()
        if np.isfinite(new_price):
            member_prices.append(new_price)
        spread_pct = (
            (max(member_prices) - min(member_prices)) / max(member_prices) * 100.0
            if len(member_prices) >= 2 and max(member_prices) > 0
            else 0.0
        )

        has_shade_alias = any("shade alias" in a for a in all_aliases)
        if has_conflict:
            group_outcome = "Conflict (Blocked)"
        elif all_members_scored and min_score >= match_threshold:
            if (
                min_score < review_threshold
                or has_shade_alias
                or all_unknowns
                or spread_pct > price_spread_review_pct
            ):
                group_outcome = "Review"
            else:
                group_outcome = "Match"
        elif best_score >= near_miss_floor:
            group_outcome = "Review"
        else:
            group_outcome = "Below Threshold"

        group_rows.append(
            {
                "group_id": gid,
                "canonical_product": str(meta["canonical_product"]),
                "group_size": member_count,
                "best_heuristic_score": round(best_score, 4),
                "min_member_score": round(min_score, 4),
                "avg_member_score": round(avg_score, 4),
                "has_conflict": has_conflict,
                "conflicting_attributes": "; ".join(all_conflicts),
                "unknown_attributes": "; ".join(all_unknowns),
                "alias_notes": "; ".join(all_aliases),
                "price_spread_pct": round(spread_pct, 2),
                "group_outcome": group_outcome,
            }
        )

    groups_eval_df = _ensure_empty_dtypes(
        pd.DataFrame(group_rows, columns=CANDIDATE_GROUP_COLUMNS),
        bool_cols=("has_conflict",),
        float_cols=("best_heuristic_score", "min_member_score", "avg_member_score", "price_spread_pct"),
        int_cols=("group_size",),
    )
    if not groups_eval_df.empty:
        rank_map = {"Match": 0, "Review": 1, "Below Threshold": 2, "Conflict (Blocked)": 3}
        groups_eval_df["_rank"] = groups_eval_df["group_outcome"].map(rank_map).fillna(9)
        groups_eval_df = (
            groups_eval_df.sort_values(
                ["_rank", "min_member_score", "best_heuristic_score"],
                ascending=[True, False, False],
            )
            .drop(columns=["_rank"])
            .reset_index(drop=True)
        )

    # Determine overall outcome for the incoming listing
    match_groups = groups_eval_df[groups_eval_df["group_outcome"] == "Match"]
    review_groups = groups_eval_df[groups_eval_df["group_outcome"] == "Review"]
    conflict_groups = groups_eval_df[groups_eval_df["group_outcome"] == "Conflict (Blocked)"]

    if not match_groups.empty:
        top_g = match_groups.iloc[0]
        outcome = "Match"
        suggested_gid = str(top_g["group_id"])
        outcome_reason = (
            f"Matches all {int(top_g['group_size'])} listing(s) in {suggested_gid} "
            f"({top_g['canonical_product']}) with min heuristic score "
            f"{top_g['min_member_score']:.2f} (≥ {review_threshold:.2f} review threshold) "
            f"and zero conflicts or unknown attributes."
        )
    elif not review_groups.empty:
        top_g = review_groups.iloc[0]
        outcome = "Review"
        suggested_gid = str(top_g["group_id"])
        reasons: list[str] = []
        if float(top_g["min_member_score"]) < match_threshold:
            reasons.append(f"near-miss best score {top_g['best_heuristic_score']:.2f} (< {match_threshold:.2f})")
        elif float(top_g["min_member_score"]) < review_threshold:
            reasons.append(f"borderline min score {top_g['min_member_score']:.2f} (< {review_threshold:.2f})")
        if "shade alias" in str(top_g["alias_notes"]):
            reasons.append("color shade alias")
        if str(top_g["unknown_attributes"]).strip():
            reasons.append(f"unknown attrs ({top_g['unknown_attributes']})")
        if float(top_g["price_spread_pct"]) > price_spread_review_pct:
            reasons.append(f"price spread {top_g['price_spread_pct']:.1f}% > {price_spread_review_pct:.0f}%")
        reason_text = ", ".join(reasons) if reasons else "requires human confirmation"
        outcome_reason = (
            f"Potential candidate {suggested_gid} ({top_g['canonical_product']}) flagged for review: {reason_text}."
        )
    else:
        outcome = "New Product"
        suggested_gid = None
        if not conflict_groups.empty:
            outcome_reason = (
                f"Checked {len(candidate_pairs)} compatible candidate(s); "
                f"{len(conflict_groups)} candidate group(s) were blocked by hard attribute conflicts "
                f"and no non-conflicting group met the near-miss threshold ({near_miss_floor:.2f})."
            )
        else:
            outcome_reason = (
                f"Checked {len(candidate_pairs)} compatible candidate(s); none met the "
                f"near-miss heuristic threshold ({near_miss_floor:.2f})."
            )

    return NewListingEvaluation(
        outcome=outcome,
        outcome_reason=outcome_reason,
        suggested_group_id=suggested_gid,
        normalized_text=new_norm["norm_combined"],
        extracted_attributes=new_attr,
        candidate_groups_df=groups_eval_df.head(top_k).reset_index(drop=True),
        candidate_matches_df=matches_df.head(max(top_k * 2, 20)).reset_index(drop=True),
        candidates_checked=len(candidate_pairs),
        total_catalog_listings=n,
    )
