"""Comprehensive unit and integration tests for Duplicate Listing Finder."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.attributes import ProductAttributes, extract_attributes
from src.clusterer import cluster_listings
from src.evaluation import compute_hybrid_vs_raw_tfidf, compute_pairwise_metrics, inspect_pair_with_pipeline
from src.normalizer import build_brand_typo_map, normalize_listing_fields
from src.pipeline import evaluate_new_listing, run_pipeline
from src.scorer import PairScore, score_candidate_pairs


def _norm_and_attr(title: str, details: str = "", brand: str = "Nexa", category: str = "Mobiles"):
    brands = {brand.lower()} if brand else set()
    typo_map = build_brand_typo_map(brands)
    norm = normalize_listing_fields(title, details, brand, category, brands, typo_map)
    return norm, extract_attributes(norm)


def test_promo_stripping_and_unit_normalization():
    norm, attr = _norm_and_attr(
        "5G Smartphoen Nexaa Note 11 - 8gb + 256gb | Midnight Black | Original | Sealed Pack ✅ Fast Delivery (Latest 2026 Model) with 1 Year Warranty"
    )
    assert "smartphoen" not in norm["norm_combined"]
    assert "smartphone" in norm["norm_combined"]
    assert "2026" not in norm["norm_combined"]
    assert "asli" not in norm["norm_combined"]
    assert attr.model == "note 11"
    assert attr.ram == "8gb"
    assert attr.storage == "256gb"
    assert attr.color == "black"
    assert attr.color_alias_kind == "exact_synonym"
    assert attr.condition is None  # "sealed pack" must NOT trigger renewed


def test_wattage_and_capacity_normalization():
    _, a1 = _norm_and_attr("PRISTINE Mixie Pro 750 Watt Mixer Grinder 3 Jars", "", "Pristine", "Kitchen")
    _, a2 = _norm_and_attr("Pristine Mixie Pro Mixer Grinder 3 Jars", "750W", "Pristine", "Kitchen")
    assert a1.wattage == "750w" and a2.wattage == "750w"
    assert a1.model == "mixie pro" and a2.model == "mixie pro"
    assert a1.pack_qty is None and a2.pack_qty is None  # "3 Jars" is NOT a pack of 3

    _, k1 = _norm_and_attr("Hydra Steel 1L Insulated Water Bottle", "Silver", "Hydra", "Home")
    _, k2 = _norm_and_attr("Hydra Steel 1000ml Insulated Water Bottle", "Silver", "Hydra", "Home")
    assert k1.capacity == k2.capacity == "1000ml"


def test_bedsheet_pillow_covers_not_pack_of_2():
    _, attr = _norm_and_attr(
        "Snuggle Cotton Classic Bedsheet with 2 Pillow Covers (King, White)",
        "",
        "Snuggle",
        "Home",
    )
    assert attr.pack_qty is None
    assert attr.size == "king"
    assert attr.color == "white"


def test_pack_of_2_and_combo_set_match_but_block_single():
    df = pd.DataFrame(
        [
            {"id": "1", "seller": "A", "brand": "Volta", "category": "Electronics", "title": "Volta PowerGo Slim Power Bank (10000 mAh, White)", "details": "", "price": 1369},
            {"id": "2", "seller": "B", "brand": "Volta", "category": "Electronics", "title": "Pack of 2 - Volta PowerGo Slim Power Bank (10000mAh, White)", "details": "", "price": 2499},
            {"id": "3", "seller": "C", "brand": "Volta", "category": "Electronics", "title": "Voltaa PowerGo Slim 10000 mAh White Power Bank Combo Set of 2", "details": "", "price": 2789},
        ]
    )
    res = run_pipeline(df)
    gid_map = res.groups_df.set_index("id")["group_id"].to_dict()
    assert gid_map["2"] == gid_map["3"]
    assert gid_map["1"] != gid_map["2"]


def test_renewed_and_refurbished_merge_but_never_with_new():
    df = pd.DataFrame(
        [
            {"id": "new1", "seller": "A", "brand": "Nexa", "category": "Mobiles", "title": "Nexa P8 5G Smartphone 8GB/256GB Midnight Black | Original | Sealed Pack", "details": "", "price": 18529},
            {"id": "ren1", "seller": "B", "brand": "Nexa", "category": "Mobiles", "title": "(Renewed) Nexa P8 5G Smartphone (Black, 8gb + 256gb) - asli product, sealed", "details": "", "price": 12929},
            {"id": "ren2", "seller": "C", "brand": "Nexa", "category": "Mobiles", "title": "Nexa P8 8GB 256GB Black 5G Smartphone - Refurbished", "details": "", "price": 13400},
        ]
    )
    res = run_pipeline(df)
    gid_map = res.groups_df.set_index("id")["group_id"].to_dict()
    assert gid_map["ren1"] == gid_map["ren2"]
    assert gid_map["new1"] != gid_map["ren1"]


def test_model_variants_and_accessories_never_merge():
    df = pd.DataFrame(
        [
            {"id": "c1", "seller": "A", "brand": "Shieldz", "category": "Mobile Accessories", "title": "Silicone Case Compatible with Nexa P7", "details": "Transparent shockproof cover.", "price": 249},
            {"id": "c2", "seller": "B", "brand": "Shieldz", "category": "Mobile Accessories", "title": "Silicone Case Compatible with Nexa P7 Pro", "details": "Transparent shockproof cover.", "price": 329},
            {"id": "c3", "seller": "C", "brand": "Shieldz", "category": "Mobile Accessories", "title": "Silicone Case Compatible with Zentro Z5", "details": "Transparent shockproof cover.", "price": 239},
        ]
    )
    res = run_pipeline(df)
    assert res.groups_df["group_id"].nunique() == 3


def test_missing_attribute_is_unknown_not_identical():
    n1, a1 = _norm_and_attr("Kairo Fit 3 Smartwatch (41mm, Black)", "", "Kairo", "Wearables")
    n2, a2 = _norm_and_attr("Kairo Fit 3 Smartwatch (Black)", "", "Kairo", "Wearables")
    scores = score_candidate_pairs(
        norm_texts=[n1["norm_combined"], n2["norm_combined"]],
        attrs_list=[a1, a2],
        prices=[3500.0, 3500.0],
        pairs=[(0, 1)],
    )
    ps = scores[0]
    assert not ps.is_conflict
    assert "size" in ps.unknown_attrs
    # Unknown attribute must NOT count as a matched attribute
    assert ps.attr_match_ratio < 1.0


def test_transitive_merge_prevented_by_complete_linkage():
    # A (size UK 7) ~ B (missing size) and B ~ C (size UK 8), but A conflicts with C!
    attrs = [
        ProductAttributes(brand="trekline", category="footwear", model="runner 4", size="uk7", color="grey"),
        ProductAttributes(brand="trekline", category="footwear", model="runner 4", size=None, color="grey"),
        ProductAttributes(brand="trekline", category="footwear", model="runner 4", size="uk8", color="grey"),
    ]
    pair_scores = [
        PairScore(0, 1, 0.85, 0.85, 0.88, 0.90, 0.67, 0.87, 0.84, False, True),
        PairScore(1, 2, 0.85, 0.85, 0.88, 0.90, 0.67, 0.87, 0.83, False, True),
        PairScore(0, 2, 0.85, 0.85, 0.88, 0.90, 0.50, 0.87, 0.0, True, False, conflicts=["size (uk7 vs uk8)"]),
    ]
    clusters, blocked = cluster_listings(
        n_listings=3,
        pair_scores=pair_scores,
        attrs_list=attrs,
        prices=[2500.0, 2500.0, 2500.0],
        match_threshold=0.72,
    )
    assert blocked >= 1
    assert len(clusters) == 2
    for cl in clusters:
        assert not (0 in cl.member_indices and 2 in cl.member_indices)


def test_full_500_dataset_invariants():
    data_path = Path("data/listings.csv")
    assert data_path.exists()
    df = pd.read_csv(data_path)
    res = run_pipeline(df)

    # Mandatory output contract
    assert len(res.groups_df) == 500
    assert list(res.groups_df.columns) == ["id", "group_id"]
    assert res.groups_df["id"].isna().sum() == 0
    assert res.groups_df["group_id"].isna().sum() == 0
    assert res.groups_df["id"].nunique() == 500
    assert set(res.groups_df["id"]) == set(df["id"])

    # Every multi-listing group must have zero conflicting extracted attributes
    check_cols = [
        "brand", "category", "product_type", "extracted_model",
        "extracted_compatible_with", "extracted_ram", "extracted_storage",
        "extracted_color", "extracted_size", "extracted_capacity",
        "extracted_wattage", "extracted_condition", "extracted_pack_qty",
    ]
    for gid, grp in res.match_results_df.groupby("group_id"):
        if len(grp) < 2:
            continue
        for col in check_cols:
            assert grp[col].fillna("").astype(str).nunique() == 1, (
                f"Group {gid} has conflicting {col}: {grp[col].unique().tolist()}"
            )

    # Specific tricky traps from dataset
    gmap = res.groups_df.set_index("id")["group_id"].to_dict()
    assert gmap["L-003"] != gmap["L-004"]  # New vs Certified Renewed Nexa P8
    assert gmap["L-004"] == gmap["L-143"] == gmap["L-401"]  # Renewed Nexa P8 8/256 Black
    assert gmap["L-016"] == gmap["L-362"] == gmap["L-365"]  # Shieldz Nexa P7
    assert gmap["L-016"] != gmap["L-064"]  # P7 case vs P7 Pro case
    assert gmap["L-064"] != gmap["L-295"]  # P7 Pro case vs Zentro Z5 case
    assert gmap["L-070"] != gmap["L-093"]  # Single vs Pack of 2 Buds 3 Lite
    assert gmap["L-093"] == gmap["L-160"]  # Pack of 2 == Combo Set of 2
    assert gmap["L-262"] == gmap["L-305"] == gmap["L-349"]  # Certified Renewed == Refurbished
    assert gmap["L-197"] == gmap["L-278"] == gmap["L-480"]  # Renewed Kairo Fit 3 Rose/Pink Gold


def test_pairwise_evaluation_metrics():
    truth = pd.DataFrame({"id": ["1", "2", "3", "4"], "group_id": ["A", "A", "B", "C"]})
    pred = pd.DataFrame({"id": ["1", "2", "3", "4"], "group_id": ["X", "X", "Y", "Y"]})
    metrics = compute_pairwise_metrics(pred, truth)
    assert metrics["true_positives"] == 1   # (1, 2)
    assert metrics["false_positives"] == 1  # (3, 4)
    assert metrics["false_negatives"] == 0
    assert metrics["pairwise_precision"] == pytest.approx(0.5)
    assert metrics["pairwise_recall"] == pytest.approx(1.0)
    assert metrics["pairwise_f1"] == pytest.approx(2 / 3, abs=1e-4)


def test_empty_and_zero_candidate_datasets():
    empty_df = pd.DataFrame(
        columns=["id", "seller", "brand", "category", "title", "details", "price"]
    )
    empty_res = run_pipeline(empty_df)
    assert empty_res.summary["total_listings"] == 0
    assert empty_res.summary["distinct_product_groups"] == 0
    assert empty_res.summary["avg_confidence_all_groups"] is None
    assert empty_res.summary["avg_confidence_multi_groups"] is None
    assert empty_res.groups_df.empty
    assert empty_res.match_results_df.empty
    assert empty_res.group_summary_df.empty
    assert empty_res.pair_scores_df.empty

    zero_cand_df = pd.DataFrame(
        [
            {
                "id": "S-1",
                "seller": "A",
                "brand": "BrandOne",
                "category": "Audio",
                "title": "BrandOne Earbuds X1",
                "details": "Black",
                "price": 1999,
            },
            {
                "id": "S-2",
                "seller": "B",
                "brand": "BrandTwo",
                "category": "Mobiles",
                "title": "BrandTwo Phone Y2 8GB 128GB",
                "details": "Blue",
                "price": 14999,
            },
        ]
    )
    zc_res = run_pipeline(zero_cand_df)
    assert zc_res.summary["total_listings"] == 2
    assert zc_res.summary["distinct_product_groups"] == 2
    assert zc_res.summary["candidate_pairs_evaluated"] == 0
    assert zc_res.summary["avg_confidence_multi_groups"] is None
    assert zc_res.summary["avg_confidence_all_groups"] == pytest.approx(1.0)
    assert zc_res.pair_scores_df.empty


def test_evaluate_new_listing_outcomes():
    catalog = pd.DataFrame(
        [
            {
                "id": "C-1",
                "seller": "DealsHub",
                "brand": "Auralis",
                "category": "Audio",
                "title": "Auralis Buds 4 Wireless Earbuds | Original | Sealed Pack",
                "details": "Lavender",
                "price": 1859,
            },
            {
                "id": "C-2",
                "seller": "MegaMart",
                "brand": "Auralis",
                "category": "Audio",
                "title": "Auralis Buds 4 Wireless Earbuds - Lavender",
                "details": "Sealed Pack",
                "price": 1899,
            },
        ]
    )
    cat_res = run_pipeline(catalog)
    original_groups = cat_res.groups_df.copy()

    # Exact match with existing group
    match_eval = evaluate_new_listing(
        catalog_df=catalog,
        title="Auralis Buds 4 Wireless Earbuds (Lavender)",
        brand="Auralis",
        category="Audio",
        specifications="Sealed Pack",
        price=1829,
        catalog_result=cat_res,
    )
    assert match_eval.outcome == "Match"
    assert match_eval.suggested_group_id == "G-001"
    assert not match_eval.candidate_groups_df.empty

    # Conflict blocked (Certified Renewed vs Standard) -> New Product
    conflict_eval = evaluate_new_listing(
        catalog_df=catalog,
        title="Auralis Buds 4 Wireless Earbuds Certified Renewed",
        brand="Auralis",
        category="Audio",
        specifications="Lavender",
        price=1199,
        catalog_result=cat_res,
    )
    assert conflict_eval.outcome == "New Product"
    assert conflict_eval.suggested_group_id is None
    assert (conflict_eval.candidate_groups_df["group_outcome"] == "Conflict (Blocked)").any()

    # Shade alias / unknown attribute -> Review
    review_eval = evaluate_new_listing(
        catalog_df=catalog,
        title="Auralis Buds 4 Wireless Earbuds",
        brand="Auralis",
        category="Audio",
        specifications="",
        price=1850,
        catalog_result=cat_res,
    )
    assert review_eval.outcome == "Review"
    assert review_eval.suggested_group_id == "G-001"

    # Catalog groups must remain untouched
    pd.testing.assert_frame_equal(cat_res.groups_df, original_groups)


def test_hybrid_vs_raw_tfidf_comparison():
    # Empty input returns empty comparison cleanly
    empty_df = pd.DataFrame(columns=["id", "seller", "brand", "category", "title", "details", "price"])
    empty_res = run_pipeline(empty_df)
    empty_comp = compute_hybrid_vs_raw_tfidf(
        raw_df=empty_df,
        pair_df=empty_res.pair_scores_df,
        match_df=empty_res.match_results_df,
    )
    assert empty_comp.pairs_df.empty
    assert empty_comp.rejected_high_tfidf_df.empty
    assert empty_comp.rescued_low_tfidf_df.empty
    assert empty_comp.summary["candidate_pairs"] == 0

    # Real dataset dynamically surfaces both high-TF-IDF conflicts and low-TF-IDF matches
    raw_df = pd.read_csv(Path("data/listings.csv"))
    res = run_pipeline(raw_df)
    comp = compute_hybrid_vs_raw_tfidf(
        raw_df=raw_df,
        pair_df=res.pair_scores_df,
        match_df=res.match_results_df,
        match_threshold=0.72,
        raw_high_cutoff=0.50,
        raw_low_cutoff=0.55,
    )
    assert comp.summary["candidate_pairs"] == len(res.pair_scores_df)
    assert not comp.rejected_high_tfidf_df.empty
    assert (comp.rejected_high_tfidf_df["is_conflict"]).all()
    assert (comp.rejected_high_tfidf_df["raw_tfidf"] >= 0.50).all()

    assert not comp.rescued_low_tfidf_df.empty
    assert (comp.rescued_low_tfidf_df["same_group"]).all()
    assert (comp.rescued_low_tfidf_df["raw_tfidf"] < 0.55).all()
    assert (comp.rescued_low_tfidf_df["attr_match_ratio"] > 0).all()


def test_original_dataset_produces_168_groups_and_pair_inspector_helper():
    raw_df = pd.read_csv(Path("data/listings.csv"))
    res = run_pipeline(raw_df)
    assert res.summary["total_listings"] == 500
    assert res.summary["distinct_product_groups"] == 168

    # Verify the existing matching functions used by Pair Inspector produce expected conflict & match
    by_id = raw_df.set_index("id")
    conflict_insp = inspect_pair_with_pipeline(
        catalog_df=raw_df,
        listing_a=by_id.loc["L-003"].to_dict(),
        listing_b=by_id.loc["L-004"].to_dict(),
        match_threshold=0.72,
    )
    assert conflict_insp["passes_blocking"] is True
    assert conflict_insp["pair_score"].is_conflict is True
    assert conflict_insp["pair_score"].is_match is False

    match_insp = inspect_pair_with_pipeline(
        catalog_df=raw_df,
        listing_a=by_id.loc["L-004"].to_dict(),
        listing_b=by_id.loc["L-143"].to_dict(),
        match_threshold=0.72,
    )
    assert match_insp["passes_blocking"] is True
    assert match_insp["pair_score"].is_conflict is False
    assert match_insp["pair_score"].is_match is True
