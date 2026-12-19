"""Hybrid pairwise similarity scoring, conflict detection, and confidence explanations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .attributes import ProductAttributes

# Canonicalize condition & color alias phrases purely for similarity vectorization/fuzzy comparison.
# Original raw strings remain preserved for display and explicit alias audit notes.
_SIMILARITY_CANON_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bcertified\s+renewed\b", re.I), "renewed"),
    (re.compile(r"\brefurbished\b", re.I), "renewed"),
    (re.compile(r"\b(?:midnight|matte|jet)\s+black\b", re.I), "black"),
    (re.compile(r"\bocean\s+blue\b", re.I), "blue"),
    (re.compile(r"\bnavy\s+blue\b", re.I), "navy"),
    (re.compile(r"\brose\s+gold\b", re.I), "pink gold"),
    (re.compile(r"\bsky\s+blue\b", re.I), "light blue"),
    (re.compile(r"\bmint\s+green\b", re.I), "green"),
    (re.compile(r"\b(?:space|dark)\s+gr[ae]y\b", re.I), "grey"),
    (re.compile(r"\bgray\b", re.I), "grey"),
]


def _canonicalize_for_similarity(text: str) -> str:
    t = text
    for pat, repl in _SIMILARITY_CANON_RULES:
        t = pat.sub(repl, t)
    return re.sub(r"\s+", " ", t).strip()

# Default hybrid scoring weights (sum to 1.0)
DEFAULT_WEIGHTS: dict[str, float] = {
    "word_tfidf": 0.25,
    "char_tfidf": 0.25,
    "fuzz_sort": 0.25,
    "fuzz_set": 0.15,
    "attr_match": 0.10,
}

# Variant attributes where missing = UNKNOWN (not identical), differing = HARD CONFLICT
VARIANT_ATTRS: tuple[str, ...] = (
    "product_type",
    "model",
    "compatible_with",
    "ram",
    "storage",
    "color",
    "size",
    "capacity",
    "wattage",
)


@dataclass
class PairScore:
    """Detailed evaluation for a candidate pair (i, j)."""

    idx_a: int
    idx_b: int
    word_tfidf: float
    char_tfidf: float
    fuzz_sort: float
    fuzz_set: float
    attr_match_ratio: float
    text_score: float
    confidence: float
    is_conflict: bool
    is_match: bool
    conflicts: list[str] = field(default_factory=list)
    agreements: list[str] = field(default_factory=list)
    unknown_attrs: list[str] = field(default_factory=list)
    alias_notes: list[str] = field(default_factory=list)
    price_diff_pct: float | None = None
    explanation: str = ""


def _normalize_model_key(model: str | None) -> str | None:
    if not model:
        return None
    # Sort tokens so "11 note" and "note 11" compare identically
    return " ".join(sorted(model.lower().split()))


def _compare_attributes(
    a: ProductAttributes,
    b: ProductAttributes,
) -> tuple[list[str], list[str], list[str], list[str], float, float]:
    """Compare structured attributes with strict conflict & unknown semantics.

    Returns:
        (conflicts, agreements, unknown_attrs, alias_notes, attr_match_ratio, penalty)
    """
    conflicts: list[str] = []
    agreements: list[str] = []
    unknown_attrs: list[str] = []
    alias_notes: list[str] = []
    penalty = 0.0

    # 1. Marketplace-convention hard guards: condition & pack_qty
    # New/single listings omit "New" / "Pack of 1", while renewed and multi-packs mark them.
    if a.condition != b.condition:
        ca = a.condition or "standard"
        cb = b.condition or "standard"
        conflicts.append(f"condition ({ca} vs {cb})")
    elif a.condition is not None:
        agreements.append(f"condition={a.condition}")

    if a.pack_qty != b.pack_qty:
        pa = f"pack of {a.pack_qty}" if a.pack_qty is not None else "single (1)"
        pb = f"pack of {b.pack_qty}" if b.pack_qty is not None else "single (1)"
        conflicts.append(f"pack_qty ({pa} vs {pb})")
    elif a.pack_qty is not None:
        agreements.append(f"pack_qty={a.pack_qty}")

    # 2. Variant/spec attributes: missing is UNKNOWN (never treated as identical)
    applicable = 0
    matched = 0

    for field_name in VARIANT_ATTRS:
        va = getattr(a, field_name)
        vb = getattr(b, field_name)

        if va is None and vb is None:
            continue

        applicable += 1
        if va is None or vb is None:
            unknown_attrs.append(field_name)
            # Missing key attribute introduces uncertainty (never rewarded as match)
            penalty += 0.06 if field_name in {"model", "ram", "storage", "size", "capacity", "wattage", "compatible_with"} else 0.04
            continue

        if field_name == "model":
            ka = _normalize_model_key(va)
            kb = _normalize_model_key(vb)
            if ka == kb:
                matched += 1
                agreements.append(f"model={va}")
            else:
                conflicts.append(f"model ({va} vs {vb})")
        elif field_name == "compatible_with":
            ka = _normalize_model_key(va)
            kb = _normalize_model_key(vb)
            if ka == kb:
                matched += 1
                agreements.append(f"compatible_with={va}")
            else:
                conflicts.append(f"compatible_with ({va} vs {vb})")
        elif field_name == "color":
            if va == vb:
                matched += 1
                if (
                    a.color_alias_kind == "shade_synonym"
                    or b.color_alias_kind == "shade_synonym"
                ) and a.raw_color != b.raw_color:
                    alias_notes.append(f"color shade alias ({a.raw_color} ≈ {b.raw_color})")
                    penalty += 0.07
                elif (
                    a.color_alias_kind == "exact_synonym"
                    or b.color_alias_kind == "exact_synonym"
                ) and a.raw_color != b.raw_color:
                    alias_notes.append(f"color synonym ({a.raw_color} = {b.raw_color})")
                    penalty += 0.02
                agreements.append(f"color={va}")
            else:
                conflicts.append(f"color ({a.raw_color or va} vs {b.raw_color or vb})")
        else:
            if va == vb:
                matched += 1
                disp = a.capacity_display if field_name == "capacity" and a.capacity_display else va
                agreements.append(f"{field_name}={disp}")
            else:
                da = a.capacity_display if field_name == "capacity" and a.capacity_display else va
                db = b.capacity_display if field_name == "capacity" and b.capacity_display else vb
                conflicts.append(f"{field_name} ({da} vs {db})")

    attr_match_ratio = matched / applicable if applicable > 0 else 0.0
    return conflicts, agreements, unknown_attrs, alias_notes, attr_match_ratio, penalty


def _compute_price_diff_pct(price_a: float | None, price_b: float | None) -> float | None:
    if price_a is None or price_b is None:
        return None
    if not (np.isfinite(price_a) and np.isfinite(price_b)):
        return None
    denom = max(float(price_a), float(price_b), 1e-6)
    return abs(float(price_a) - float(price_b)) / denom * 100.0


def score_candidate_pairs(
    norm_texts: list[str],
    attrs_list: list[ProductAttributes],
    prices: list[float],
    pairs: list[tuple[int, int]],
    match_threshold: float = 0.72,
    weights: dict[str, float] | None = None,
) -> list[PairScore]:
    """Compute hybrid text + attribute scores for all blocked candidate pairs."""
    if not pairs:
        return []

    w = weights or DEFAULT_WEIGHTS

    # Prepend canonical brand & normalize condition/color synonyms purely for similarity scoring
    corpus = [
        _canonicalize_for_similarity(f"{attr.brand} {txt}".strip() if attr.brand else txt)
        for attr, txt in zip(attrs_list, norm_texts)
    ]

    word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+(?:\.\w+)?\b")
    word_mat = word_vec.fit_transform(corpus)

    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    char_mat = char_vec.fit_transform(corpus)

    # Vectorized cosine lookup only for blocked pairs (avoids full NxN dense matrix at scale)
    idx_a_arr = np.array([p[0] for p in pairs], dtype=np.int32)
    idx_b_arr = np.array([p[1] for p in pairs], dtype=np.int32)

    word_sims = np.asarray(word_mat[idx_a_arr].multiply(word_mat[idx_b_arr]).sum(axis=1)).ravel()
    char_sims = np.asarray(char_mat[idx_a_arr].multiply(char_mat[idx_b_arr]).sum(axis=1)).ravel()

    results: list[PairScore] = []
    for k, (i, j) in enumerate(pairs):
        ta = corpus[i]
        tb = corpus[j]
        word_sim = float(np.clip(word_sims[k], 0.0, 1.0))
        char_sim = float(np.clip(char_sims[k], 0.0, 1.0))
        fuzz_sort = float(fuzz.token_sort_ratio(ta, tb)) / 100.0
        fuzz_set = float(fuzz.token_set_ratio(ta, tb)) / 100.0

        conflicts, agreements, unknown_attrs, alias_notes, attr_ratio, penalty = _compare_attributes(
            attrs_list[i], attrs_list[j]
        )

        text_score = (
            w["word_tfidf"] * word_sim
            + w["char_tfidf"] * char_sim
            + w["fuzz_sort"] * fuzz_sort
            + w["fuzz_set"] * fuzz_set
        ) / (w["word_tfidf"] + w["char_tfidf"] + w["fuzz_sort"] + w["fuzz_set"])

        raw_score = (
            w["word_tfidf"] * word_sim
            + w["char_tfidf"] * char_sim
            + w["fuzz_sort"] * fuzz_sort
            + w["fuzz_set"] * fuzz_set
            + w["attr_match"] * attr_ratio
        )

        price_diff = _compute_price_diff_pct(prices[i], prices[j])
        price_penalty = 0.0
        if price_diff is not None and price_diff > 35.0:
            price_penalty = 0.06
        elif price_diff is not None and price_diff > 25.0:
            price_penalty = 0.02

        is_conflict = len(conflicts) > 0

        # Track condition wording equivalence (e.g., Certified Renewed vs Refurbished)
        if attrs_list[i].condition == "renewed" and attrs_list[j].condition == "renewed":
            has_refurb_i = "refurbished" in norm_texts[i]
            has_refurb_j = "refurbished" in norm_texts[j]
            if has_refurb_i != has_refurb_j:
                alias_notes.append("condition synonym (renewed = refurbished)")

        if is_conflict:
            confidence = 0.0
            is_match = False
            explanation = "BLOCKED (conflict): " + "; ".join(conflicts)
        else:
            # Soft calibration combining hybrid score with attribute uncertainty/alias adjustments
            confidence = float(np.clip(raw_score - penalty - price_penalty, 0.0, 1.0))
            # If both have matching model + all present attributes agree + strong text score, confirm match
            both_have_model = (
                attrs_list[i].model is not None and attrs_list[j].model is not None
            )
            if both_have_model and attr_ratio >= 0.99 and text_score >= 0.65:
                confidence = max(confidence, float(np.clip(0.82 + 0.17 * text_score - penalty - price_penalty, 0.0, 0.99)))
            is_match = confidence >= match_threshold

            parts: list[str] = []
            if agreements:
                parts.append("matched " + ", ".join(agreements))
            if alias_notes:
                parts.append("; ".join(alias_notes))
            if unknown_attrs:
                parts.append("unknown: " + ", ".join(unknown_attrs))
            if price_diff is not None and price_diff > 25.0:
                parts.append(f"price spread {price_diff:.1f}%")
            parts.append(
                f"word={word_sim:.2f}, char={char_sim:.2f}, fuzz_sort={fuzz_sort:.2f}, fuzz_set={fuzz_set:.2f}"
            )
            prefix = "MATCH" if is_match else "NO MATCH (below threshold)"
            explanation = f"{prefix}: " + " | ".join(parts)

        results.append(
            PairScore(
                idx_a=i,
                idx_b=j,
                word_tfidf=round(word_sim, 4),
                char_tfidf=round(char_sim, 4),
                fuzz_sort=round(fuzz_sort, 4),
                fuzz_set=round(fuzz_set, 4),
                attr_match_ratio=round(attr_ratio, 4),
                text_score=round(text_score, 4),
                confidence=round(confidence, 4),
                is_conflict=is_conflict,
                is_match=is_match,
                conflicts=conflicts,
                agreements=agreements,
                unknown_attrs=unknown_attrs,
                alias_notes=alias_notes,
                price_diff_pct=round(price_diff, 2) if price_diff is not None else None,
                explanation=explanation,
            )
        )

    return results
