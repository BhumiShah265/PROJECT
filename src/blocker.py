"""Candidate blocking by compatible brand and category."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .attributes import ProductAttributes


@dataclass
class BlockingStats:
    """Diagnostics showing blocking efficiency."""

    total_listings: int
    total_possible_pairs: int
    candidate_pairs: int
    num_blocks: int
    reduction_pct: float


def generate_candidate_pairs(
    attrs_list: list[ProductAttributes],
) -> tuple[list[tuple[int, int]], BlockingStats]:
    """Generate unique candidate index pairs blocked by compatible brand & category.

    Listings with a missing brand fall back to blocking by ``(category, first_model_token)``
    so unseen or incomplete rows can still be matched safely without an O(N^2) scan.
    """
    n = len(attrs_list)
    total_possible = n * (n - 1) // 2

    blocks: dict[tuple[str, ...], list[int]] = defaultdict(list)
    missing_brand_indices: list[int] = []

    for idx, attr in enumerate(attrs_list):
        brand = attr.brand.strip()
        cat = attr.category.strip() or "unknown"
        if brand:
            blocks[(cat, brand)].append(idx)
        else:
            missing_brand_indices.append(idx)
            first_tok = (attr.model or "").split()[0] if attr.model else ""
            blocks[(cat, f"__nobrand__{first_tok}")].append(idx)

    pair_set: set[tuple[int, int]] = set()
    for indices in blocks.values():
        k = len(indices)
        if k < 2:
            continue
        for i in range(k):
            u = indices[i]
            for j in range(i + 1, k):
                v = indices[j]
                pair_set.add((u, v) if u < v else (v, u))

    # Cross-match missing-brand rows against same-category blocks
    if missing_brand_indices:
        by_cat: dict[str, list[int]] = defaultdict(list)
        for idx, attr in enumerate(attrs_list):
            by_cat[attr.category.strip() or "unknown"].append(idx)
        for u in missing_brand_indices:
            cat = attrs_list[u].category.strip() or "unknown"
            for v in by_cat[cat]:
                if u == v:
                    continue
                pair_set.add((u, v) if u < v else (v, u))

    pairs = sorted(pair_set)
    reduction = (1.0 - len(pairs) / total_possible) * 100.0 if total_possible else 0.0

    stats = BlockingStats(
        total_listings=n,
        total_possible_pairs=total_possible,
        candidate_pairs=len(pairs),
        num_blocks=len(blocks),
        reduction_pct=round(reduction, 2),
    )
    return pairs, stats
