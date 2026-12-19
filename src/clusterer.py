"""Constraint-aware complete-linkage clustering preventing invalid transitive merges."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .attributes import ProductAttributes
from .scorer import PairScore


@dataclass
class ClusterInfo:
    """Metadata and audit signals for a single resolved product group."""

    group_id: str
    member_indices: list[int]
    avg_confidence: float
    min_pair_confidence: float
    needs_review: bool
    review_reasons: list[str] = field(default_factory=list)
    explanation: str = ""
    blocked_transitives: int = 0


def _canonical_key(idx_a: int, idx_b: int) -> tuple[int, int]:
    return (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)


def cluster_listings(
    n_listings: int,
    pair_scores: list[PairScore],
    attrs_list: list[ProductAttributes],
    prices: list[float],
    match_threshold: float = 0.72,
    review_threshold: float = 0.88,
    price_spread_review_pct: float = 30.0,
) -> tuple[list[ClusterInfo], int]:
    """Perform constraint-aware complete-linkage agglomerative clustering.

    Two clusters C1 and C2 may merge ONLY if:
      1. No pair (u in C1, v in C2) has a hard attribute conflict.
      2. Every cross-cluster pair (u in C1, v in C2) is scored and meets ``match_threshold``
         (prevents loose transitive chain merges such as A~B~C where A and C differ).
    """
    score_lookup: dict[tuple[int, int], PairScore] = {}
    conflict_pairs: set[tuple[int, int]] = set()
    eligible_edges: list[PairScore] = []

    for ps in pair_scores:
        key = _canonical_key(ps.idx_a, ps.idx_b)
        score_lookup[key] = ps
        if ps.is_conflict:
            conflict_pairs.add(key)
        elif ps.is_match:
            eligible_edges.append(ps)

    # Sort descending so the strongest, cleanest pairs merge first
    eligible_edges.sort(key=lambda p: (p.confidence, p.attr_match_ratio, p.text_score), reverse=True)

    # Track cluster membership dynamically
    clusters: dict[int, set[int]] = {i: {i} for i in range(n_listings)}
    node_to_cluster: list[int] = list(range(n_listings))
    blocked_transitive_merges = 0
    cluster_blocked_hits: dict[int, int] = {i: 0 for i in range(n_listings)}

    for edge in eligible_edges:
        ca = node_to_cluster[edge.idx_a]
        cb = node_to_cluster[edge.idx_b]
        if ca == cb:
            continue

        members_a = clusters[ca]
        members_b = clusters[cb]

        # Complete-linkage hard constraint & similarity verification across C_a x C_b
        can_merge = True
        conflict_hit = False
        for u in members_a:
            for v in members_b:
                key = _canonical_key(u, v)
                if key in conflict_pairs:
                    can_merge = False
                    conflict_hit = True
                    break
                ps = score_lookup.get(key)
                if ps is None or ps.confidence < match_threshold:
                    can_merge = False
                    break
            if not can_merge:
                break

        if not can_merge:
            if conflict_hit:
                blocked_transitive_merges += 1
                cluster_blocked_hits[ca] = cluster_blocked_hits.get(ca, 0) + 1
                cluster_blocked_hits[cb] = cluster_blocked_hits.get(cb, 0) + 1
            continue

        # Merge smaller cluster into larger cluster (tie-break by smaller id)
        if len(members_b) > len(members_a) or (len(members_b) == len(members_a) and cb < ca):
            ca, cb = cb, ca
            members_a, members_b = members_b, members_a

        members_a.update(members_b)
        cluster_blocked_hits[ca] = cluster_blocked_hits.get(ca, 0) + cluster_blocked_hits.get(cb, 0)
        for node in members_b:
            node_to_cluster[node] = ca
        del clusters[cb]

    # Build deterministic ordering by smallest listing index in each cluster
    ordered_groups = sorted(clusters.items(), key=lambda kv: min(kv[1]))

    # Index near-miss pairs for singleton review detection
    near_miss_by_node: dict[int, list[PairScore]] = {i: [] for i in range(n_listings)}
    for ps in pair_scores:
        if not ps.is_conflict and (match_threshold - 0.14) <= ps.confidence < match_threshold:
            near_miss_by_node[ps.idx_a].append(ps)
            near_miss_by_node[ps.idx_b].append(ps)

    result_clusters: list[ClusterInfo] = []
    for group_num, (cid, member_set) in enumerate(ordered_groups, start=1):
        members = sorted(member_set)
        group_id = f"G-{group_num:03d}"
        review_reasons: list[str] = []
        blocked_hits = cluster_blocked_hits.get(cid, 0)

        if len(members) == 1:
            idx = members[0]
            near_misses = near_miss_by_node.get(idx, [])
            if near_misses:
                best_nm = max(near_misses, key=lambda p: p.confidence)
                conf = round(1.0 - max(0.0, best_nm.confidence - 0.5) * 0.5, 4)
                review_reasons.append(
                    f"Singleton with near-miss candidate (sim={best_nm.confidence:.2f})"
                )
                explanation = (
                    f"Singleton listing (no duplicate above threshold {match_threshold:.2f}; "
                    f"closest non-conflicting score={best_nm.confidence:.2f})."
                )
                needs_review = True
            else:
                conf = 1.0
                if not attrs_list[idx].brand:
                    review_reasons.append("Missing brand column")
                    conf = 0.85
                if not attrs_list[idx].model:
                    review_reasons.append("No model identifier extracted")
                    conf = min(conf, 0.85)
                explanation = (
                    "Singleton listing: no compatible duplicate candidates found "
                    "(distinct product or unique variant/condition/pack)."
                )
                needs_review = len(review_reasons) > 0
            min_conf = conf
        else:
            intra_scores: list[PairScore] = []
            for a_pos in range(len(members)):
                for b_pos in range(a_pos + 1, len(members)):
                    ps = score_lookup[_canonical_key(members[a_pos], members[b_pos])]
                    intra_scores.append(ps)

            confs = [p.confidence for p in intra_scores]
            avg_conf = float(np.mean(confs))
            min_conf = float(np.min(confs))
            conf = round(avg_conf, 4)
            min_conf = round(min_conf, 4)

            # Aggregate unique agreements, aliases, and unknowns
            all_agreements = sorted({ag for p in intra_scores for ag in p.agreements})
            all_aliases = sorted({al for p in intra_scores for al in p.alias_notes})
            all_unknowns = sorted({un for p in intra_scores for un in p.unknown_attrs})

            valid_prices = [float(prices[m]) for m in members if np.isfinite(prices[m])]
            price_spread_pct = 0.0
            if len(valid_prices) >= 2 and max(valid_prices) > 0:
                price_spread_pct = (max(valid_prices) - min(valid_prices)) / max(valid_prices) * 100.0

            if min_conf < review_threshold:
                review_reasons.append(f"Minimum pair confidence {min_conf:.2f} < {review_threshold:.2f}")
            if any("shade alias" in al for al in all_aliases):
                review_reasons.append("Merged via color shade alias: " + ", ".join(al for al in all_aliases if "shade alias" in al))
            if all_unknowns:
                review_reasons.append("Contains missing/unknown attribute(s): " + ", ".join(all_unknowns))
            if price_spread_pct > price_spread_review_pct:
                review_reasons.append(f"High price spread ({price_spread_pct:.1f}%) across sellers")
            if blocked_hits > 0:
                review_reasons.append(f"Transitive conflict guarded ({blocked_hits} merge(s) blocked)")

            parts = []
            if all_agreements:
                parts.append("Matched on " + ", ".join(all_agreements))
            if all_aliases:
                parts.append("Aliases: " + "; ".join(all_aliases))
            if all_unknowns:
                parts.append("Unknown attrs: " + ", ".join(all_unknowns))
            parts.append(
                f"Avg confidence {conf:.2f} (min pair {min_conf:.2f}, "
                f"avg text sim {np.mean([p.text_score for p in intra_scores]):.2f})"
            )
            explanation = " | ".join(parts)
            needs_review = len(review_reasons) > 0

        result_clusters.append(
            ClusterInfo(
                group_id=group_id,
                member_indices=members,
                avg_confidence=conf,
                min_pair_confidence=min_conf,
                needs_review=needs_review,
                review_reasons=review_reasons,
                explanation=explanation,
                blocked_transitives=blocked_hits,
            )
        )

    return result_clusters, blocked_transitive_merges
