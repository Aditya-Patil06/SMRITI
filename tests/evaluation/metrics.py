"""Standard Information Retrieval (IR) evaluation metrics for SMRITI.

Metric definitions (for a ranked list `ranked_ids` and relevance map `rel_grades`):
- Recall@K:    |top_K ∩ relevant| / |relevant| (1.0 when relevant set is empty and no forbidden leaked)
- Precision@K: |top_K ∩ relevant| / min(K, len(top_K)) (0.0 when top_K is empty)
- MRR:         1 / rank_of_first_relevant (1-indexed; 0.0 if none found)
- nDCG@K:      DCG@K / IDCG@K where DCG@K = Σ_{i=1..K} (2^{rel_i} - 1) / log2(i + 1)
"""

import math
from typing import Dict, List, Mapping, Sequence, Set


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Fraction of relevant items retrieved within the top K results."""
    if k <= 0 or not relevant_ids:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant_ids)
    return hits / float(len(relevant_ids))


def precision_at_k(ranked_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Fraction of the top K returned results that are relevant."""
    if k <= 0:
        return 0.0
    top = ranked_ids[:k]
    if not top:
        return 0.0
    hits = sum(1 for doc_id in top if doc_id in relevant_ids)
    return hits / float(len(top))


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: Set[str]) -> float:
    """Reciprocal of the 1-based rank of the first relevant result (0.0 if absent)."""
    if not relevant_ids:
        return 0.0
    for idx, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / float(idx)
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevance_grades: Mapping[str, float], k: int) -> float:
    """Normalized Discounted Cumulative Gain at cutoff K using graded relevance."""
    if k <= 0:
        return 0.0
    positive_grades = [float(g) for g in relevance_grades.values() if g > 0]
    if not positive_grades:
        return 0.0

    def _dcg(gains: Sequence[float]) -> float:
        return sum(((2.0 ** g) - 1.0) / math.log2(idx + 1) for idx, g in enumerate(gains, start=1))

    actual_gains = [max(0.0, float(relevance_grades.get(doc_id, 0.0))) for doc_id in ranked_ids[:k]]
    ideal_gains = sorted(positive_grades, reverse=True)[:k]
    idcg = _dcg(ideal_gains)
    if idcg <= 0.0:
        return 0.0
    return _dcg(actual_gains) / idcg


def aggregate_metrics(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Compute arithmetic means across a collection of per-query metric dicts."""
    if not rows:
        return {
            "count": 0,
            "recall_at_k": 0.0,
            "precision_at_k": 0.0,
            "mrr": 0.0,
            "ndcg_at_k": 0.0,
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
        }
    n = float(len(rows))
    latencies = sorted(r["latency_ms"] for r in rows)
    p95_idx = min(len(latencies) - 1, max(0, math.ceil(0.95 * len(latencies)) - 1))
    return {
        "count": len(rows),
        "recall_at_k": round(sum(r["recall_at_k"] for r in rows) / n, 4),
        "precision_at_k": round(sum(r["precision_at_k"] for r in rows) / n, 4),
        "mrr": round(sum(r["mrr"] for r in rows) / n, 4),
        "ndcg_at_k": round(sum(r["ndcg_at_k"] for r in rows) / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 3),
        "p95_latency_ms": round(latencies[p95_idx], 3),
    }
