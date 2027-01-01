"""Repeatable CLI runner for SMRITI Stage 3 retrieval & security evaluation.

Usage:
    python -m tests.evaluation.runner
    python -m tests.evaluation.runner --k 5 --json
"""

import argparse
from collections import defaultdict
import json
import tempfile
import time
from typing import Any, Dict, List

from smriti.auth import authenticate_bearer_token
from smriti.memory_service import InsufficientScopeError, MemoryService
from smriti.retrieval import DEFAULT_HYBRID_CONFIG, HybridRetrievalEngine, HybridScoringConfig
import smriti.vector_store as vs_module
from tests.evaluation.dataset import EvalQueryCase, build_eval_fixture
from tests.evaluation.metrics import (
    aggregate_metrics,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

BASELINE_CONFIGS: Dict[str, HybridScoringConfig] = {
    "lexical_only": HybridScoringConfig(
        lexical_weight=1.0,
        vector_weight=0.0,
        graph_weight=0.0,
        temporal_enabled=False,
        graph_max_hops=0,
    ),
    "vector_only": HybridScoringConfig(
        lexical_weight=0.0,
        vector_weight=1.0,
        graph_weight=0.0,
        temporal_enabled=False,
        graph_max_hops=0,
    ),
    "hybrid_default": DEFAULT_HYBRID_CONFIG,
    "hybrid_2hop": HybridScoringConfig(
        lexical_weight=0.40,
        vector_weight=0.40,
        graph_weight=0.20,
        temporal_enabled=True,
        graph_max_hops=2,
    ),
}


def run_evaluation(k: int = 5) -> Dict[str, Any]:
    """Execute the deterministic evaluation suite across all configured retrieval modes."""
    if k < 1:
        raise ValueError("k must be >= 1")

    with tempfile.TemporaryDirectory(prefix="smriti_eval_") as tmp_dir:
        fixture = build_eval_fixture(f"{tmp_dir}/eval_vectors.json")
        orig_vs_inst = vs_module._vector_store_instance
        orig_vs_proxy = vs_module.vector_store
        vs_module._vector_store_instance = fixture.vector_store
        vs_module.vector_store = fixture.vector_store

        report: Dict[str, Any] = {
            "k": k,
            "dataset_cases": len(fixture.cases),
            "embedding_provider": "mock-deterministic (dim=64)",
            "modes": {},
        }

        try:
            with fixture.Session() as db:
                auth_contexts = {
                    key: authenticate_bearer_token(db, token, audit_session_factory=fixture.Session)
                    for key, token in fixture.tokens.items()
                }

                for mode_name, cfg in BASELINE_CONFIGS.items():
                    engine = HybridRetrievalEngine()

                    class _EvalRetrievalAdapter:
                        def __init__(self, _engine, _cfg):
                            self._engine = _engine
                            self._cfg = _cfg

                        def search(self, **kwargs):
                            kwargs["now"] = fixture.now
                            kwargs["config"] = self._cfg
                            return self._engine.search(**kwargs)

                    svc = MemoryService(retrieval=_EvalRetrievalAdapter(engine, cfg))

                    per_category: Dict[str, List[Dict[str, float]]] = defaultdict(list)
                    overall_scored: List[Dict[str, float]] = []
                    workspace_isolation_violations = 0
                    unauthorized_shared_exposures = 0
                    auth_denials_enforced = 0
                    temporal_ordering_pass = 0
                    temporal_ordering_total = 0
                    contradiction_flagged = 0
                    contradiction_total = 0
                    case_details: List[Dict[str, Any]] = []

                    for case in fixture.cases:
                        ctx = auth_contexts[case.credential_key]
                        t0 = time.perf_counter()
                        denied = False
                        hits = []
                        try:
                            hits = svc.search_memories(
                                db=db,
                                user_id=None,
                                workspace_id=case.workspace_id,
                                query=case.query,
                                project_id=case.project_id,
                                limit=max(k, 10),
                                include_superseded=False,
                                auth_context=ctx,
                                include_shared=case.include_shared,
                            )
                        except InsufficientScopeError:
                            denied = True
                        latency_ms = (time.perf_counter() - t0) * 1000.0

                        ranked_ids = [h.id for h in hits]
                        leaked_forbidden = set(ranked_ids) & case.forbidden_ids
                        if leaked_forbidden:
                            for lid in leaked_forbidden:
                                if case.include_shared and lid == "a-shared":
                                    unauthorized_shared_exposures += 1
                                elif fixture.memory_workspaces.get(lid) != case.workspace_id:
                                    workspace_isolation_violations += 1

                        if case.expect_denied:
                            if denied:
                                auth_denials_enforced += 1
                            else:
                                unauthorized_shared_exposures += 1
                            case_details.append({
                                "case_id": case.case_id,
                                "category": case.category,
                                "denied": denied,
                                "expected_denied": True,
                                "latency_ms": round(latency_ms, 3),
                            })
                            continue

                        if case.expect_first_id is not None:
                            temporal_ordering_total += 1
                            if ranked_ids and ranked_ids[0] == case.expect_first_id:
                                temporal_ordering_pass += 1

                        if case.expect_contradiction_ids:
                            contradiction_total += len(case.expect_contradiction_ids)
                            by_id = {h.id: h for h in hits}
                            for cid in case.expect_contradiction_ids:
                                if cid in by_id and by_id[cid].metadata.get("has_contradiction") is True:
                                    contradiction_flagged += 1

                        relevant_ids = {mid for mid, g in case.relevance_grades.items() if g > 0}
                        if relevant_ids:
                            metrics_row = {
                                "recall_at_k": recall_at_k(ranked_ids, relevant_ids, k),
                                "precision_at_k": precision_at_k(ranked_ids, relevant_ids, k),
                                "mrr": reciprocal_rank(ranked_ids, relevant_ids),
                                "ndcg_at_k": ndcg_at_k(ranked_ids, case.relevance_grades, k),
                                "latency_ms": latency_ms,
                            }
                            per_category[case.category].append(metrics_row)
                            overall_scored.append(metrics_row)

                        case_details.append({
                            "case_id": case.case_id,
                            "category": case.category,
                            "ranked_ids": ranked_ids[:k],
                            "leaked_forbidden": sorted(leaked_forbidden),
                            "latency_ms": round(latency_ms, 3),
                        })

                    report["modes"][mode_name] = {
                        "overall": aggregate_metrics(overall_scored),
                        "by_category": {cat: aggregate_metrics(rows) for cat, rows in sorted(per_category.items())},
                        "security": {
                            "workspace_isolation_violations": workspace_isolation_violations,
                            "unauthorized_shared_exposures": unauthorized_shared_exposures,
                            "auth_denials_enforced": auth_denials_enforced,
                        },
                        "signals": {
                            "temporal_ordering_pass": f"{temporal_ordering_pass}/{temporal_ordering_total}",
                            "contradiction_flagged": f"{contradiction_flagged}/{contradiction_total}",
                        },
                        "cases": case_details,
                    }
        finally:
            vs_module._vector_store_instance = orig_vs_inst
            vs_module.vector_store = orig_vs_proxy
            fixture.dispose()

    return report


def _format_summary(report: Dict[str, Any]) -> str:
    k = report["k"]
    lines = [
        f"SMRITI Retrieval Evaluation (K={k}, cases={report['dataset_cases']}, provider={report['embedding_provider']})",
        "",
        f"{'Mode':<16} {'Recall@K':>9} {'Prec@K':>8} {'MRR':>7} {'nDCG@K':>8} {'AvgMs':>7} {'P95Ms':>7} {'IsoViol':>8} {'ShareLeak':>10}",
        "-" * 92,
    ]
    for mode_name, data in report["modes"].items():
        ov = data["overall"]
        sec = data["security"]
        lines.append(
            f"{mode_name:<16} {ov['recall_at_k']:>9.4f} {ov['precision_at_k']:>8.4f} "
            f"{ov['mrr']:>7.4f} {ov['ndcg_at_k']:>8.4f} {ov['avg_latency_ms']:>7.3f} "
            f"{ov['p95_latency_ms']:>7.3f} {sec['workspace_isolation_violations']:>8d} "
            f"{sec['unauthorized_shared_exposures']:>10d}"
        )
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SMRITI Stage 3 retrieval evaluation runner")
    parser.add_argument("--k", type=int, default=5, help="Top-K cutoff for Recall@K, Precision@K, and nDCG@K (default: 5)")
    parser.add_argument("--json", action="store_true", help="Emit complete JSON report")
    args = parser.parse_args(argv)

    report = run_evaluation(k=args.k)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
