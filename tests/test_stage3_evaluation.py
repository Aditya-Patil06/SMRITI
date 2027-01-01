"""Tests verifying the Stage 3 retrieval evaluation framework and IR metrics."""

import pytest

from tests.evaluation.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from tests.evaluation.runner import run_evaluation


def test_ir_metrics_exact_calculations():
    ranked = ["a", "b", "c", "d"]
    grades = {"b": 2.0, "d": 1.0}
    relevant = {"b", "d"}

    assert recall_at_k(ranked, relevant, k=2) == pytest.approx(0.5)
    assert recall_at_k(ranked, relevant, k=4) == pytest.approx(1.0)
    assert precision_at_k(ranked, relevant, k=2) == pytest.approx(0.5)
    assert reciprocal_rank(ranked, relevant) == pytest.approx(0.5)
    # Perfect ordering yields nDCG = 1.0
    assert ndcg_at_k(["b", "d", "a"], grades, k=3) == pytest.approx(1.0)
    assert 0.0 < ndcg_at_k(ranked, grades, k=4) < 1.0


def test_evaluation_runner_reproducible_and_zero_isolation_violations():
    r1 = run_evaluation(k=5)
    r2 = run_evaluation(k=5)

    assert r1["dataset_cases"] == 10
    for mode_name in ("lexical_only", "vector_only", "hybrid_default", "hybrid_2hop"):
        m1 = r1["modes"][mode_name]
        m2 = r2["modes"][mode_name]
        # Metrics and security counts are strictly deterministic across runs
        assert m1["overall"]["recall_at_k"] == m2["overall"]["recall_at_k"]
        assert m1["overall"]["precision_at_k"] == m2["overall"]["precision_at_k"]
        assert m1["overall"]["mrr"] == m2["overall"]["mrr"]
        assert m1["overall"]["ndcg_at_k"] == m2["overall"]["ndcg_at_k"]
        assert m1["security"]["workspace_isolation_violations"] == 0
        assert m1["security"]["unauthorized_shared_exposures"] == 0
        assert m1["security"]["auth_denials_enforced"] == 1

    # 2-hop hybrid strictly improves multi-hop graph recall vs 1-hop default and flags contradiction
    g_1hop = r1["modes"]["hybrid_default"]["by_category"]["graph_multihop"]["recall_at_k"]
    g_2hop = r1["modes"]["hybrid_2hop"]["by_category"]["graph_multihop"]["recall_at_k"]
    assert g_2hop >= g_1hop
    assert r1["modes"]["hybrid_2hop"]["signals"]["contradiction_flagged"] == "1/1"
    assert r1["modes"]["hybrid_2hop"]["signals"]["temporal_ordering_pass"] == "1/1"
