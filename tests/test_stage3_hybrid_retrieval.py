"""Focused tests for SMRITI Stage 3, Task 3.4:
Calibrated Hybrid Retrieval & Operator-Invoked Embedding Migration Tooling.
"""

from datetime import datetime, timedelta, timezone
import json
import math

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from smriti.embedding_migrate import (
    MigrationConfig,
    main as migrate_main,
    run_embedding_migration,
)
from smriti.embeddings import EmbeddingProvider, MockEmbeddingProvider
from smriti.models import (
    Base,
    EmbeddingMetadata,
    Memory,
    Project,
    RelationshipEdge,
    User,
    Workspace,
)
from smriti.retrieval import HybridRetrievalEngine, HybridScoringConfig
import smriti.vector_store as vs_module
from smriti.vector_store import InMemoryVectorStore

NOW = datetime(2027, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def hybrid_db(tmp_path, monkeypatch):
    db_file = tmp_path / "hybrid_s3.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    empty_vs = InMemoryVectorStore(MockEmbeddingProvider(dimension=64), storage_path=str(tmp_path / "vec.json"))
    monkeypatch.setattr(vs_module, "_vector_store_instance", empty_vs)
    monkeypatch.setattr(vs_module, "vector_store", empty_vs)
    monkeypatch.setattr("smriti.retrieval.vector_store", empty_vs)
    try:
        db.add_all([User(id="u1", username="alice"), User(id="u2", username="bob")])
        db.flush()
        db.add_all([
            Workspace(id="ws-a", user_id="u1", name="WS A", is_default=True),
            Workspace(id="ws-b", user_id="u2", name="WS B", is_default=True),
        ])
        db.flush()
        db.add_all([
            Project(id="p-a1", workspace_id="ws-a", name="Proj A1"),
            Project(id="p-a2", workspace_id="ws-a", name="Proj A2"),
        ])
        db.commit()
        yield db, Session, engine, empty_vs, db_file
    finally:
        db.close()
        engine.dispose()


# --- Hybrid Retrieval & Ranking Calibration ---

def test_lexical_vector_graph_and_combined_hybrid_ranking(hybrid_db, monkeypatch):
    db, _, _, vs, _ = hybrid_db
    db.add_all([
        Memory(id="m-exact", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="alpha beta gamma exact match", last_confirmed_at=NOW),
        Memory(id="m-partial", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="alpha partial only", last_confirmed_at=NOW),
        Memory(id="m-vec-only", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="unrelated phrasing item", last_confirmed_at=NOW),
        Memory(id="m-graph-sol", workspace_id="ws-a", project_id="p-a1", memory_type="solution", statement="connected fix item", last_confirmed_at=NOW),
        Memory(id="m-graph-hop2", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="second hop note", last_confirmed_at=NOW),
        Memory(id="m-contra", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="opposing view note", last_confirmed_at=NOW),
        Memory(id="m-other-ws", workspace_id="ws-b", memory_type="fact", statement="alpha beta gamma secret", last_confirmed_at=NOW),
        Memory(id="m-other-proj", workspace_id="ws-a", project_id="p-a2", memory_type="fact", statement="alpha beta gamma p2", last_confirmed_at=NOW),
    ])
    db.add_all([
        RelationshipEdge(id="e-sol", workspace_id="ws-a", source_type="memory", source_id="m-exact", relation="HAS_SOLUTION", target_type="memory", target_id="m-graph-sol"),
        RelationshipEdge(id="e-h2", workspace_id="ws-a", source_type="memory", source_id="m-graph-sol", relation="RELATED_TO", target_type="memory", target_id="m-graph-hop2"),
        RelationshipEdge(id="e-con", workspace_id="ws-a", source_type="memory", source_id="m-exact", relation="CONTRADICTS", target_type="memory", target_id="m-contra"),
    ])
    db.commit()

    # Deterministic vector hits (also verifies deduplication on m-exact)
    monkeypatch.setattr(
        vs,
        "search",
        lambda *args, **kwargs: [
            ("m-exact", 0.95, {"workspace_id": "ws-a", "project_id": "p-a1", "status": "active"}),
            ("m-vec-only", 0.85, {"workspace_id": "ws-a", "project_id": "p-a1", "status": "active"}),
        ],
    )

    eng = HybridRetrievalEngine()
    hits = eng.search(db=db, query="alpha beta gamma", workspace_id="ws-a", project_id="p-a1", now=NOW)
    ids = [h.id for h in hits]
    by_id = {h.id: h for h in hits}

    # Deduplicated, isolated to ws-a / p-a1
    assert len(ids) == len(set(ids))
    assert "m-other-ws" not in ids and "m-other-proj" not in ids
    assert "m-graph-hop2" not in ids  # default max_hops=1

    # Strong combined lexical+vector match beats partial, vector-only, and graph-only
    assert by_id["m-exact"].score > by_id["m-vec-only"].score
    assert by_id["m-exact"].score > by_id["m-partial"].score
    assert by_id["m-exact"].score > by_id["m-graph-sol"].score
    assert by_id["m-exact"].score > by_id["m-contra"].score

    # Score breakdown metadata normalized in [0, 1]
    bd = by_id["m-exact"].metadata["score_breakdown"]
    for key in ("lexical", "vector", "graph", "temporal_factor", "status_factor"):
        assert 0.0 <= bd[key] <= 1.0

    # Contradictory graph-only hit gets zero supporting boost and flag
    assert by_id["m-contra"].metadata["has_contradiction"] is True
    assert by_id["m-contra"].metadata["score_breakdown"]["graph"] == 0.0
    assert by_id["m-contra"].score == 0.0

    # max_hops=2 reaches m-graph-hop2; max_hops=0 disables graph expansion
    hits_h2 = eng.search(db=db, query="alpha beta gamma", workspace_id="ws-a", project_id="p-a1", now=NOW, max_hops=2)
    assert "m-graph-hop2" in {h.id for h in hits_h2}
    hits_h0 = eng.search(db=db, query="alpha beta gamma", workspace_id="ws-a", project_id="p-a1", now=NOW, max_hops=0)
    assert "m-graph-sol" not in {h.id for h in hits_h0}

    # Custom signal weights shift ranking predictably (vector-heavy vs lexical-heavy)
    vec_heavy = HybridScoringConfig(lexical_weight=0.05, vector_weight=0.90, graph_weight=0.05)
    hits_vh = {h.id: h for h in eng.search(db=db, query="alpha beta gamma", workspace_id="ws-a", project_id="p-a1", now=NOW, config=vec_heavy)}
    assert hits_vh["m-vec-only"].score > hits_vh["m-partial"].score


def test_deterministic_tie_breaking_and_missing_signals(hybrid_db):
    db, _, _, _, _ = hybrid_db
    db.add_all([
        Memory(id="m-z", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="tiebreak token", last_confirmed_at=NOW),
        Memory(id="m-a", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="tiebreak token", last_confirmed_at=NOW),
    ])
    db.commit()

    hits = HybridRetrievalEngine().search(db=db, query="tiebreak token", workspace_id="ws-a", project_id="p-a1", now=NOW, max_hops=0)
    assert [h.id for h in hits] == ["m-a", "m-z"]
    assert hits[0].score == hits[1].score
    assert hits[0].metadata["score_breakdown"]["vector"] == 0.0
    assert hits[0].metadata["score_breakdown"]["graph"] == 0.0


def test_temporal_decay_floors_and_expired_validity_in_ranking(hybrid_db):
    db, _, _, _, _ = hybrid_db
    old_ts = NOW - timedelta(days=365 * 5)
    db.add_all([
        Memory(id="m-fresh-fact", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="temporal probe fact", last_confirmed_at=NOW),
        Memory(id="m-stale-fact", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="temporal probe fact", last_confirmed_at=old_ts),
        Memory(id="m-exp-fact", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="temporal probe fact", last_confirmed_at=NOW, valid_until=NOW - timedelta(days=1)),
        Memory(id="m-old-dec", workspace_id="ws-a", project_id="p-a1", memory_type="decision", statement="temporal probe fact", last_confirmed_at=old_ts),
    ])
    db.commit()

    eng = HybridRetrievalEngine()
    on_hits = {h.id: h for h in eng.search(db=db, query="temporal probe fact", workspace_id="ws-a", project_id="p-a1", now=NOW, temporal_enabled=True, max_hops=0)}

    # Fresh fact > stale fact > expired validity fact; nothing deleted
    assert on_hits["m-fresh-fact"].score > on_hits["m-stale-fact"].score
    assert on_hits["m-fresh-fact"].score > on_hits["m-exp-fact"].score
    assert on_hits["m-exp-fact"].freshness.state == "expired_validity"
    assert on_hits["m-stale-fact"].freshness.state == "stale"

    # Long-lived decision retains >= 0.95 temporal floor
    assert on_hits["m-old-dec"].metadata["score_breakdown"]["temporal_factor"] >= 0.95
    assert on_hits["m-old-dec"].score > on_hits["m-stale-fact"].score

    # Disabling temporal_enabled equalizes scores across identical lexical matches
    off_hits = {h.id: h for h in eng.search(db=db, query="temporal probe fact", workspace_id="ws-a", project_id="p-a1", now=NOW, temporal_enabled=False, max_hops=0)}
    assert off_hits["m-fresh-fact"].score == off_hits["m-stale-fact"].score == off_hits["m-exp-fact"].score


# --- Embedding Migration Tooling ---

class _FlakyProvider(EmbeddingProvider):
    def __init__(self, dim=32, fail_substr="FAIL_ME", bad_dim_substr=None, nan_substr=None, name="new-model", ver="2.0"):
        self._dim = dim
        self._fail_substr = fail_substr
        self._bad_dim_substr = bad_dim_substr
        self._nan_substr = nan_substr
        self._name = name
        self._ver = ver

    @property
    def model_name(self):
        return self._name

    @property
    def model_version(self):
        return self._ver

    @property
    def dimension(self):
        return self._dim

    def embed(self, text):
        if self._fail_substr and self._fail_substr in text:
            raise RuntimeError("simulated provider error")
        if self._bad_dim_substr and self._bad_dim_substr in text:
            return [0.1] * (self._dim - 1)
        if self._nan_substr and self._nan_substr in text:
            return [float("nan")] * self._dim
        return [0.1] * self._dim


def test_embedding_migration_dry_run_batching_coexistence_and_dedup(hybrid_db, tmp_path):
    db, _, _, _, _ = hybrid_db
    for i in range(5):
        db.add(Memory(id=f"em-{i}", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement=f"Migrate item {i}"))
    db.flush()
    # Pre-existing legacy active embedding from old model must remain untouched
    db.add(EmbeddingMetadata(
        id="old-emb-0", memory_id="em-0", model_name="old-model", model_version="1.0",
        embedding_dimension=16, content_hash="legacy-hash", embedding=[0.5] * 16,
    ))
    db.commit()

    prov = MockEmbeddingProvider(dimension=32)

    # 1. Dry-run performs zero writes
    dry = run_embedding_migration(db, prov, MigrationConfig(batch_size=2, dry_run=True))
    assert dry.dry_run is True and dry.total_eligible == 5 and dry.migrated == 0
    assert db.query(EmbeddingMetadata).filter_by(model_name=prov.model_name).count() == 0

    # 2. Execute migration in batches of 2 (3 batches: 2 + 2 + 1)
    ckpt = str(tmp_path / "mig_ckpt.json")
    rep = run_embedding_migration(db, prov, MigrationConfig(batch_size=2, checkpoint_path=ckpt))
    assert rep.total_eligible == 5 and rep.migrated == 5 and rep.failed == 0 and rep.batches_processed == 3
    assert db.query(EmbeddingMetadata).filter_by(model_name=prov.model_name).count() == 5

    # Old embedding preserved untouched
    old = db.query(EmbeddingMetadata).filter_by(id="old-emb-0").first()
    assert old is not None and old.embedding_dimension == 16

    # 3. Re-running prevents duplicates
    rep2 = run_embedding_migration(db, prov, MigrationConfig(batch_size=2, checkpoint_path=ckpt))
    assert rep2.migrated == 0 and rep2.skipped_existing == 5
    assert db.query(EmbeddingMetadata).filter_by(model_name=prov.model_name).count() == 5


def test_embedding_migration_failure_isolation_validation_and_resume(hybrid_db, tmp_path):
    db, _, _, _, _ = hybrid_db
    db.add_all([
        Memory(id="f-ok-1", workspace_id="ws-a", memory_type="fact", statement="Healthy one"),
        Memory(id="f-err", workspace_id="ws-a", memory_type="fact", statement="FAIL_ME item"),
        Memory(id="f-dim", workspace_id="ws-a", memory_type="fact", statement="BAD_DIM item"),
        Memory(id="f-nan", workspace_id="ws-a", memory_type="fact", statement="NAN_VAL item"),
        Memory(id="f-ok-2", workspace_id="ws-a", memory_type="fact", statement="Healthy two"),
    ])
    db.flush()
    db.add(EmbeddingMetadata(
        id="old-keep", memory_id="f-err", model_name="old-model", model_version="1.0",
        embedding_dimension=8, content_hash="keep", embedding=[0.2] * 8,
    ))
    db.commit()

    ckpt = str(tmp_path / "resume.json")
    flaky = _FlakyProvider(dim=32, fail_substr="FAIL_ME", bad_dim_substr="BAD_DIM", nan_substr="NAN_VAL")
    rep1 = run_embedding_migration(db, flaky, MigrationConfig(batch_size=2, checkpoint_path=ckpt))
    assert rep1.migrated == 2
    assert rep1.failed == 3
    assert db.query(EmbeddingMetadata).filter_by(id="old-keep").first() is not None  # preserved!

    # Resume with healthy provider completes only the 3 failed items (skips the 2 checkpointed ones)
    healthy = _FlakyProvider(dim=32, fail_substr=None, bad_dim_substr=None, nan_substr=None)
    rep2 = run_embedding_migration(db, healthy, MigrationConfig(batch_size=2, checkpoint_path=ckpt, resume=True))
    assert rep2.skipped_existing == 2
    assert rep2.migrated == 3
    assert rep2.failed == 0
    assert db.query(EmbeddingMetadata).filter_by(model_name="new-model").count() == 5


def test_embedding_migration_cli_dry_run_and_exec(hybrid_db, capsys):
    db, _, _, _, db_file = hybrid_db
    db.add(Memory(id="cli-m1", workspace_id="ws-a", memory_type="fact", statement="CLI test memory"))
    db.commit()

    rc_dry = migrate_main(["--provider", "mock", "--dimension", "32", "--dry-run", "--database-url", f"sqlite:///{db_file}"])
    assert rc_dry == 0
    out_dry = json.loads(capsys.readouterr().out)
    assert out_dry["dry_run"] is True and out_dry["total_eligible"] == 1 and out_dry["migrated"] == 0

    rc_run = migrate_main(["--provider", "mock", "--dimension", "32", "--database-url", f"sqlite:///{db_file}"])
    assert rc_run == 0
    out_run = json.loads(capsys.readouterr().out)
    assert out_run["migrated"] == 1 and out_run["dimension"] == 32
