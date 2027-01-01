"""Focused regression tests for SMRITI Stage 3, Task 3.1.

Covers:
1. COEXISTS_WITH workspace isolation (including legacy NULL workspace_id edges).
2. NULL confidence safety using real database NULL rows (not mocks).
3. PgVectorStore.search() caller-owned session reuse and lifecycle safety.
4. Lazy PgVectorStore.dimension initialization and PG Actions startup decoupling.
5. Configurable SMRITI_DB_CONNECT_TIMEOUT (PG only, validated).
6. ContextEngine batched hydration, workspace scoping, missing records, and max_tokens_approx budget.
"""

from collections import namedtuple
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

import smriti.actions_app as actions_module
from smriti.config import Settings
from smriti.context_engine import CHARS_PER_TOKEN_APPROX, ContextEngine
from smriti.embeddings import MockEmbeddingProvider
from smriti.memory_manager import memory_manager
from smriti.models import (
    Base,
    Conversation,
    Memory,
    Message,
    Project,
    RelationshipEdge,
    Task,
    User,
    Workspace,
    build_engine_kwargs,
)
from smriti.retrieval import HybridRetrievalEngine
import smriti.vector_store as vs_module
from smriti.vector_store import DEFAULT_CONFIDENCE, InMemoryVectorStore, PgVectorStore, VectorFilter


@pytest.fixture
def task31_db(tmp_path):
    db_file = tmp_path / "task31.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = Session()
    try:
        db.add(User(id="u1", username="alice"))
        db.flush()
        db.add_all([
            Workspace(id="ws-a", user_id="u1", name="WS A", is_default=True),
            Workspace(id="ws-b", user_id="u1", name="WS B", is_default=False),
        ])
        db.flush()
        db.add_all([
            Project(id="p-a", workspace_id="ws-a", name="Proj A", goal="Ship v3", constraints=["Zero downtime"]),
            Project(id="p-b", workspace_id="ws-b", name="Proj B", goal="Secret B"),
        ])
        db.commit()
        yield db, Session, engine
    finally:
        db.close()
        engine.dispose()


# --- 1. COEXISTS_WITH Workspace Isolation ---

def test_coexists_with_isolation_in_get_conflicts_and_resolve(task31_db):
    db, _, _ = task31_db
    claim_pg = {"subject": "database", "predicate": "primary_engine", "object": "postgres", "scope": {}}
    claim_sq = {"subject": "database", "predicate": "primary_engine", "object": "sqlite", "scope": {}}
    db.add_all([
        Memory(id="m-a1", workspace_id="ws-a", project_id="p-a", memory_type="decision", statement="Use Postgres", structured_claim=claim_pg, status="active"),
        Memory(id="m-a2", workspace_id="ws-a", project_id="p-a", memory_type="decision", statement="Use SQLite", structured_claim=claim_sq, status="active"),
        # Foreign-workspace and NULL-workspace COEXISTS_WITH edges targeting the same IDs
        RelationshipEdge(workspace_id="ws-b", source_type="memory", source_id="m-a1", relation="COEXISTS_WITH", target_type="memory", target_id="m-a2"),
        RelationshipEdge(workspace_id=None, source_type="memory", source_id="m-a1", relation="COEXISTS_WITH", target_type="memory", target_id="m-a2"),
    ])
    db.commit()

    # Conflict in ws-a MUST still be reported (ws-b and NULL edges ignored)
    conflicts_before = memory_manager.get_conflicts(db, workspace_id="ws-a", project_id="p-a")
    assert len(conflicts_before) == 1
    assert conflicts_before[0]["type"] == "CLAIM_CONFLICT"

    # keep_both in ws-a must persist ws-a-scoped edges (not short-circuit on ws-b / NULL edges)
    memory_manager.resolve_conflict(
        db, memory_id="m-a1", resolution_action="keep_both", paired_memory_id="m-a2", reason="Valid in ws-a"
    )
    ws_a_edges = db.query(RelationshipEdge).filter_by(workspace_id="ws-a", relation="COEXISTS_WITH").all()
    assert len(ws_a_edges) == 2

    # Now ws-a conflict is resolved
    assert memory_manager.get_conflicts(db, workspace_id="ws-a", project_id="p-a") == []


# --- 2. NULL Confidence Safety ---

def test_null_confidence_row_safe_in_retrieval_and_vector_store(task31_db, tmp_path, monkeypatch):
    db, _, _ = task31_db
    # Insert genuine NULL confidence via raw SQL (bypasses ORM Python-side default)
    db.execute(
        text(
            """
            INSERT INTO memories (
                id, workspace_id, project_id, memory_type, statement,
                details, status, confidence, extraction_method, version,
                created_at, updated_at, last_confirmed_at
            )
            VALUES (
                'm-null-conf', 'ws-a', 'p-a', 'fact', 'Legacy nullconfidence alpha fact',
                '{}', 'active', NULL, 'rule_heuristic', 1.0,
                CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
            )
            """
        )
    )
    db.commit()

    # Confirm DB genuinely holds NULL
    raw_conf = db.execute(text("SELECT confidence FROM memories WHERE id='m-null-conf'")).scalar()
    assert raw_conf is None

    # Use isolated empty in-memory vector store
    inmem = InMemoryVectorStore(MockEmbeddingProvider(dimension=64), storage_path=str(tmp_path / "vec.json"))
    monkeypatch.setattr(vs_module, "_vector_store_instance", inmem)
    monkeypatch.setattr(vs_module, "vector_store", inmem)

    hits = HybridRetrievalEngine().search(db=db, query="nullconfidence alpha", workspace_id="ws-a", project_id="p-a")
    assert len(hits) == 1
    assert hits[0].id == "m-null-conf"
    assert hits[0].score > 0.0
    assert hits[0].metadata["confidence"] == DEFAULT_CONFIDENCE

    # rebuild_from_db normalizes metadata without mutating DB row
    inmem.rebuild_from_db(db)
    assert inmem.metadata["m-null-conf"]["confidence"] == DEFAULT_CONFIDENCE
    assert db.execute(text("SELECT confidence FROM memories WHERE id='m-null-conf'")).scalar() is None

    # PgVectorStore._format_hits also normalizes NULL confidence
    Row = namedtuple("Row", ["memory_id", "similarity", "workspace_id", "project_id", "memory_type", "status", "confidence"])
    pg_store = PgVectorStore(MockEmbeddingProvider(dimension=64), lambda: (_ for _ in ()).throw(AssertionError("should not open session")))
    formatted = pg_store._format_hits([Row("m-null-conf", 0.9, "ws-a", "p-a", "fact", "active", None)])
    assert formatted[0][2]["confidence"] == DEFAULT_CONFIDENCE


# --- 3. PostgreSQL Session Reuse ---

def test_pgvector_search_reuses_caller_session_and_fallback_behavior():
    Row = namedtuple("Row", ["memory_id", "similarity", "workspace_id", "project_id", "memory_type", "status", "confidence"])
    caller_session = MagicMock()
    cursor = MagicMock()
    cursor.fetchall.return_value = [Row("m1", 0.85, "ws-a", "p-a", "fact", "active", 0.9)]
    caller_session.execute.return_value = cursor
    caller_session.begin_nested.return_value.__enter__ = MagicMock(return_value=None)
    caller_session.begin_nested.return_value.__exit__ = MagicMock(return_value=False)

    factory = MagicMock(side_effect=AssertionError("Must not call db_session_factory when session is supplied"))
    store = PgVectorStore(MockEmbeddingProvider(dimension=64), factory)

    hits = store.search(
        "hello",
        top_k=5,
        filters=VectorFilter(workspace_id="ws-a", project_id="p-a"),
        session=caller_session,
    )
    assert len(hits) == 1 and hits[0][0] == "m1"
    factory.assert_not_called()
    caller_session.commit.assert_not_called()
    caller_session.rollback.assert_not_called()
    caller_session.close.assert_not_called()
    cursor.close.assert_called_once()

    # Fallback when session=None still opens and closes its own session
    own_session = MagicMock()
    own_cursor = MagicMock()
    own_cursor.fetchall.return_value = []
    own_session.execute.return_value = own_cursor
    own_factory = MagicMock(return_value=own_session)
    store2 = PgVectorStore(MockEmbeddingProvider(dimension=64), own_factory)
    assert store2.search("hello", top_k=3) == []
    own_factory.assert_called_once()
    own_session.close.assert_called_once()


def test_retrieval_passes_caller_session_to_vector_store(task31_db, monkeypatch):
    db, _, _ = task31_db
    captured = {}

    def spy_search(*args, **kwargs):
        captured["session"] = kwargs.get("session")
        return []

    monkeypatch.setattr("smriti.retrieval.vector_store.search", spy_search)
    HybridRetrievalEngine().search(db=db, query="test", workspace_id="ws-a")
    assert captured["session"] is db


# --- 4. Lazy Model Initialization & Actions Startup ---

def test_pgvector_store_dimension_is_lazy():
    class LazyProbeProvider:
        def __init__(self):
            self.dim_calls = 0
            self.embed_calls = 0

        @property
        def model_name(self):
            return "lazy-test-model"

        @property
        def model_version(self):
            return "1.0"

        @property
        def dimension(self):
            self.dim_calls += 1
            return 64

        def embed(self, text):
            self.embed_calls += 1
            return [0.1] * 64

    provider = LazyProbeProvider()
    mock_session = MagicMock()
    mock_cursor = MagicMock()
    mock_cursor.fetchall.return_value = []
    mock_session.execute.return_value = mock_cursor

    store = PgVectorStore(provider, lambda: mock_session)
    # Construction must NOT touch dimension or embed
    assert provider.dim_calls == 0
    assert provider.embed_calls == 0

    # First search initializes dimension exactly once and caches it
    store.search("hello", top_k=3, session=mock_session)
    assert provider.dim_calls == 1
    assert provider.embed_calls == 1
    store.search("world", top_k=3, session=mock_session)
    assert provider.dim_calls == 1
    assert provider.embed_calls == 2


def test_actions_lifespan_skips_eager_vector_store_on_postgresql(monkeypatch):
    class FakePgEngine:
        name = "postgresql"

    monkeypatch.setattr(actions_module, "engine", FakePgEngine())
    monkeypatch.setattr(actions_module, "validate_startup_configuration", lambda: "db-backed-multi-user")
    monkeypatch.setattr(
        actions_module,
        "get_vector_store",
        lambda: (_ for _ in ()).throw(AssertionError("get_vector_store must not be called on PG startup")),
    )
    with TestClient(actions_module.app) as client:
        assert client.get("/health/live").status_code == 200


# --- 5. PostgreSQL Connection Timeout ---

def test_db_connect_timeout_settings_and_dialect_isolation(monkeypatch):
    monkeypatch.delenv("SMRITI_DB_CONNECT_TIMEOUT", raising=False)
    default_cfg = Settings()
    assert default_cfg.db_connect_timeout == 10
    pg_kwargs = build_engine_kwargs("postgresql://u:p@db.local:5432/smriti", default_cfg)
    assert pg_kwargs["connect_args"] == {"connect_timeout": 10}

    sqlite_kwargs = build_engine_kwargs("sqlite:///./local.db", default_cfg)
    assert sqlite_kwargs == {"connect_args": {"check_same_thread": False}}
    assert "connect_timeout" not in sqlite_kwargs["connect_args"]

    monkeypatch.setenv("SMRITI_DB_CONNECT_TIMEOUT", "4")
    custom_cfg = Settings()
    assert build_engine_kwargs("postgres://u:p@db.local:5432/smriti", custom_cfg)["connect_args"] == {"connect_timeout": 4}

    for bad in ("0", "-5", "abc"):
        monkeypatch.setenv("SMRITI_DB_CONNECT_TIMEOUT", bad)
        with pytest.raises(ValueError, match="SMRITI_DB_CONNECT_TIMEOUT"):
            Settings()


# --- 6. ContextEngine Batched Hydration & Token Budget ---

def test_context_engine_batched_hydration_and_isolation(task31_db, monkeypatch):
    db, _, engine = task31_db
    c1 = Conversation(id="conv-1", title="Arch Discussion")
    db.add(c1)
    db.flush()
    msgs = [Message(id=f"msg-{i}", conversation_id="conv-1", role="user", content=f"Msg content {i}") for i in range(6)]
    db.add_all(msgs)
    db.flush()

    mems = [
        Memory(id=f"m-ctx-{i}", workspace_id="ws-a", project_id="p-a", source_message_id=f"msg-{i}", memory_type="decision" if i == 0 else "fact", statement=f"Hydration alpha item {i}")
        for i in range(6)
    ]
    # Add one memory pointing to a non-existent source_message_id to test missing-record safety
    mems.append(Memory(id="m-ctx-missing-msg", workspace_id="ws-a", project_id="p-a", source_message_id="msg-does-not-exist", memory_type="constraint", statement="Must stay safe"))
    db.add_all(mems)
    db.commit()

    # Stub retrieval to return all 7 hits deterministically (isolating ContextEngine query count)
    from smriti.schemas import SearchResultItem
    fake_hits = [
        SearchResultItem(id=m.id, type="memory", title=m.statement, content=m.statement, score=1.0 - idx * 0.01)
        for idx, m in enumerate(mems)
    ]
    monkeypatch.setattr("smriti.context_engine.retrieval_engine.search", lambda **kwargs: fake_hits)

    query_count = 0

    def _count_queries(conn, cursor, statement, parameters, context, executemany):
        nonlocal query_count
        query_count += 1

    event.listen(engine, "before_cursor_execute", _count_queries)
    try:
        pkg = ContextEngine().build_context(db=db, query="alpha", workspace_id="ws-a", project_id="p-a")
    finally:
        event.remove(engine, "before_cursor_execute", _count_queries)

    # 1 project + 1 memories IN + 1 messages IN + 1 conversations IN + 1 tasks = 5 queries (zero N+1)
    assert query_count <= 6, f"Expected batched hydration <= 6 queries, got {query_count}"
    assert len(pkg.relevant_memories) == 7
    assert len(pkg.sources) == 6
    assert "Zero downtime" in pkg.constraints
    assert "Must stay safe" in pkg.constraints

    # Cross-workspace project_id must NOT resolve project metadata
    cross_pkg = ContextEngine().build_context(db=db, query="alpha", workspace_id="ws-a", project_id="p-b")
    assert cross_pkg.project_id is None
    assert cross_pkg.project_name == "General Context"
    assert cross_pkg.goal is None


def test_context_engine_empty_and_token_budget_priority(task31_db, monkeypatch):
    db, _, _ = task31_db

    # Empty context
    monkeypatch.setattr("smriti.context_engine.retrieval_engine.search", lambda **kwargs: [])
    empty_pkg = ContextEngine().build_context(db=db, query="nothing", workspace_id="ws-a", project_id=None)
    assert empty_pkg.relevant_memories == []
    assert empty_pkg.sources == []
    assert "# PROJECT SMRITI CONTEXT PACKAGE" in empty_pkg.formatted_prompt

    # Token budget trimming preserves priority: constraints -> decisions -> overview -> tasks -> supporting
    m_con = Memory(id="mc", workspace_id="ws-a", project_id="p-a", memory_type="constraint", statement="CRITICAL_CONSTRAINT_KEEP")
    m_dec = Memory(id="md", workspace_id="ws-a", project_id="p-a", memory_type="decision", statement="KEY_DECISION_KEEP")
    m_fac = [
        Memory(id=f"mf-{i}", workspace_id="ws-a", project_id="p-a", memory_type="fact", statement=f"SUPPORTING_NOISE_{i}_" + ("X" * 180))
        for i in range(6)
    ]
    db.add_all([m_con, m_dec, *m_fac])
    db.add(Task(id="t1", project_id="p-a", title="Active task item", status="todo", priority="high"))
    db.commit()

    from smriti.schemas import SearchResultItem
    all_mems = [m_con, m_dec, *m_fac]
    hits = [SearchResultItem(id=m.id, type="memory", title=m.statement, content=m.statement, score=1.0) for m in all_mems]
    monkeypatch.setattr("smriti.context_engine.retrieval_engine.search", lambda **kwargs: hits)

    # 120 tokens (~480 chars): fits header + constraints + decisions + footer,
    # while trimming out lower-priority supporting noise (~1200 chars total).
    budget = 120
    trimmed_pkg = ContextEngine().build_context(
        db=db, query="architecture", workspace_id="ws-a", project_id="p-a", max_tokens_approx=budget
    )
    assert len(trimmed_pkg.formatted_prompt) <= budget * CHARS_PER_TOKEN_APPROX
    assert "CRITICAL_CONSTRAINT_KEEP" in trimmed_pkg.formatted_prompt
    assert "KEY_DECISION_KEEP" in trimmed_pkg.formatted_prompt
    # Lower-priority noise must be trimmed out before constraints/decisions
    assert "SUPPORTING_NOISE_5_" not in trimmed_pkg.formatted_prompt
