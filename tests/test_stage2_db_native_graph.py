from contextlib import nullcontext
import threading

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

import smriti.actions_app as actions_module
from smriti.graph import KnowledgeGraphService, MAX_GRAPH_HOPS, graph_service
from smriti.models import Base, Memory, Project, RelationshipEdge, Task, User, Workspace
from smriti.retrieval import HybridRetrievalEngine
import smriti.vector_store as vs_module


@pytest.fixture
def graph_db(tmp_path):
    db_file = tmp_path / "graph_task23.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()

    u1 = User(id="u1", username="user1")
    u2 = User(id="u2", username="user2")
    ws_a = Workspace(id="ws-a", user_id="u1", name="WS A")
    ws_b = Workspace(id="ws-b", user_id="u2", name="WS B")
    p_a1 = Project(id="p-a1", workspace_id="ws-a", name="Proj A1")
    p_a2 = Project(id="p-a2", workspace_id="ws-a", name="Proj A2")
    p_b1 = Project(id="p-b1", workspace_id="ws-b", name="Proj B1")

    t_a1 = Task(id="t-a1", project_id="p-a1", title="Task A1", status="todo", priority="medium")
    t_b1 = Task(id="t-b1", project_id="p-b1", title="Task B1", status="todo", priority="medium")

    m_a1 = Memory(id="m-a1", workspace_id="ws-a", project_id="p-a1", memory_type="decision", statement="Alpha decision one", status="active")
    m_a2 = Memory(id="m-a2", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="Alpha linked hop one", status="active")
    m_a3 = Memory(id="m-a3", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="Alpha linked hop two", status="active")
    m_a_p2 = Memory(id="m-a-p2", workspace_id="ws-a", project_id="p-a2", memory_type="fact", statement="Alpha project two", status="active")
    m_a_forgotten = Memory(id="m-a-forg", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="Forgotten secret", status="forgotten")
    # project_id=None ensures m-a-null is linked to m-a1 ONLY via the NULL workspace_id edge (not via shared project p-a1)
    m_a_null_target = Memory(id="m-a-null", workspace_id="ws-a", project_id=None, memory_type="fact", statement="Linked only via NULL edge", status="active")
    m_b1 = Memory(id="m-b1", workspace_id="ws-b", project_id="p-b1", memory_type="decision", statement="Beta secret one", status="active")
    m_b2 = Memory(id="m-b2", workspace_id="ws-b", project_id="p-b1", memory_type="fact", statement="Beta linked two", status="active")

    db.add_all([
        u1, u2, ws_a, ws_b, p_a1, p_a2, p_b1, t_a1, t_b1,
        m_a1, m_a2, m_a3, m_a_p2, m_a_forgotten, m_a_null_target, m_b1, m_b2,
    ])
    db.add_all([
        # Valid ws-a chain: m-a1 -> m-a2 -> m-a3
        RelationshipEdge(id="e-a1-a2", workspace_id="ws-a", source_type="memory", source_id="m-a1", relation="RELATED_TO", target_type="memory", target_id="m-a2"),
        RelationshipEdge(id="e-a2-a3", workspace_id="ws-a", source_type="memory", source_id="m-a2", relation="RELATED_TO", target_type="memory", target_id="m-a3"),
        # Cross-project edge inside ws-a
        RelationshipEdge(id="e-a1-ap2", workspace_id="ws-a", source_type="memory", source_id="m-a1", relation="RELATED_TO", target_type="memory", target_id="m-a-p2"),
        # Forgotten target edge in ws-a
        RelationshipEdge(id="e-a1-forg", workspace_id="ws-a", source_type="memory", source_id="m-a1", relation="RELATED_TO", target_type="memory", target_id="m-a-forg"),
        # NULL workspace_id edge — must NEVER leak into ws-a results
        RelationshipEdge(id="e-null", workspace_id=None, source_type="memory", source_id="m-a1", relation="RELATED_TO", target_type="memory", target_id="m-a-null"),
        # Cross-workspace forged edge stamped ws-a pointing to ws-b memory — must NEVER leak
        RelationshipEdge(id="e-forged-xws", workspace_id="ws-a", source_type="memory", source_id="m-a1", relation="RELATED_TO", target_type="memory", target_id="m-b1"),
        # Dangling edge pointing to missing node — must not crash or return invalid ID
        RelationshipEdge(id="e-dangling", workspace_id="ws-a", source_type="memory", source_id="m-a1", relation="RELATED_TO", target_type="memory", target_id="does-not-exist"),
        # Valid ws-b edge
        RelationshipEdge(id="e-b1-b2", workspace_id="ws-b", source_type="memory", source_id="m-b1", relation="RELATED_TO", target_type="memory", target_id="m-b2"),
        # Task-bridge cross-workspace forged edge
        RelationshipEdge(id="e-task-bridge", workspace_id="ws-a", source_type="memory", source_id="m-a1", relation="RELATES_TO", target_type="task", target_id="t-b1"),
        RelationshipEdge(id="e-task-b1-m", workspace_id="ws-a", source_type="task", source_id="t-b1", relation="RELATES_TO", target_type="memory", target_id="m-b2"),
    ])
    db.commit()

    yield db, Session, engine
    db.close()
    engine.dispose()


def test_db_native_graph_isolation_and_edge_safety(graph_db):
    db, _, _ = graph_db
    svc = KnowledgeGraphService()

    # 1-hop scoped strictly to ws-a
    hop1 = svc.find_connected_memories_db(db, "memory:m-a1", max_hops=1, workspace_id="ws-a")
    assert set(hop1) == {"m-a2", "m-a-p2"}
    assert "m-a-null" not in hop1       # NULL workspace_id edge blocked
    assert "m-b1" not in hop1           # Cross-workspace forged edge blocked
    assert "m-a-forg" not in hop1       # Forgotten memory excluded
    assert "does-not-exist" not in hop1 # Dangling endpoint ignored
    assert "m-a3" not in hop1           # Beyond 1 hop

    # 2-hop scoped strictly to ws-a reaches m-a3 but still blocks NULL, cross-ws, forgotten, task-bridge
    hop2 = svc.find_connected_memories_db(db, "memory:m-a1", max_hops=2, workspace_id="ws-a")
    assert {"m-a2", "m-a3", "m-a-p2"}.issubset(set(hop2))
    assert "m-a-null" not in hop2
    assert "m-b1" not in hop2
    assert "m-b2" not in hop2
    assert "m-a-forg" not in hop2

    # Project-scoped query blocks m-a-p2 even within ws-a
    proj_hop2 = svc.find_connected_memories_db(
        db, "memory:m-a1", max_hops=2, workspace_id="ws-a", project_id="p-a1"
    )
    assert "m-a2" in proj_hop2
    assert "m-a3" in proj_hop2
    assert "m-a-p2" not in proj_hop2

    # Starting node outside requested workspace returns empty immediately
    assert svc.find_connected_memories_db(db, "memory:m-b1", max_hops=2, workspace_id="ws-a") == []
    # Invalid inputs and zero hops return empty
    assert svc.find_connected_memories_db(db, "malformed", max_hops=2, workspace_id="ws-a") == []
    assert svc.find_connected_memories_db(db, "memory:m-a1", max_hops=0, workspace_id="ws-a") == []
    # Unreasonable max_hops safely clamped
    clamped = svc.find_connected_memories_db(db, "memory:m-a1", max_hops=MAX_GRAPH_HOPS + 10, workspace_id="ws-a")
    assert "m-b1" not in clamped and "m-a-null" not in clamped


def test_sync_from_db_now_scopes_tasks_and_edges(graph_db):
    db, _, _ = graph_db
    svc = KnowledgeGraphService()
    svc.sync_from_db(db, workspace_id="ws-a")

    assert "task:t-a1" in svc.graph.nodes
    assert "task:t-b1" not in svc.graph.nodes
    assert "memory:m-b1" not in svc.graph.nodes
    assert "memory:m-b2" not in svc.graph.nodes
    assert "memory:does-not-exist" not in svc.graph.nodes
    edge_ids = {data.get("id") for _, _, data in svc.graph.edges(data=True)}
    assert "e-a1-a2" in edge_ids
    assert "e-b1-b2" not in edge_ids
    assert "e-null" not in edge_ids
    assert "e-forged-xws" not in edge_ids
    assert "e-dangling" not in edge_ids


def test_retrieval_uses_db_native_graph_without_sync_from_db(graph_db, tmp_path, monkeypatch):
    db, _, _ = graph_db
    monkeypatch.setattr(
        graph_service,
        "sync_from_db",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("sync_from_db must not be called")),
    )
    monkeypatch.setattr(vs_module.vector_store, "search", lambda *args, **kwargs: [])

    engine = HybridRetrievalEngine()
    hits = engine.search(db=db, query="Alpha decision", workspace_id="ws-a", limit=10)
    hit_ids = {h.id for h in hits}
    assert "m-a1" in hit_ids
    assert "m-a2" in hit_ids        # Expanded via DB-native 1-hop edge
    assert "m-a-null" not in hit_ids
    assert "m-b1" not in hit_ids


def test_concurrent_db_native_graph_queries_are_isolated(graph_db, monkeypatch):
    _, Session, _ = graph_db
    svc = KnowledgeGraphService()
    errors = []
    ws_a_sets = []
    ws_b_sets = []

    def query_ws(ws_id, start_node, bucket):
        s = Session()
        try:
            for _ in range(10):
                res = set(svc.find_connected_memories_db(s, start_node, max_hops=2, workspace_id=ws_id))
                bucket.append(res)
        except Exception as exc:
            errors.append(str(exc))
        finally:
            s.close()

    threads = [
        threading.Thread(target=query_ws, args=("ws-a", "memory:m-a1", ws_a_sets)),
        threading.Thread(target=query_ws, args=("ws-b", "memory:m-b1", ws_b_sets)),
        threading.Thread(target=query_ws, args=("ws-a", "memory:m-a1", ws_a_sets)),
        threading.Thread(target=query_ws, args=("ws-b", "memory:m-b1", ws_b_sets)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    for res in ws_a_sets:
        assert "m-a2" in res and "m-a3" in res
        assert "m-b1" not in res and "m-b2" not in res and "m-a-null" not in res
    for res in ws_b_sets:
        assert res == {"m-b2"}


def test_request_cache_lock_is_noop_for_pgvector_store(monkeypatch):
    class FakePgStore(vs_module.BaseVectorStore):
        pass

    monkeypatch.setattr(actions_module, "get_vector_store", lambda: FakePgStore())
    lock_cm = actions_module._request_cache_lock()
    assert isinstance(lock_cm, type(nullcontext()))


def test_db_native_graph_query_count_is_bounded(graph_db):
    db, _, engine = graph_db
    svc = KnowledgeGraphService()
    sql_statements = []

    def before_execute(conn, cursor, statement, parameters, context, executemany):
        sql_statements.append(statement)

    event.listen(engine, "before_cursor_execute", before_execute)
    try:
        svc.find_connected_memories_db(db, "memory:m-a1", max_hops=1, workspace_id="ws-a")
        hop1_count = len(sql_statements)
        sql_statements.clear()
        svc.find_connected_memories_db(db, "memory:m-a1", max_hops=2, workspace_id="ws-a")
        hop2_count = len(sql_statements)
    finally:
        event.remove(engine, "before_cursor_execute", before_execute)

    # Bounded per-hop queries: start check (1) + up to 6 batched queries per hop (hop1 <= 6, hop2 <= 13)
    assert hop1_count <= 6, f"Unexpected 1-hop query count: {hop1_count}"
    assert hop2_count <= 13, f"Unexpected 2-hop query count: {hop2_count}"
