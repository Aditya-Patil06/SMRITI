import ast
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import smriti.actions_app as actions_module
import smriti.mcp_server as mcp_module
from smriti.memory_service import (
    DatabaseNotInitializedError,
    InvalidQueryError,
    MemoryService,
    ProjectNotFoundError,
    WorkspaceNotFoundError,
    memory_service,
)
from smriti.models import Base, Memory, Project, RelationshipEdge, User, Workspace
import smriti.vector_store as vs_module

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def facade_db(tmp_path, monkeypatch):
    db_file = tmp_path / "facade_test.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()

    u1 = User(id="u1", username="alice")
    u2 = User(id="u2", username="bob")
    ws_a = Workspace(id="ws-a", user_id="u1", name="Alice A")
    ws_b = Workspace(id="ws-b", user_id="u2", name="Bob B")
    p_a1 = Project(id="p-a1", workspace_id="ws-a", name="Project A1")
    p_a2 = Project(id="p-a2", workspace_id="ws-a", name="Project A2")
    p_b1 = Project(id="p-b1", workspace_id="ws-b", name="Project B1")

    m_a1 = Memory(id="m-a1", workspace_id="ws-a", project_id="p-a1", memory_type="decision", statement="Use FastAPI backend", status="active")
    m_a2 = Memory(id="m-a2", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="Linked alpha fact", status="active")
    m_a_null = Memory(id="m-a-null", workspace_id="ws-a", project_id=None, memory_type="fact", statement="Null edge only", status="active")
    m_a_p2 = Memory(id="m-a-p2", workspace_id="ws-a", project_id="p-a2", memory_type="fact", statement="Project A2 FastAPI note", status="active")
    m_b1 = Memory(id="m-b1", workspace_id="ws-b", project_id="p-b1", memory_type="decision", statement="Bob FastAPI secret", status="active")

    db.add_all([u1, u2, ws_a, ws_b, p_a1, p_a2, p_b1, m_a1, m_a2, m_a_null, m_a_p2, m_b1])
    db.add_all([
        RelationshipEdge(id="e-a1-a2", workspace_id="ws-a", source_type="memory", source_id="m-a1", relation="RELATED_TO", target_type="memory", target_id="m-a2"),
        RelationshipEdge(id="e-null", workspace_id=None, source_type="memory", source_id="m-a1", relation="RELATED_TO", target_type="memory", target_id="m-a-null"),
        RelationshipEdge(id="e-xws", workspace_id="ws-a", source_type="memory", source_id="m-a1", relation="RELATED_TO", target_type="memory", target_id="m-b1"),
    ])
    db.commit()

    monkeypatch.setattr(vs_module.vector_store, "search", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        actions_module.graph_service,
        "sync_from_db",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("sync_from_db must not be called")),
    )

    yield db, Session, engine
    db.close()
    engine.dispose()


def test_memory_service_schema_check(tmp_path, facade_db):
    db, _, _ = facade_db
    svc = MemoryService()
    svc.check_database_initialized(db)

    empty_engine = create_engine(f"sqlite:///{tmp_path / 'empty.db'}", connect_args={"check_same_thread": False})
    empty_db = sessionmaker(bind=empty_engine)()
    try:
        with pytest.raises(DatabaseNotInitializedError, match="not initialized"):
            svc.check_database_initialized(empty_db)
    finally:
        empty_db.close()
        empty_engine.dispose()


def test_memory_service_workspace_and_project_isolation(facade_db):
    db, _, _ = facade_db
    svc = MemoryService()

    # Workspace listing
    ws_ids = [w.id for w in svc.list_workspaces(db, user_id="u1")]
    assert ws_ids == ["ws-a"]

    # Project listing + cross-user rejection
    proj_ids = {p.id for p in svc.list_projects(db, workspace_id="ws-a", user_id="u1")}
    assert proj_ids == {"p-a1", "p-a2"}
    with pytest.raises(WorkspaceNotFoundError):
        svc.list_projects(db, workspace_id="ws-b", user_id="u1")

    # Search scoped to ws-a includes DB-native 1-hop m-a2, blocks NULL edge & cross-ws
    hits = svc.search_memories(db, user_id="u1", workspace_id="ws-a", query="FastAPI")
    hit_ids = {h.id for h in hits}
    assert {"m-a1", "m-a2", "m-a-p2"}.issubset(hit_ids)
    assert "m-a-null" not in hit_ids
    assert "m-b1" not in hit_ids

    # Project-scoped search blocks m-a-p2
    p1_hits = svc.search_memories(db, user_id="u1", workspace_id="ws-a", query="FastAPI", project_id="p-a1")
    p1_ids = {h.id for h in p1_hits}
    assert "m-a1" in p1_ids and "m-a2" in p1_ids
    assert "m-a-p2" not in p1_ids

    # Cross-workspace project and unauthorized workspace rejected
    with pytest.raises(ProjectNotFoundError):
        svc.search_memories(db, user_id="u1", workspace_id="ws-a", query="FastAPI", project_id="p-b1")
    with pytest.raises(WorkspaceNotFoundError):
        svc.search_memories(db, user_id="u1", workspace_id="ws-b", query="FastAPI")

    # Invalid query / limit rejected
    with pytest.raises(InvalidQueryError):
        svc.search_memories(db, user_id="u1", workspace_id="ws-a", query="   ")
    with pytest.raises(InvalidQueryError):
        svc.search_memories(db, user_id="u1", workspace_id="ws-a", query="FastAPI", limit=21)
    with pytest.raises(InvalidQueryError):
        svc.search_memories(db, user_id="u1", workspace_id="ws-a", query="FastAPI", limit=0)

    # Context package scoping
    pkg = svc.build_context_package(db, user_id="u1", workspace_id="ws-a", query="FastAPI", project_id="p-a1")
    pkg_ids = {m["id"] for m in pkg.relevant_memories}
    assert "m-a1" in pkg_ids and "m-a2" in pkg_ids
    assert "m-b1" not in pkg_ids and "m-a-p2" not in pkg_ids and "m-a-null" not in pkg_ids

    with pytest.raises(ProjectNotFoundError):
        svc.build_context_package(db, user_id="u1", workspace_id="ws-a", query="FastAPI", project_id="p-b1")
    with pytest.raises(WorkspaceNotFoundError):
        svc.build_context_package(db, user_id="u1", workspace_id="ws-b", query="FastAPI")


def test_memory_service_does_not_close_or_commit_caller_session(facade_db):
    db, _, _ = facade_db
    svc = MemoryService()

    with (
        patch.object(db, "close", wraps=db.close) as spy_close,
        patch.object(db, "commit", wraps=db.commit) as spy_commit,
        patch.object(db, "rollback", wraps=db.rollback) as spy_rollback,
    ):
        svc.list_workspaces(db, user_id="u1")
        svc.list_projects(db, workspace_id="ws-a", user_id="u1")
        svc.search_memories(db, user_id="u1", workspace_id="ws-a", query="FastAPI")
        svc.build_context_package(db, user_id="u1", workspace_id="ws-a", query="FastAPI", project_id="p-a1")

    assert spy_close.call_count == 0
    assert spy_commit.call_count == 0
    assert spy_rollback.call_count == 0


def test_actions_adapter_delegates_to_memory_service(facade_db, monkeypatch):
    _, Session, _ = facade_db

    def override_get_db():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    monkeypatch.setenv("SMRITI_ACTIONS_API_KEY", "facade-test-key")
    monkeypatch.setenv("SMRITI_ACTIONS_USER_ID", "u1")
    monkeypatch.setattr(actions_module.settings, "actions_api_key", "facade-test-key")
    monkeypatch.setattr(actions_module.settings, "actions_user_id", "u1")
    monkeypatch.setattr(actions_module, "SessionLocal", Session)
    monkeypatch.setattr(actions_module, "_request_cache_lock", lambda: __import__("contextlib").nullcontext())
    monkeypatch.setattr(actions_module, "refresh_caches_if_needed", lambda db: None)
    actions_module.app.dependency_overrides[actions_module.get_db] = override_get_db

    headers = {"Authorization": "Bearer facade-test-key"}
    try:
        with (
            patch.object(memory_service, "list_workspaces", wraps=memory_service.list_workspaces) as spy_ws,
            patch.object(memory_service, "list_projects", wraps=memory_service.list_projects) as spy_proj,
            patch.object(memory_service, "search_memories", wraps=memory_service.search_memories) as spy_search,
            patch.object(memory_service, "build_context_package", wraps=memory_service.build_context_package) as spy_ctx,
        ):
            client = TestClient(actions_module.app)
            assert [w["id"] for w in client.get("/actions/workspaces", headers=headers).json()] == ["ws-a"]
            assert {p["id"] for p in client.get("/actions/projects?workspace_id=ws-a", headers=headers).json()} == {"p-a1", "p-a2"}
            search_res = client.get("/actions/search?query=FastAPI&workspace_id=ws-a&project_id=p-a1", headers=headers)
            assert search_res.status_code == 200
            assert "m-a1" in {h["id"] for h in search_res.json()}
            ctx_res = client.get("/actions/context?query=FastAPI&workspace_id=ws-a&project_id=p-a1", headers=headers)
            assert ctx_res.status_code == 200
            assert "m-a1" in {m["id"] for m in ctx_res.json()["relevant_memories"]}

        assert spy_ws.call_count == 1
        assert spy_proj.call_count == 1
        assert spy_search.call_count == 1
        assert spy_ctx.call_count == 1
    finally:
        actions_module.app.dependency_overrides.clear()


def test_mcp_adapter_delegates_to_memory_service(facade_db, monkeypatch):
    _, Session, _ = facade_db
    monkeypatch.setenv("SMRITI_MCP_USER_ID", "u1")
    monkeypatch.setattr(mcp_module.settings, "mcp_user_id", "u1")
    monkeypatch.setattr(mcp_module, "SessionLocal", Session)
    monkeypatch.setattr(mcp_module, "_bootstrap_completed", True)

    with (
        patch.object(memory_service, "list_workspaces", wraps=memory_service.list_workspaces) as spy_ws,
        patch.object(memory_service, "list_projects", wraps=memory_service.list_projects) as spy_proj,
        patch.object(memory_service, "search_memories", wraps=memory_service.search_memories) as spy_search,
        patch.object(memory_service, "build_context_package", wraps=memory_service.build_context_package) as spy_ctx,
    ):
        assert [w["id"] for w in mcp_module.execute_list_workspaces()["workspaces"]] == ["ws-a"]
        assert {p["id"] for p in mcp_module.execute_list_projects("ws-a")["projects"]} == {"p-a1", "p-a2"}
        search_out = mcp_module.execute_search_memories(query="FastAPI", workspace_id="ws-a", project_id="p-a1")
        assert "m-a1" in {h["id"] for h in search_out["results"]}
        ctx_out = mcp_module.execute_build_context_package(workspace_id="ws-a", project_id="p-a1", query="FastAPI")
        assert "m-a1" in {m["id"] for m in ctx_out["relevant_memories"]}

    assert spy_ws.call_count == 1
    assert spy_proj.call_count == 1
    assert spy_search.call_count == 1
    assert spy_ctx.call_count == 1


def test_memory_service_has_no_provider_specific_imports():
    source = (REPO_ROOT / "smriti" / "memory_service.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {"fastapi", "mcp", "openai", "anthropic", "google"}
    imported_roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert forbidden.isdisjoint(imported_roots), f"Forbidden imports in memory_service: {forbidden & imported_roots}"
