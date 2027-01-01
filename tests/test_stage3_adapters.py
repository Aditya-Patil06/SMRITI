"""SMRITI Stage 3, Task 3.6 — Adapter Integration Tests (Actions & MCP)."""

from datetime import datetime, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import smriti.actions_app as actions_module
from smriti.auth import create_credential
from smriti.context_engine import context_engine
from smriti.embeddings import MockEmbeddingProvider
import smriti.mcp_server as mcp_module
from smriti.models import (
    AuditLog,
    Base,
    Conversation,
    Memory,
    MemoryVersion,
    Message,
    Project,
    RelationshipEdge,
    User,
    Workspace,
    get_db,
)
from smriti.sharing import create_share, revoke_share
from smriti.vector_store import InMemoryVectorStore
import smriti.vector_store as vs_module


@pytest.fixture
def adapter_env(tmp_path, monkeypatch):
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=eng)

    vs = InMemoryVectorStore(
        embedding_provider=MockEmbeddingProvider(dimension=64),
        storage_path=str(tmp_path / "adapters_vec.json"),
    )
    orig_vs_inst = vs_module._vector_store_instance
    orig_vs_proxy = vs_module.vector_store
    vs_module._vector_store_instance = vs
    vs_module.vector_store = vs

    now = datetime.now(timezone.utc)
    with Session() as db:
        db.add_all([
            User(id="alice", username="alice"),
            User(id="bob", username="bob"),
        ])
        db.flush()
        db.add_all([
            Workspace(id="ws-a", user_id="alice", name="Alice WS"),
            Workspace(id="ws-b", user_id="bob", name="Bob WS"),
        ])
        db.flush()
        db.add_all([
            Project(id="p-a", workspace_id="ws-a", name="Alice Proj"),
            Project(id="p-b", workspace_id="ws-b", name="Bob Proj"),
        ])
        db.flush()
        conv = Conversation(id="conv-a", title="Secret Alice Chat")
        msg = Message(id="msg-a", conversation_id="conv-a", role="user", content="Top secret private chat snippet")
        db.add_all([conv, msg])
        db.flush()
        m_shared = Memory(
            id="ma-sh",
            workspace_id="ws-a",
            project_id="p-a",
            memory_type="decision",
            statement="Shared adapter blueprint decision",
            rationale="Public to Bob",
            status="active",
            confidence=0.9,
            source_message_id="msg-a",
            source_conversation_id="conv-a",
            last_confirmed_at=now,
        )
        m_linked = Memory(
            id="ma-lk",
            workspace_id="ws-a",
            project_id="p-a",
            memory_type="fact",
            statement="Shared adapter linked constraint",
            status="active",
            confidence=0.85,
            last_confirmed_at=now,
        )
        m_priv = Memory(
            id="ma-priv",
            workspace_id="ws-a",
            project_id="p-a",
            memory_type="fact",
            statement="Private unshared blueprint secret",
            status="active",
            confidence=0.95,
            last_confirmed_at=now,
        )
        m_bob = Memory(
            id="mb-1",
            workspace_id="ws-b",
            project_id="p-b",
            memory_type="decision",
            statement="Bob owned architecture decision",
            status="active",
            confidence=0.88,
            last_confirmed_at=now,
        )
        db.add_all([m_shared, m_linked, m_priv, m_bob])
        db.flush()
        db.add_all([
            MemoryVersion(
                id="mv-1",
                memory_id="mb-1",
                version_number=1.0,
                statement="Bob initial draft",
                status="active",
                change_reason="initial",
                created_at=now,
            ),
            MemoryVersion(
                id="mv-2",
                memory_id="mb-1",
                version_number=2.0,
                statement="Bob owned architecture decision",
                status="active",
                change_reason="refined",
                created_at=now,
            ),
            RelationshipEdge(
                id="edge-sh",
                workspace_id="ws-a",
                source_type="memory",
                source_id="ma-sh",
                relation="SUPPORTS",
                target_type="memory",
                target_id="ma-lk",
            ),
            RelationshipEdge(
                id="edge-priv",
                workspace_id="ws-a",
                source_type="memory",
                source_id="ma-sh",
                relation="RELATED_TO",
                target_type="memory",
                target_id="ma-priv",
            ),
        ])
        db.flush()
        share = create_share(
            db,
            actor_user_id="alice",
            source_workspace_id="ws-a",
            target_workspace_id="ws-b",
            label="Alice->Bob Blueprint",
            memory_ids=["ma-sh", "ma-lk"],
            edge_ids=["edge-sh"],
            expose_source_workspace_id=False,
        )
        share_id = share.id
        _, tok_bob_ro = create_credential(db, user_id="bob", label="bob-ro", scopes=("read",))
        _, tok_bob_sh = create_credential(db, user_id="bob", label="bob-sh", scopes=("read", "read_shared"))
        db.commit()

        for mem in (m_shared, m_linked, m_priv, m_bob):
            vs.upsert(
                mem.id,
                mem.statement,
                meta={"workspace_id": mem.workspace_id, "project_id": mem.project_id, "status": mem.status},
                auto_save=False,
            )
        vs.save()

    monkeypatch.setattr(actions_module, "SessionLocal", Session)
    monkeypatch.setattr(actions_module, "vector_store", vs)
    monkeypatch.setattr(actions_module, "_last_vector_signature", None)
    monkeypatch.setattr(actions_module.app, "openapi_schema", None)
    monkeypatch.setenv("SMRITI_ACTIONS_API_KEY", "legacy-test-key")
    monkeypatch.setenv("SMRITI_ACTIONS_USER_ID", "bob")

    monkeypatch.setattr(mcp_module, "SessionLocal", Session)
    monkeypatch.setattr(mcp_module, "_bootstrap_completed", True)
    monkeypatch.delenv("SMRITI_MCP_API_KEY", raising=False)
    monkeypatch.setenv("SMRITI_MCP_USER_ID", "bob")
    monkeypatch.setattr(mcp_module.settings, "mcp_api_key", None)
    monkeypatch.setattr(mcp_module.settings, "mcp_user_id", "bob")

    def override_get_db():
        with Session() as db:
            yield db

    actions_module.app.dependency_overrides[get_db] = override_get_db
    try:
        yield {
            "engine": eng,
            "Session": Session,
            "share_id": share_id,
            "tok_bob_ro": tok_bob_ro,
            "tok_bob_sh": tok_bob_sh,
            "legacy_key": "legacy-test-key",
        }
    finally:
        actions_module.app.dependency_overrides.clear()
        actions_module.app.openapi_schema = None
        vs_module._vector_store_instance = orig_vs_inst
        vs_module.vector_store = orig_vs_proxy
        eng.dispose()


def test_actions_stage3_freshness_include_shared_and_privacy(adapter_env):
    share_id = adapter_env["share_id"]
    tok_ro = adapter_env["tok_bob_ro"]
    tok_sh = adapter_env["tok_bob_sh"]
    legacy = adapter_env["legacy_key"]

    with TestClient(actions_module.app) as client:
        # OpenAPI stays strictly 4 GET operations
        schema = client.get("/actions/openapi.json", headers={"Authorization": f"Bearer {tok_sh}"}).json()
        assert sorted(schema["paths"].keys()) == [
            "/actions/context",
            "/actions/projects",
            "/actions/search",
            "/actions/workspaces",
        ]
        for path_item in schema["paths"].values():
            assert list(path_item.keys()) == ["get"]

        # Default include_shared=False returns owned hits with freshness + score_breakdown, never shared
        r_def = client.get(
            "/actions/search",
            params={"query": "blueprint", "workspace_id": "ws-b"},
            headers={"Authorization": f"Bearer {tok_sh}"},
        )
        assert r_def.status_code == 200
        def_ids = {h["id"] for h in r_def.json()}
        assert "ma-sh" not in def_ids and "ma-priv" not in def_ids
        assert all(h["freshness"] is not None for h in r_def.json())
        assert all("score_breakdown" in h["metadata"] for h in r_def.json())

        # read-only DB credential and legacy env token CANNOT use include_shared=True
        for bad_tok in (tok_ro, legacy):
            r_deny = client.get(
                "/actions/search",
                params={"query": "blueprint", "workspace_id": "ws-b", "include_shared": True},
                headers={"Authorization": f"Bearer {bad_tok}"},
            )
            assert r_deny.status_code == 403

            r_ctx_deny = client.get(
                "/actions/context",
                params={"query": "blueprint", "workspace_id": "ws-b", "include_shared": True},
                headers={"Authorization": f"Bearer {bad_tok}"},
            )
            assert r_ctx_deny.status_code == 403

        # read_shared credential receives allowlisted shared memories only, with redacted source_workspace_id
        r_sh = client.get(
            "/actions/search",
            params={"query": "blueprint", "workspace_id": "ws-b", "include_shared": True},
            headers={"Authorization": f"Bearer {tok_sh}"},
        )
        assert r_sh.status_code == 200
        by_id = {h["id"]: h for h in r_sh.json()}
        assert "ma-sh" in by_id and "ma-lk" in by_id
        assert "ma-priv" not in by_id
        assert by_id["ma-sh"]["metadata"]["is_shared"] is True
        assert by_id["ma-sh"]["metadata"]["share_id"] == share_id
        assert by_id["ma-sh"]["metadata"]["source_workspace_id"] is None
        assert by_id["ma-sh"]["metadata"]["workspace_id"] is None
        assert by_id["ma-sh"]["freshness"]["state"] is not None

        # Context package includes shared memory with freshness and redacts private source message/conversation
        r_ctx = client.get(
            "/actions/context",
            params={"query": "blueprint", "workspace_id": "ws-b", "project_id": "p-b", "include_shared": True},
            headers={"Authorization": f"Bearer {tok_sh}"},
        )
        assert r_ctx.status_code == 200
        pkg = r_ctx.json()
        mem_map = {m["id"]: m for m in pkg["relevant_memories"]}
        assert "ma-sh" in mem_map and "ma-priv" not in mem_map
        assert mem_map["ma-sh"]["is_shared"] is True
        assert mem_map["ma-sh"]["source_workspace_id"] is None
        assert mem_map["ma-sh"]["freshness"] is not None
        assert all("msg-a" not in str(s) and "Secret Alice Chat" not in str(s) for s in pkg["sources"])

        # Immediate revocation stops Actions shared access
        with adapter_env["Session"]() as db:
            revoke_share(db, share_id, "alice")
            denials = db.query(AuditLog).filter(AuditLog.action == "authz_denied").count()
            assert denials >= 2

        r_after = client.get(
            "/actions/search",
            params={"query": "blueprint", "workspace_id": "ws-b", "include_shared": True},
            headers={"Authorization": f"Bearer {tok_sh}"},
        )
        assert r_after.status_code == 200
        assert all(h["id"] not in ("ma-sh", "ma-lk", "ma-priv") for h in r_after.json())


def test_context_engine_skips_private_source_message_queries_for_shared_memories(adapter_env):
    from smriti.sharing import get_active_shared_index

    executed_sql = []

    def listener(conn, cursor, statement, parameters, context, executemany):
        executed_sql.append(statement)

    eng = adapter_env["engine"]
    event.listen(eng, "before_cursor_execute", listener)
    try:
        with adapter_env["Session"]() as db:
            sh_idx = get_active_shared_index(db, "ws-b")
            pkg = context_engine.build_context(
                db=db,
                query="blueprint",
                workspace_id="ws-b",
                project_id="p-b",
                shared_index=sh_idx,
            )
            assert any(m["id"] == "ma-sh" for m in pkg.relevant_memories)
            assert pkg.sources == []
    finally:
        event.remove(eng, "before_cursor_execute", listener)

    # Confirm private `messages` and `conversations` tables were NEVER queried for shared memories
    assert not any("FROM messages" in sql for sql in executed_sql)
    assert not any("FROM conversations" in sql for sql in executed_sql)


def test_mcp_stage3_freshness_versions_and_read_shared_scope(adapter_env, monkeypatch):
    share_id = adapter_env["share_id"]
    tok_ro = adapter_env["tok_bob_ro"]
    tok_sh = adapter_env["tok_bob_sh"]

    # 1. Local single-user mode: freshness present, versions work, shared tools FAIL CLOSED
    sr = mcp_module.execute_search_memories(query="architecture", workspace_id="ws-b")
    assert len(sr["results"]) >= 1
    assert sr["results"][0]["freshness"] is not None
    assert "state" in sr["results"][0]["freshness"]

    ver = mcp_module.execute_get_memory_versions(memory_id="mb-1", workspace_id="ws-b")
    assert [v["version_number"] for v in ver["versions"]] == [1.0, 2.0]

    # Cross-workspace memory version rejected uniformly
    with pytest.raises(ToolError):
        mcp_module.execute_get_memory_versions(memory_id="ma-priv", workspace_id="ws-b")

    # Without SMRITI_MCP_API_KEY, shared access MUST fail closed
    with pytest.raises(ToolError, match="read_shared"):
        mcp_module.execute_search_memories(query="blueprint", workspace_id="ws-b", include_shared=True)
    with pytest.raises(ToolError, match="read_shared"):
        mcp_module.execute_get_shared_memory(memory_id="ma-sh", workspace_id="ws-b")
    with pytest.raises(ToolError, match="read_shared"):
        mcp_module.execute_get_shared_subgraph(share_id=share_id, workspace_id="ws-b")

    # 2. Invalid SMRITI_MCP_API_KEY MUST fail closed (never falls back to SMRITI_MCP_USER_ID)
    monkeypatch.setenv("SMRITI_MCP_API_KEY", "not-a-valid-smk-token")
    with pytest.raises(ToolError):
        mcp_module.execute_list_workspaces()

    # 3. read-only DB credential: versions work, shared tools DENIED
    monkeypatch.setenv("SMRITI_MCP_API_KEY", tok_ro)
    assert len(mcp_module.execute_get_memory_versions(memory_id="mb-1", workspace_id="ws-b")["versions"]) == 2
    with pytest.raises(ToolError, match="read_shared"):
        mcp_module.execute_search_memories(query="blueprint", workspace_id="ws-b", include_shared=True)
    with pytest.raises(ToolError, match="read_shared"):
        mcp_module.execute_get_shared_memory(memory_id="ma-sh", workspace_id="ws-b")
    with pytest.raises(ToolError, match="read_shared"):
        mcp_module.execute_get_shared_subgraph(share_id=share_id, workspace_id="ws-b")

    # 4. read_shared DB credential: allowlisted shared retrieval & subgraph with privacy redaction
    monkeypatch.setenv("SMRITI_MCP_API_KEY", tok_sh)
    sh_hits = mcp_module.execute_search_memories(query="blueprint", workspace_id="ws-b", include_shared=True)
    sh_ids = {h["id"] for h in sh_hits["results"]}
    assert "ma-sh" in sh_ids and "ma-lk" in sh_ids
    assert "ma-priv" not in sh_ids

    sh_mem = mcp_module.execute_get_shared_memory(memory_id="ma-sh", workspace_id="ws-b")
    assert sh_mem["is_shared"] is True
    assert sh_mem["source_workspace_id"] is None

    sh_sub = mcp_module.execute_get_shared_subgraph(share_id=share_id, workspace_id="ws-b")
    assert {m["id"] for m in sh_sub["memories"]} == {"ma-sh", "ma-lk"}
    assert {e["id"] for e in sh_sub["edges"]} == {"edge-sh"}
    assert sh_sub["source_workspace_id"] is None
    assert all(m["source_workspace_id"] is None for m in sh_sub["memories"])
    assert "ma-priv" not in {m["id"] for m in sh_sub["memories"]}
