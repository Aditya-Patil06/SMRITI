"""Focused tests for SMRITI Stage 3, Task 3.5:
Explicit Cross-Workspace Sharing & Selective Subgraph Publishing.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import json

from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from smriti.auth import authenticate_bearer_token, create_credential
from smriti.canonical_export import CanonicalExportEngine
from smriti.embeddings import MockEmbeddingProvider
from smriti.memory_service import InsufficientScopeError, MemoryNotFoundError, memory_service
from smriti.models import (
    AuditLog,
    Base,
    Memory,
    Project,
    RelationshipEdge,
    User,
    Workspace,
    WorkspaceShare,
)
from smriti.sharing import (
    ShareNotFoundError,
    ShareValidationError,
    create_share,
    get_active_shared_index,
    list_incoming_shares,
    list_outgoing_shares,
    revoke_share,
)
import smriti.vector_store as vs_module
from smriti.vector_store import InMemoryVectorStore

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def sharing_db(tmp_path, monkeypatch):
    db_file = tmp_path / "sharing_s3.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = Session()
    vs = InMemoryVectorStore(MockEmbeddingProvider(dimension=64), storage_path=str(tmp_path / "vec.json"))
    monkeypatch.setattr(vs_module, "_vector_store_instance", vs)
    monkeypatch.setattr(vs_module, "vector_store", vs)
    monkeypatch.setattr("smriti.retrieval.vector_store", vs)
    try:
        db.add_all([User(id="u-a", username="alice"), User(id="u-b", username="bob"), User(id="u-c", username="carol")])
        db.flush()
        db.add_all([
            Workspace(id="ws-a", user_id="u-a", name="Alice Src", is_default=True),
            Workspace(id="ws-b", user_id="u-b", name="Bob Dst", is_default=True),
            Workspace(id="ws-c", user_id="u-c", name="Carol Other", is_default=True),
        ])
        db.flush()
        db.add(Project(id="p-b1", workspace_id="ws-b", name="Bob Proj 1"))
        db.flush()
        db.add_all([
            Memory(id="ma-1", workspace_id="ws-a", memory_type="decision", statement="Shared alpha blueprint"),
            Memory(id="ma-2", workspace_id="ws-a", memory_type="solution", statement="Shared beta companion"),
            Memory(id="ma-priv", workspace_id="ws-a", memory_type="fact", statement="Private alpha unshared secret"),
            Memory(id="ma-bridge", workspace_id="ws-a", memory_type="fact", statement="Connected only via private unshared node"),
            Memory(id="ma-forg", workspace_id="ws-a", memory_type="fact", statement="Forgotten alice note", status="forgotten"),
            Memory(id="mb-local", workspace_id="ws-b", project_id="p-b1", memory_type="fact", statement="Bob local alpha note"),
        ])
        db.add_all([
            # Published subgraph edge between two shared memories
            RelationshipEdge(id="ea-12", workspace_id="ws-a", source_type="memory", source_id="ma-1", relation="HAS_SOLUTION", target_type="memory", target_id="ma-2"),
            # Edge to unshared memory (must NEVER be publishable or traversed!)
            RelationshipEdge(id="ea-1p", workspace_id="ws-a", source_type="memory", source_id="ma-1", relation="RELATED_TO", target_type="memory", target_id="ma-priv"),
            # Second hop beyond unshared node
            RelationshipEdge(id="ea-pb", workspace_id="ws-a", source_type="memory", source_id="ma-priv", relation="RELATED_TO", target_type="memory", target_id="ma-bridge"),
        ])
        db.commit()
        yield db, Session, engine, vs
    finally:
        db.close()
        engine.dispose()


def test_explicit_share_validation_and_selective_allowlist(sharing_db):
    db, Session, _, _ = sharing_db

    # Unauthorized user cannot publish from ws-a
    with pytest.raises(ShareNotFoundError):
        create_share(db, "u-b", "ws-a", "ws-b", "steal", ["ma-1"], audit_session_factory=Session)

    # Self-share and missing destination rejected
    with pytest.raises(ShareValidationError):
        create_share(db, "u-a", "ws-a", "ws-a", "self", ["ma-1"], audit_session_factory=Session)
    with pytest.raises(ShareValidationError):
        create_share(db, "u-a", "ws-a", "ws-missing", "bad-dst", ["ma-1"], audit_session_factory=Session)

    # Empty selection and forgotten memory rejected
    with pytest.raises(ShareValidationError):
        create_share(db, "u-a", "ws-a", "ws-b", "empty", [], audit_session_factory=Session)
    with pytest.raises(ShareValidationError):
        create_share(db, "u-a", "ws-a", "ws-b", "forg", ["ma-forg"], audit_session_factory=Session)

    # Edge exposing unshared endpoint MUST be rejected
    with pytest.raises(ShareValidationError):
        create_share(db, "u-a", "ws-a", "ws-b", "leak-edge", ["ma-1", "ma-2"], edge_ids=["ea-1p"], audit_session_factory=Session)

    # Naive / past expires_at rejected
    with pytest.raises(ShareValidationError):
        create_share(db, "u-a", "ws-a", "ws-b", "naive", ["ma-1"], expires_at=datetime(2030, 1, 1), audit_session_factory=Session)
    with pytest.raises(ShareValidationError):
        create_share(db, "u-a", "ws-a", "ws-b", "past", ["ma-1"], expires_at=datetime.now(timezone.utc) - timedelta(minutes=1), audit_session_factory=Session)

    # Valid explicit selective subgraph share
    share = create_share(
        db, "u-a", "ws-a", "ws-b", "Shared Blueprint",
        memory_ids=["ma-1", "ma-2"], edge_ids=["ea-12"],
        expose_source_workspace_id=False,
    )
    assert share.permission == "read"
    assert share.expires_at is None
    assert share.revoked_at is None

    # Audit created without leaking memory content
    aud = db.query(AuditLog).filter_by(action="share_created", entity_id=share.id).first()
    assert aud is not None and aud.actor_user_id == "u-a"
    assert "Shared alpha blueprint" not in json.dumps(aud.details)

    # No accidental re-sharing from destination workspace ws-b
    with pytest.raises(ShareValidationError):
        create_share(db, "u-b", "ws-b", "ws-c", "reshare", ["ma-1"], audit_session_factory=Session)


def test_read_shared_scope_retrieval_subgraph_and_privacy(sharing_db):
    db, Session, _, _ = sharing_db
    share = create_share(
        db, "u-a", "ws-a", "ws-b", "Alpha Share",
        memory_ids=["ma-1", "ma-2"], edge_ids=["ea-12"],
        expose_source_workspace_id=False,
    )

    _, tok_read_only = create_credential(db, user_id="u-b", label="bob-read", scopes=("read",))
    _, tok_shared = create_credential(db, user_id="u-b", label="bob-shared", scopes=("read", "read_shared"))
    _, tok_carol = create_credential(db, user_id="u-c", label="carol-shared", scopes=("read", "read_shared"))
    ctx_ro = authenticate_bearer_token(db, tok_read_only, audit_session_factory=Session)
    ctx_sh = authenticate_bearer_token(db, tok_shared, audit_session_factory=Session)
    ctx_carol = authenticate_bearer_token(db, tok_carol, audit_session_factory=Session)

    # Default search (include_shared=False) does NOT return shared memories
    default_hits = memory_service.search_memories(db, None, "ws-b", "alpha", auth_context=ctx_sh)
    assert {h.id for h in default_hits} == {"mb-local"}

    # include_shared=True WITHOUT read_shared scope -> InsufficientScopeError
    with pytest.raises(InsufficientScopeError):
        memory_service.search_memories(db, None, "ws-b", "alpha", auth_context=ctx_ro, include_shared=True)
    with pytest.raises(InsufficientScopeError):
        memory_service.get_shared_memory(db, "ma-1", "ws-b", auth_context=ctx_ro)
    with pytest.raises(InsufficientScopeError):
        memory_service.get_shared_subgraph(db, share.id, "ws-b", auth_context=ctx_ro)

    # include_shared=True WITH read_shared returns owned + allowlisted shared + allowlisted edge neighbor,
    # NEVER unshared ma-priv or ma-bridge!
    sh_hits = memory_service.search_memories(db, None, "ws-b", "alpha", auth_context=ctx_sh, include_shared=True)
    by_id = {h.id: h for h in sh_hits}
    assert {"mb-local", "ma-1", "ma-2"}.issubset(by_id.keys())
    assert "ma-priv" not in by_id
    assert "ma-bridge" not in by_id
    assert by_id["mb-local"].metadata["is_shared"] is False
    assert by_id["ma-1"].metadata["is_shared"] is True
    assert by_id["ma-1"].metadata["share_id"] == share.id
    # Privacy: source_workspace_id redacted when expose_source_workspace_id=False
    assert by_id["ma-1"].metadata["source_workspace_id"] is None
    assert by_id["ma-1"].metadata["workspace_id"] is None
    assert by_id["ma-2"].metadata["graph_path"]["relation"] == "HAS_SOLUTION"

    # Single shared memory lookup & guessed ID uniform not-found
    single = memory_service.get_shared_memory(db, "ma-1", "ws-b", auth_context=ctx_sh)
    assert single["is_shared"] is True and single["source_workspace_id"] is None
    with pytest.raises(MemoryNotFoundError):
        memory_service.get_shared_memory(db, "ma-priv", "ws-b", auth_context=ctx_sh)
    with pytest.raises(MemoryNotFoundError):
        memory_service.get_shared_memory(db, "ma-1", "ws-c", auth_context=ctx_carol)

    # Subgraph endpoint returns only published memories and edges
    sg = memory_service.get_shared_subgraph(db, share.id, "ws-b", auth_context=ctx_sh)
    assert {m["id"] for m in sg["memories"]} == {"ma-1", "ma-2"}
    assert [e["id"] for e in sg["edges"]] == ["ea-12"]
    assert sg["source_workspace_id"] is None
    with pytest.raises(ShareNotFoundError):
        memory_service.get_shared_subgraph(db, share.id, "ws-c", auth_context=ctx_carol)

    # Context package supports include_shared=True cleanly
    pkg = memory_service.build_context_package(db, None, "ws-b", "alpha", auth_context=ctx_sh, include_shared=True)
    pkg_ids = {m["id"] for m in pkg.relevant_memories}
    assert "ma-1" in pkg_ids and "ma-priv" not in pkg_ids


def test_revocation_expiration_and_canonical_export(sharing_db):
    db, Session, _, _ = sharing_db
    share_exp = create_share(
        db, "u-a", "ws-a", "ws-b", "Expiring",
        memory_ids=["ma-1"],
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        expose_source_workspace_id=True,
    )
    _, tok_sh = create_credential(db, user_id="u-b", label="bob-sh", scopes=("read", "read_shared"))
    ctx_sh = authenticate_bearer_token(db, tok_sh, audit_session_factory=Session)

    # Active share exposes source_workspace_id when explicitly permitted
    s_ok = memory_service.get_shared_memory(db, "ma-1", "ws-b", auth_context=ctx_sh)
    assert s_ok["source_workspace_id"] == "ws-a"

    # Simulated expiration immediately blocks reads
    future_now = datetime.now(timezone.utc) + timedelta(hours=2)
    assert get_active_shared_index(db, "ws-b", now=future_now).memory_ids == set()
    assert len(list_incoming_shares(db, "ws-b", "u-b", active_only=True, now=future_now)) == 0
    assert len(list_outgoing_shares(db, "ws-a", "u-a")) == 1

    # Unauthorized revoke by destination user rejected
    with pytest.raises(ShareNotFoundError):
        revoke_share(db, share_exp.id, "u-b", audit_session_factory=Session)

    # Authorized revoke by source owner immediately blocks subsequent reads
    revoke_share(db, share_exp.id, "u-a", audit_session_factory=Session)
    with pytest.raises(MemoryNotFoundError):
        memory_service.get_shared_memory(db, "ma-1", "ws-b", auth_context=ctx_sh)
    with pytest.raises(ShareNotFoundError):
        memory_service.get_shared_subgraph(db, share_exp.id, "ws-b", auth_context=ctx_sh)

    # Source memory & destination memory & audit history preserved
    assert db.query(Memory).filter_by(id="ma-1").first() is not None
    assert db.query(Memory).filter_by(id="mb-local").first() is not None
    assert db.query(AuditLog).filter_by(action="share_created", entity_id=share_exp.id).first() is not None
    assert db.query(AuditLog).filter_by(action="share_revoked", entity_id=share_exp.id).first() is not None

    # Canonical export excludes sharing grant tables
    bundle = CanonicalExportEngine().export_all(db, workspace_id="ws-a")
    assert "workspace_shares" not in bundle
    assert "workspace_share_items" not in bundle
    assert "workspace_share_edges" not in bundle


def test_workspace_shares_migration_upgrade_downgrade_roundtrip(tmp_path, monkeypatch):
    db_file = tmp_path / "share_mig.db"
    db_url = f"sqlite:///{db_file}"
    monkeypatch.setenv("SMRITI_DATABASE_URL", db_url)
    import smriti.config as cfg_module
    monkeypatch.setattr(cfg_module.settings, "database_url", db_url)

    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))

    command.upgrade(cfg, "d4a8f1c3e9b2")
    eng = create_engine(db_url, connect_args={"check_same_thread": False})
    try:
        command.upgrade(cfg, "e9c2b5d8f1a4")
        tables_up = set(inspect(eng).get_table_names())
        assert {"workspace_shares", "workspace_share_items", "workspace_share_edges"}.issubset(tables_up)

        command.downgrade(cfg, "d4a8f1c3e9b2")
        tables_down = set(inspect(eng).get_table_names())
        assert "workspace_shares" not in tables_down
        assert "workspace_share_items" not in tables_down
        assert "workspace_share_edges" not in tables_down

        command.upgrade(cfg, "e9c2b5d8f1a4")
        assert {"workspace_shares", "workspace_share_items", "workspace_share_edges"}.issubset(set(inspect(eng).get_table_names()))
    finally:
        eng.dispose()
