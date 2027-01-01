from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

import smriti.actions_app as actions_module
from smriti.auth import (
    AuthenticationError,
    AuthorizationError,
    CredentialNotFoundError,
    CredentialValidationError,
    TOKEN_REGEX,
    authenticate_bearer_token,
    create_credential,
    failure_audit_limiter,
    hash_credential_secret,
    revoke_credential,
)
from smriti.canonical_export import CanonicalExportEngine
from smriti.memory_service import (
    InsufficientScopeError,
    ProjectNotFoundError,
    WorkspaceNotFoundError,
    memory_service,
)
from smriti.models import (
    ApiCredential,
    AuditLog,
    Base,
    Memory,
    Project,
    User,
    Workspace,
)
import smriti.vector_store as vs_module

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def auth_db(tmp_path, monkeypatch):
    failure_audit_limiter.reset()
    db_file = tmp_path / "auth_test.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()

    u1 = User(id="u1", username="alice")
    u2 = User(id="u2", username="bob")
    ws_a1 = Workspace(id="ws-a1", user_id="u1", name="Alice One")
    ws_a2 = Workspace(id="ws-a2", user_id="u1", name="Alice Two")
    ws_b1 = Workspace(id="ws-b1", user_id="u2", name="Bob One")
    p_a1 = Project(id="p-a1", workspace_id="ws-a1", name="Proj A1")
    p_a1_other = Project(id="p-a1-other", workspace_id="ws-a1", name="Proj A1 Other")
    p_a2 = Project(id="p-a2", workspace_id="ws-a2", name="Proj A2")
    p_b1 = Project(id="p-b1", workspace_id="ws-b1", name="Proj B1")

    m_a1 = Memory(id="m-a1", workspace_id="ws-a1", project_id="p-a1", memory_type="decision", statement="TopSecretAlphaDecision", status="active")
    m_a1_other = Memory(id="m-a1-other", workspace_id="ws-a1", project_id="p-a1-other", memory_type="fact", statement="OtherProjectAlphaNote", status="active")
    m_a2 = Memory(id="m-a2", workspace_id="ws-a2", project_id="p-a2", memory_type="decision", statement="SecondWorkspaceAlphaSecret", status="active")
    m_b1 = Memory(id="m-b1", workspace_id="ws-b1", project_id="p-b1", memory_type="decision", statement="BobPrivateSecret", status="active")

    db.add_all([u1, u2, ws_a1, ws_a2, ws_b1, p_a1, p_a1_other, p_a2, p_b1, m_a1, m_a1_other, m_a2, m_b1])
    db.commit()

    def override_get_db():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    monkeypatch.setattr(actions_module, "SessionLocal", Session)
    monkeypatch.setattr(actions_module, "_request_cache_lock", lambda: nullcontext())
    monkeypatch.setattr(actions_module, "refresh_caches_if_needed", lambda _db: None)
    monkeypatch.setattr(vs_module.vector_store, "search", lambda *args, **kwargs: [])
    actions_module.app.dependency_overrides[actions_module.get_db] = override_get_db

    yield db, Session, engine
    actions_module.app.dependency_overrides.clear()
    failure_audit_limiter.reset()
    db.close()
    engine.dispose()


def test_credential_generation_hashing_and_lifecycle(auth_db):
    db, Session, _ = auth_db

    cred, plaintext = create_credential(db, user_id="u1", label="agent-one", scopes=["read"])
    assert TOKEN_REGEX.match(plaintext)
    assert plaintext != cred.secret_hash
    _, secret = plaintext.split(".", 1)
    assert cred.secret_hash == hash_credential_secret(secret)
    assert cred.secret_hash == hashlib.sha256(secret.encode("utf-8")).hexdigest()
    assert cred.key_prefix == plaintext.split(".", 1)[0]
    assert cred.revoked_at is None
    assert cred.last_used_at is None

    # Multiple credentials per user allowed
    cred2, plaintext2 = create_credential(
        db,
        user_id="u1",
        label="agent-two",
        scopes=["read", "write"],
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    assert cred2.id != cred.id
    assert plaintext2 != plaintext

    # Successful authentication returns accurate AuthContext
    ctx = authenticate_bearer_token(db, plaintext, required_scope="read", audit_session_factory=Session)
    assert ctx.user_id == "u1"
    assert ctx.credential_id == cred.id
    assert ctx.has_scope("read") and not ctx.has_scope("write")
    assert ctx.is_legacy_env is False

    # Missing required scope fails closed
    with pytest.raises(AuthorizationError):
        authenticate_bearer_token(db, plaintext, required_scope="write", audit_session_factory=Session)

    # Malformed token, unknown prefix, and incorrect secret all fail closed
    for bad in ("not-a-token", "smk_short.abc", f"{cred.key_prefix}." + "A" * 43, "smk_000000000000." + "B" * 43):
        with pytest.raises(AuthenticationError):
            authenticate_bearer_token(db, bad, audit_session_factory=Session)

    # Cross-user revocation rejected uniformly
    with pytest.raises(CredentialNotFoundError):
        revoke_credential(db, cred.id, actor_user_id="u2")

    # Owner revocation takes effect immediately
    revoke_credential(db, cred.id, actor_user_id="u1")
    with pytest.raises(AuthenticationError, match="revoked"):
        authenticate_bearer_token(db, plaintext, audit_session_factory=Session)

    # Second credential still works independently
    ctx2 = authenticate_bearer_token(db, plaintext2, required_scope="write", audit_session_factory=Session)
    assert ctx2.credential_id == cred2.id

    # Expired credential fails immediately
    exp_cred, exp_token = create_credential(
        db,
        user_id="u1",
        label="expiring",
        scopes=["read"],
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
    )
    exp_cred.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    db.commit()
    with pytest.raises(AuthenticationError, match="expired"):
        authenticate_bearer_token(db, exp_token, audit_session_factory=Session)

    # Audit events present with zero plaintext secrets
    audits = db.query(AuditLog).all()
    actions = {a.action for a in audits}
    assert {"credential_created", "credential_revoked", "auth_failed", "authz_denied"}.issubset(actions)
    serialized = json.dumps([a.details for a in audits])
    assert plaintext not in serialized
    assert plaintext2 not in serialized
    assert exp_token not in serialized
    assert secret not in serialized


def test_credential_creation_rejects_invalid_and_cross_user_scopes(auth_db):
    db, _, _ = auth_db

    with pytest.raises(CredentialValidationError):
        create_credential(db, user_id="u1", label="bad-ws", allowed_workspace_ids=["ws-b1"])
    with pytest.raises(CredentialValidationError):
        create_credential(db, user_id="u1", label="bad-proj", allowed_project_ids=["p-b1"])
    with pytest.raises(CredentialValidationError):
        create_credential(db, user_id="u1", label="mismatch-ws-proj", allowed_workspace_ids=["ws-a1"], allowed_project_ids=["p-a2"])
    with pytest.raises(CredentialValidationError):
        create_credential(db, user_id="u1", label="wildcard", scopes=["*"])
    with pytest.raises(CredentialValidationError):
        create_credential(db, user_id="u1", label="naive-exp", expires_at=datetime(2030, 1, 1))
    with pytest.raises(CredentialValidationError):
        create_credential(db, user_id="u1", label="past-exp", expires_at=datetime.now(timezone.utc) - timedelta(minutes=1))
    with pytest.raises(CredentialValidationError):
        create_credential(db, user_id="u1", label="   ")
    with pytest.raises(CredentialValidationError):
        create_credential(db, user_id="ghost", label="valid")


def test_critical_same_user_workspace_restricted_credential(auth_db, monkeypatch):
    """Same user owns ws-a1 and ws-a2; credential restricted to ws-a1 MUST NOT access ws-a2."""
    db, Session, _ = auth_db
    monkeypatch.delenv("SMRITI_ACTIONS_API_KEY", raising=False)
    monkeypatch.delenv("SMRITI_ACTIONS_USER_ID", raising=False)
    monkeypatch.setattr(actions_module.settings, "actions_api_key", None)
    monkeypatch.setattr(actions_module.settings, "actions_user_id", None)

    _, token_ws1_only = create_credential(
        db,
        user_id="u1",
        label="ws-a1-only",
        scopes=["read"],
        allowed_workspace_ids=["ws-a1"],
    )
    headers = {"Authorization": f"Bearer {token_ws1_only}"}
    client = TestClient(actions_module.app)

    # list_workspaces shows ONLY ws-a1 (not ws-a2, not ws-b1)
    ws_res = client.get("/actions/workspaces", headers=headers)
    assert ws_res.status_code == 200
    assert [w["id"] for w in ws_res.json()] == ["ws-a1"]

    # ws-a1 succeeds
    assert client.get("/actions/projects?workspace_id=ws-a1", headers=headers).status_code == 200
    s_ok = client.get("/actions/search?query=TopSecretAlphaDecision&workspace_id=ws-a1", headers=headers)
    assert s_ok.status_code == 200 and {h["id"] for h in s_ok.json()} == {"m-a1"}

    # Supplying valid owned ws-a2 ID MUST be denied with uniform 404 on every endpoint
    assert client.get("/actions/projects?workspace_id=ws-a2", headers=headers).status_code == 404
    assert client.get("/actions/search?query=SecondWorkspaceAlphaSecret&workspace_id=ws-a2", headers=headers).status_code == 404
    assert client.get("/actions/context?query=SecondWorkspaceAlphaSecret&workspace_id=ws-a2", headers=headers).status_code == 404

    # Cross-user ws-b1 also returns uniform 404
    assert client.get("/actions/projects?workspace_id=ws-b1", headers=headers).status_code == 404

    # MemoryService itself enforces restriction even if caller passes user_id="u1"
    ctx = authenticate_bearer_token(db, token_ws1_only, required_scope="read", audit_session_factory=Session)
    with pytest.raises(WorkspaceNotFoundError):
        memory_service.search_memories(db, user_id="u1", workspace_id="ws-a2", query="Second", auth_context=ctx)


def test_project_restricted_credential_and_scope_enforcement(auth_db):
    db, Session, _ = auth_db
    _, proj_token = create_credential(
        db,
        user_id="u1",
        label="p-a1-only",
        scopes=["read"],
        allowed_workspace_ids=["ws-a1"],
        allowed_project_ids=["p-a1"],
    )
    ctx = authenticate_bearer_token(db, proj_token, required_scope="read", audit_session_factory=Session)

    assert [p.id for p in memory_service.list_projects(db, "ws-a1", auth_context=ctx)] == ["p-a1"]

    with pytest.raises(ProjectNotFoundError):
        memory_service.search_memories(db, None, "ws-a1", "Alpha", project_id="p-a1-other", auth_context=ctx)

    # Search without project_id still filters out p-a1-other hits
    hits = memory_service.search_memories(db, None, "ws-a1", "Alpha", auth_context=ctx)
    assert "m-a1" in {h.id for h in hits}
    assert "m-a1-other" not in {h.id for h in hits}

    # Context without project_id is rejected for project-restricted credentials
    with pytest.raises(ProjectNotFoundError):
        memory_service.build_context_package(db, None, "ws-a1", "Alpha", auth_context=ctx)

    # Write-only credential fails read operations in MemoryService and Actions
    _, write_token = create_credential(db, user_id="u1", label="write-only", scopes=["write"])
    write_ctx = authenticate_bearer_token(db, write_token, audit_session_factory=Session)
    with pytest.raises(InsufficientScopeError):
        memory_service.list_workspaces(db, auth_context=write_ctx)

    client = TestClient(actions_module.app)
    res_403 = client.get("/actions/workspaces", headers={"Authorization": f"Bearer {write_token}"})
    assert res_403.status_code == 403


def test_invalid_db_credential_never_falls_back_to_legacy_env(auth_db, monkeypatch):
    db, _, _ = auth_db
    monkeypatch.setenv("SMRITI_ACTIONS_API_KEY", "legacy-super-key-999")
    monkeypatch.setenv("SMRITI_ACTIONS_USER_ID", "u1")
    monkeypatch.setattr(actions_module.settings, "actions_api_key", "legacy-super-key-999")
    monkeypatch.setattr(actions_module.settings, "actions_user_id", "u1")

    client = TestClient(actions_module.app)

    # Valid legacy env token works when explicitly configured
    ok_legacy = client.get("/actions/workspaces", headers={"Authorization": "Bearer legacy-super-key-999"})
    assert ok_legacy.status_code == 200
    assert {w["id"] for w in ok_legacy.json()} == {"ws-a1", "ws-a2"}

    # Revoked DB credential MUST return 401 and NEVER fall back to legacy env auth
    cred, revoked_token = create_credential(db, user_id="u1", label="revoked-db-key", scopes=["read"])
    revoke_credential(db, cred.id, actor_user_id="u1")

    for bad_db_token in (
        revoked_token,
        "smk_000000000000." + "Z" * 43,
        "smk_malformed",
    ):
        res = client.get("/actions/workspaces", headers={"Authorization": f"Bearer {bad_db_token}"})
        assert res.status_code == 401
        assert "Bearer" in res.headers.get("WWW-Authenticate", "")


def test_read_access_is_db_readonly_by_default_and_opt_in_audited(auth_db, monkeypatch, caplog):
    db, _, _ = auth_db
    monkeypatch.delenv("SMRITI_AUDIT_READ_ACCESS", raising=False)
    monkeypatch.setattr(actions_module.settings, "audit_read_access", False)

    cred, token = create_credential(db, user_id="u1", label="audit-reader", scopes=["read"])
    headers = {"Authorization": f"Bearer {token}"}
    client = TestClient(actions_module.app)

    audits_before = db.query(AuditLog).count()
    with caplog.at_level(logging.INFO, logger="smriti.auth"):
        res = client.get("/actions/search?query=TopSecretAlphaDecision&workspace_id=ws-a1", headers=headers)
    assert res.status_code == 200
    db.expire_all()
    assert db.query(AuditLog).count() == audits_before
    assert db.query(ApiCredential).filter_by(id=cred.id).one().last_used_at is None
    assert "smriti.read_access" in caplog.text
    assert token not in caplog.text
    assert "TopSecretAlphaDecision" not in caplog.text

    # Opt-in DB read auditing via SMRITI_AUDIT_READ_ACCESS=true
    monkeypatch.setenv("SMRITI_AUDIT_READ_ACCESS", "true")
    res2 = client.get("/actions/search?query=TopSecretAlphaDecision&workspace_id=ws-a1", headers=headers)
    assert res2.status_code == 200
    db.expire_all()
    read_audits = db.query(AuditLog).filter_by(action="read_access").all()
    assert len(read_audits) == 1
    assert read_audits[0].actor_user_id == "u1"
    assert read_audits[0].credential_id == cred.id
    details_json = json.dumps(read_audits[0].details)
    assert token not in details_json
    assert "TopSecretAlphaDecision" not in details_json


def test_failure_audit_rate_limiting_and_transaction_isolation(auth_db):
    db, Session, _ = auth_db
    failure_audit_limiter.reset()

    # Start an unrelated caller transaction before failed auth
    db.add(Memory(id="m-inflight", workspace_id="ws-a1", project_id="p-a1", memory_type="fact", statement="InFlight"))
    for _ in range(20):
        with pytest.raises(AuthenticationError):
            authenticate_bearer_token(db, "smk_ffffffffffff." + "A" * 43, audit_session_factory=Session, source_label="flood-test")

    # Caller's uncommitted row must still be safely committable
    db.commit()
    assert db.query(Memory).filter_by(id="m-inflight").first() is not None

    # Rate limiter caps repeated failure audit rows at 10 per window
    flood_audits = db.query(AuditLog).filter_by(action="auth_failed", entity_id="smk_ffffffffffff").all()
    assert len(flood_audits) == 10


def test_audit_failure_never_grants_access(auth_db):
    db, _, _ = auth_db

    def broken_session_factory():
        raise RuntimeError("audit storage unavailable")

    with pytest.raises(AuthenticationError):
        authenticate_bearer_token(db, "smk_deadbeef1234." + "A" * 43, audit_session_factory=broken_session_factory)


def test_canonical_export_excludes_api_credentials(auth_db):
    db, _, _ = auth_db
    cred, plaintext = create_credential(db, user_id="u1", label="no-export", scopes=["read"])
    bundle = CanonicalExportEngine().export_all(db)
    blob = json.dumps(bundle)
    assert "api_credentials" not in bundle
    assert cred.secret_hash not in blob
    assert plaintext not in blob


def test_auth_audit_migration_upgrade_downgrade_roundtrip(tmp_path, monkeypatch):
    db_file = tmp_path / "auth_mig_test.db"
    db_url = f"sqlite:///{db_file}"
    monkeypatch.setenv("SMRITI_DATABASE_URL", db_url)
    import smriti.config as cfg_module
    monkeypatch.setattr(cfg_module.settings, "database_url", db_url)

    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))

    command.upgrade(cfg, "9f4c2e1b7a3d")
    eng = create_engine(db_url, connect_args={"check_same_thread": False})
    try:
        with eng.begin() as conn:
            conn.execute(text("INSERT INTO users (id, username) VALUES ('u1', 'user1')"))
            conn.execute(text("INSERT INTO workspaces (id, user_id, name, is_default) VALUES ('ws1', 'u1', 'WS1', 1)"))
            conn.execute(text("INSERT INTO audit_logs (id, entity_type, entity_id, action) VALUES ('al-old', 'memory', 'm1', 'resolve_conflict')"))

        command.upgrade(cfg, "head")
        insp = inspect(eng)
        assert insp.has_table("api_credentials")
        audit_cols = {c["name"] for c in insp.get_columns("audit_logs")}
        assert {"actor_user_id", "credential_id"}.issubset(audit_cols)
        with eng.connect() as conn:
            assert conn.execute(text("SELECT COUNT(*) FROM audit_logs WHERE id = 'al-old'")).scalar() == 1

        command.downgrade(cfg, "9f4c2e1b7a3d")
        insp_down = inspect(eng)
        assert not insp_down.has_table("api_credentials")
        audit_cols_down = {c["name"] for c in insp_down.get_columns("audit_logs")}
        assert "actor_user_id" not in audit_cols_down
        assert "credential_id" not in audit_cols_down
        with eng.connect() as conn:
            assert conn.execute(text("SELECT COUNT(*) FROM audit_logs WHERE id = 'al-old'")).scalar() == 1
            assert conn.execute(text("SELECT COUNT(*) FROM users WHERE id = 'u1'")).scalar() == 1
    finally:
        eng.dispose()
