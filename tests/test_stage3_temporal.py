"""Focused tests for SMRITI Stage 3, Task 3.2:
Temporal Memory, Freshness Assessment, Optional Validity Windows & Version Lookup.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

import smriti.api as api_module
from smriti.auth import authenticate_bearer_token, create_credential
from smriti.canonical_export import CanonicalExportEngine
from smriti.memory_service import InsufficientScopeError, MemoryNotFoundError, memory_service
from smriti.models import Base, Memory, MemoryVersion, Project, User, Workspace, get_db
from smriti.temporal import (
    MemoryTypeTemporalRule,
    TemporalPolicy,
    assess_freshness,
    temporal_decay_factor,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2027, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _mem(**kwargs):
    defaults = {
        "memory_type": "fact",
        "status": "active",
        "superseded_by_id": None,
        "last_confirmed_at": NOW,
        "updated_at": NOW,
        "created_at": NOW,
        "valid_from": None,
        "valid_until": None,
        "stale_after": None,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


@pytest.fixture
def temporal_db(tmp_path):
    db_file = tmp_path / "temporal.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = Session()
    try:
        db.add_all([User(id="u1", username="alice"), User(id="u2", username="bob")])
        db.flush()
        db.add_all([
            Workspace(id="ws-a1", user_id="u1", name="Alice WS1", is_default=True),
            Workspace(id="ws-a2", user_id="u1", name="Alice WS2", is_default=False),
            Workspace(id="ws-b1", user_id="u2", name="Bob WS1", is_default=True),
        ])
        db.flush()
        db.add_all([
            Project(id="p-a1", workspace_id="ws-a1", name="Proj A1"),
            Project(id="p-a2", workspace_id="ws-a1", name="Proj A2"),
        ])
        db.commit()
        yield db, Session, engine
    finally:
        db.close()
        engine.dispose()


# --- 1. Freshness Classifications & Validity Boundaries ---

def test_all_freshness_classifications_and_boundaries():
    # fresh
    f = assess_freshness(_mem(last_confirmed_at=NOW - timedelta(days=5)), now=NOW)
    assert f.state == "fresh" and f.is_stale is False and 0.9 < f.decay_factor <= 1.0

    # aging (fact: aging_days=90, stale_days=180)
    a = assess_freshness(_mem(last_confirmed_at=NOW - timedelta(days=100)), now=NOW)
    assert a.state == "aging" and a.is_stale is False

    # stale by age
    s_age = assess_freshness(_mem(last_confirmed_at=NOW - timedelta(days=200)), now=NOW)
    assert s_age.state == "stale" and s_age.is_stale is True

    # stale by explicit stale_after boundary (== now)
    s_after = assess_freshness(_mem(last_confirmed_at=NOW - timedelta(days=1), stale_after=NOW), now=NOW)
    assert s_after.state == "stale" and s_after.is_stale is True

    # expired_validity boundary (valid_until == now)
    exp = assess_freshness(_mem(valid_until=NOW), now=NOW)
    assert exp.state == "expired_validity" and exp.is_stale is True

    # valid_until in future is NOT expired
    not_exp = assess_freshness(_mem(valid_until=NOW + timedelta(seconds=1)), now=NOW)
    assert not_exp.state == "fresh" and not_exp.is_stale is False

    # superseded by status or superseded_by_id
    sup1 = assess_freshness(_mem(status="superseded"), now=NOW)
    sup2 = assess_freshness(_mem(status="active", superseded_by_id="mem-new"), now=NOW)
    assert sup1.state == "superseded" and sup1.is_stale is False
    assert sup2.state == "superseded" and sup2.is_stale is False

    # unconfirmed: missing all timestamps or unconfirmed review_required
    unc1 = assess_freshness(_mem(last_confirmed_at=None, updated_at=None, created_at=None), now=NOW)
    unc2 = assess_freshness(_mem(last_confirmed_at=None, status="review_required"), now=NOW)
    assert unc1.state == "unconfirmed" and unc1.age_days is None and unc1.decay_factor > 0.0
    assert unc2.state == "unconfirmed" and unc2.decay_factor > 0.0


# --- 2. Decay Math, Long-Lived Floor & Custom Policies ---

def test_decay_calculations_floors_and_custom_policy():
    # Long-lived types retain >= 0.95 weight even after 50 years
    very_old = NOW - timedelta(days=365 * 50)
    for mtype in ("constraint", "decision", "architecture"):
        factor = temporal_decay_factor(_mem(memory_type=mtype, last_confirmed_at=very_old), now=NOW)
        assert 0.95 <= factor <= 1.0

    # Fast-decaying type decays faster than moderate and never reaches 0
    sixty_days_ago = NOW - timedelta(days=60)
    fast_f = temporal_decay_factor(_mem(memory_type="status_change", last_confirmed_at=sixty_days_ago), now=NOW)
    mod_f = temporal_decay_factor(_mem(memory_type="fact", last_confirmed_at=sixty_days_ago), now=NOW)
    dec_f = temporal_decay_factor(_mem(memory_type="decision", last_confirmed_at=sixty_days_ago), now=NOW)
    assert 0.0 < fast_f < mod_f < dec_f <= 1.0

    # Half-life exact check: fact half_life=180 days, floor=0.75 -> max(0.75, 0.5) = 0.75
    at_half = temporal_decay_factor(_mem(memory_type="fact", last_confirmed_at=NOW - timedelta(days=180)), now=NOW)
    assert at_half == pytest.approx(0.75)

    # Custom policy override
    custom = TemporalPolicy(
        rules={"fact": MemoryTypeTemporalRule(half_life_days=10.0, min_decay_floor=0.5, aging_days=5.0, stale_days=15.0)}
    )
    res = assess_freshness(_mem(memory_type="fact", last_confirmed_at=NOW - timedelta(days=10)), now=NOW, policy=custom)
    assert res.decay_factor == pytest.approx(0.5)
    assert res.state == "aging"


# --- 3. Timezone Normalization, Fallback Order & No Auto-Deletion ---

def test_utc_normalization_fallback_order_and_no_auto_delete(temporal_db):
    db, _, _ = temporal_db
    # Naive datetime treated as UTC
    naive_old = datetime(2026, 12, 22, 12, 0, 0)  # 10 days before NOW
    r_naive = assess_freshness(_mem(last_confirmed_at=naive_old), now=NOW)
    assert r_naive.age_days == pytest.approx(10.0)
    assert r_naive.last_confirmed_at.tzinfo == timezone.utc

    # Non-UTC aware datetime (+05:30) converted properly
    ist = timezone(timedelta(hours=5, minutes=30))
    ist_ts = (NOW - timedelta(days=2)).astimezone(ist)
    r_ist = assess_freshness(_mem(last_confirmed_at=ist_ts), now=NOW)
    assert r_ist.age_days == pytest.approx(2.0)

    # Future timestamp clamped to 0 age / 1.0 decay
    r_fut = assess_freshness(_mem(last_confirmed_at=NOW + timedelta(days=5)), now=NOW)
    assert r_fut.age_days == 0.0 and r_fut.decay_factor == 1.0

    # Fallback order: last_confirmed_at -> updated_at -> created_at
    r_upd = assess_freshness(_mem(last_confirmed_at=None, updated_at=NOW - timedelta(days=12), created_at=NOW - timedelta(days=100)), now=NOW)
    assert r_upd.age_days == pytest.approx(12.0)
    r_crt = assess_freshness(_mem(last_confirmed_at=None, updated_at=None, created_at=NOW - timedelta(days=100)), now=NOW)
    assert r_crt.age_days == pytest.approx(100.0) and r_crt.state == "aging"

    # Database row is never deleted even when expired & very old
    old_mem = Memory(
        id="m-ancient",
        workspace_id="ws-a1",
        project_id="p-a1",
        memory_type="task",
        statement="Ancient expired task",
        last_confirmed_at=NOW - timedelta(days=3650),
        valid_until=NOW - timedelta(days=100),
    )
    db.add(old_mem)
    db.commit()
    res = assess_freshness(old_mem, now=NOW)
    assert res.state == "expired_validity" and res.is_stale is True
    assert db.query(Memory).filter_by(id="m-ancient").first() is not None


# --- 4. Historical Version Lookup Authorization & Ordering ---

def test_memory_service_get_memory_versions_auth_and_ordering(temporal_db):
    db, Session, _ = temporal_db
    m1 = Memory(id="m-v1", workspace_id="ws-a1", project_id="p-a1", memory_type="decision", statement="v3")
    m2 = Memory(id="m-v-none", workspace_id="ws-a1", project_id="p-a2", memory_type="fact", statement="no history")
    db.add_all([m1, m2])
    db.flush()
    # Insert out of order to verify deterministic sorting
    t0 = NOW - timedelta(days=3)
    db.add_all([
        MemoryVersion(id="mv-3", memory_id="m-v1", version_number=3.0, statement="v3", status="active", created_at=t0 + timedelta(days=2)),
        MemoryVersion(id="mv-1", memory_id="m-v1", version_number=1.0, statement="v1", status="active", created_at=t0),
        MemoryVersion(id="mv-2", memory_id="m-v1", version_number=2.0, statement="v2", status="active", created_at=t0 + timedelta(days=1)),
    ])
    db.commit()

    _, tok_a_all = create_credential(db, user_id="u1", label="alice-all", scopes=("read",))
    _, tok_a_p1 = create_credential(db, user_id="u1", label="alice-p1", scopes=("read",), allowed_workspace_ids=("ws-a1",), allowed_project_ids=("p-a1",))
    _, tok_b = create_credential(db, user_id="u2", label="bob", scopes=("read",))
    _, tok_w = create_credential(db, user_id="u1", label="write-only", scopes=("write",))

    ctx_a_all = authenticate_bearer_token(db, tok_a_all, audit_session_factory=Session)
    ctx_a_p1 = authenticate_bearer_token(db, tok_a_p1, audit_session_factory=Session)
    ctx_b = authenticate_bearer_token(db, tok_b, audit_session_factory=Session)
    ctx_w = authenticate_bearer_token(db, tok_w, audit_session_factory=Session)

    # Owner access returns ordered versions
    versions = memory_service.get_memory_versions(db, "m-v1", "ws-a1", auth_context=ctx_a_all)
    assert [v.version_number for v in versions] == [1.0, 2.0, 3.0]

    # Memory with no historical versions returns empty list
    assert memory_service.get_memory_versions(db, "m-v-none", "ws-a1", auth_context=ctx_a_all) == []

    # Project-restricted credential allowed on p-a1, denied on p-a2
    assert len(memory_service.get_memory_versions(db, "m-v1", "ws-a1", auth_context=ctx_a_p1)) == 3
    with pytest.raises(MemoryNotFoundError):
        memory_service.get_memory_versions(db, "m-v-none", "ws-a1", auth_context=ctx_a_p1)

    # Different user, wrong workspace, missing ID -> uniform MemoryNotFoundError
    with pytest.raises(MemoryNotFoundError):
        memory_service.get_memory_versions(db, "m-v1", "ws-a1", auth_context=ctx_b)
    with pytest.raises(MemoryNotFoundError):
        memory_service.get_memory_versions(db, "m-v1", "ws-a2", auth_context=ctx_a_all)
    with pytest.raises(MemoryNotFoundError):
        memory_service.get_memory_versions(db, "does-not-exist", "ws-a1", auth_context=ctx_a_all)

    # Write-only credential rejected with InsufficientScopeError
    with pytest.raises(InsufficientScopeError):
        memory_service.get_memory_versions(db, "m-v1", "ws-a1", auth_context=ctx_w)


# --- 5. Canonical Export/Import Round-Trip & Legacy Bundle Compatibility ---

def test_canonical_export_import_validity_roundtrip_and_legacy_compat(temporal_db, tmp_path):
    db, _, _ = temporal_db
    vf = NOW - timedelta(days=10)
    vu = NOW + timedelta(days=30)
    sa = NOW + timedelta(days=15)
    db.add(Memory(
        id="m-valid",
        workspace_id="ws-a1",
        project_id="p-a1",
        memory_type="fact",
        statement="Bounded validity fact",
        valid_from=vf,
        valid_until=vu,
        stale_after=sa,
    ))
    db.commit()

    bundle = CanonicalExportEngine().export_all(db, workspace_id="ws-a1")
    exported_mem = [m for m in bundle["memories"] if m["id"] == "m-valid"][0]
    assert exported_mem["valid_from"] == vf.isoformat()
    assert exported_mem["valid_until"] == vu.isoformat()
    assert exported_mem["stale_after"] == sa.isoformat()
    assert "api_credentials" not in bundle

    # Import into fresh DB preserves UTC validity fields
    fresh_engine = create_engine(f"sqlite:///{tmp_path / 'fresh.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=fresh_engine)
    FreshSession = sessionmaker(bind=fresh_engine)
    with FreshSession() as fresh_db:
        CanonicalExportEngine().import_all(fresh_db, bundle)
        imported = fresh_db.query(Memory).filter_by(id="m-valid").first()
        assert imported.valid_from.replace(tzinfo=timezone.utc) == vf
        assert imported.valid_until.replace(tzinfo=timezone.utc) == vu
        assert imported.stale_after.replace(tzinfo=timezone.utc) == sa

        # Legacy bundle omitting valid_from/valid_until/stale_after leaves them NULL
        legacy_bundle = {
            "manifest": {"version": "1.1.0"},
            "users": [],
            "workspaces": [],
            "projects": [],
            "memories": [{
                "id": "m-legacy-no-validity",
                "workspace_id": "ws-a1",
                "memory_type": "fact",
                "statement": "Legacy memory without validity fields",
                "status": "active",
            }],
        }
        CanonicalExportEngine().import_all(fresh_db, legacy_bundle)
        legacy_mem = fresh_db.query(Memory).filter_by(id="m-legacy-no-validity").first()
        assert legacy_mem.valid_from is None
        assert legacy_mem.valid_until is None
        assert legacy_mem.stale_after is None
    fresh_engine.dispose()


# --- 6. Dashboard Statistics: pending_reviews vs stale_memories ---

def test_dashboard_stats_separates_pending_reviews_and_stale_memories(temporal_db):
    db, Session, _ = temporal_db
    now_real = datetime.now(timezone.utc)
    db.add_all([
        # Fresh active (NOT stale, NOT review)
        Memory(id="d-fresh", workspace_id="ws-a1", memory_type="fact", statement="fresh", status="active", last_confirmed_at=now_real),
        # Pending review but fresh (review=1, stale=0)
        Memory(id="d-rev", workspace_id="ws-a1", memory_type="fact", statement="review me", status="review_required", last_confirmed_at=now_real),
        # Stale by age AND stale_after (must only count ONCE!)
        Memory(id="d-stale-both", workspace_id="ws-a1", memory_type="fact", statement="old", status="active", last_confirmed_at=now_real - timedelta(days=300), stale_after=now_real - timedelta(days=10)),
        # Expired validity window (counts as stale)
        Memory(id="d-exp", workspace_id="ws-a1", memory_type="fact", statement="expired", status="active", last_confirmed_at=now_real, valid_until=now_real - timedelta(days=1)),
        # Superseded & forgotten (must NOT count as stale)
        Memory(id="d-sup", workspace_id="ws-a1", memory_type="fact", statement="sup", status="superseded", valid_until=now_real - timedelta(days=5)),
        Memory(id="d-fgt", workspace_id="ws-a1", memory_type="fact", statement="fgt", status="forgotten", valid_until=now_real - timedelta(days=5)),
        # Other workspace stale memory (must NOT leak into ws-a1 count)
        Memory(id="d-other", workspace_id="ws-a2", memory_type="fact", statement="other", status="active", valid_until=now_real - timedelta(days=1)),
    ])
    db.commit()

    def _override_db():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    api_module.app.dependency_overrides[get_db] = _override_db
    try:
        client = TestClient(api_module.app)
        res = client.get("/api/v1/dashboard/stats?workspace_id=ws-a1")
        assert res.status_code == 200
        stats = res.json()
        assert stats["pending_reviews"] == 1
        assert stats["stale_memories"] == 2  # d-stale-both + d-exp only
        assert stats["total_memories"] == 5
    finally:
        api_module.app.dependency_overrides.clear()


# --- 7. Isolated SQLite Alembic Migration Round-Trip ---

def test_temporal_validity_migration_upgrade_downgrade_roundtrip(tmp_path, monkeypatch):
    db_file = tmp_path / "temporal_mig.db"
    db_url = f"sqlite:///{db_file}"
    monkeypatch.setenv("SMRITI_DATABASE_URL", db_url)
    import smriti.config as cfg_module
    monkeypatch.setattr(cfg_module.settings, "database_url", db_url)

    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))

    command.upgrade(cfg, "b7e1d4a9c2f0")
    eng = create_engine(db_url, connect_args={"check_same_thread": False})
    try:
        with eng.begin() as conn:
            conn.execute(text("INSERT INTO users (id, username) VALUES ('u1', 'user1')"))
            conn.execute(text("INSERT INTO workspaces (id, user_id, name, is_default) VALUES ('ws1', 'u1', 'WS1', 1)"))
            conn.execute(text(
                "INSERT INTO memories (id, workspace_id, memory_type, statement, details, status, confidence, extraction_method, version) "
                "VALUES ('m-pre', 'ws1', 'fact', 'Pre-migration memory', '{}', 'active', 1.0, 'rule_heuristic', 1.0)"
            ))

        command.upgrade(cfg, "d4a8f1c3e9b2")
        cols_up = {c["name"] for c in inspect(eng).get_columns("memories")}
        assert {"valid_from", "valid_until", "stale_after"}.issubset(cols_up)
        with eng.connect() as conn:
            row = conn.execute(text("SELECT valid_from, valid_until, stale_after FROM memories WHERE id='m-pre'")).first()
            assert row == (None, None, None)

        command.downgrade(cfg, "b7e1d4a9c2f0")
        cols_down = {c["name"] for c in inspect(eng).get_columns("memories")}
        assert "valid_from" not in cols_down
        assert "valid_until" not in cols_down
        assert "stale_after" not in cols_down

        command.upgrade(cfg, "d4a8f1c3e9b2")
        cols_reup = {c["name"] for c in inspect(eng).get_columns("memories")}
        assert {"valid_from", "valid_until", "stale_after"}.issubset(cols_reup)
    finally:
        eng.dispose()
