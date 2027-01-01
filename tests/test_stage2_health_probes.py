"""Focused tests for SMRITI Stage 2 Task 2.6 health probes on actions_app."""

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

import smriti.actions_app as actions_module
from smriti.models import Base, User, get_db


def _make_client_for_engine(engine, monkeypatch):
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    monkeypatch.setattr(actions_module, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(actions_module, "engine", engine)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    actions_module.app.dependency_overrides[get_db] = _override_get_db
    return TestClient(actions_module.app), TestingSessionLocal


def test_health_live_unauthenticated_and_no_db_dependency(monkeypatch):
    def _fail_db():
        raise AssertionError("Liveness probe must not open a database session")

    actions_module.app.dependency_overrides[get_db] = _fail_db
    try:
        client = TestClient(actions_module.app)
        res = client.get("/health/live")
        assert res.status_code == 200
        assert res.json() == {"status": "alive"}
    finally:
        actions_module.app.dependency_overrides.clear()


def test_health_ready_returns_200_with_full_task25_schema(tmp_path, monkeypatch):
    db_path = tmp_path / "ready_ok.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    client, _ = _make_client_for_engine(engine, monkeypatch)
    try:
        res = client.get("/health/ready")
        assert res.status_code == 200
        assert res.json() == {"status": "ready"}
    finally:
        actions_module.app.dependency_overrides.clear()
        engine.dispose()


def test_health_ready_returns_503_when_schema_missing(tmp_path, monkeypatch):
    db_path = tmp_path / "ready_empty.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    client, _ = _make_client_for_engine(engine, monkeypatch)
    try:
        res = client.get("/health/ready")
        assert res.status_code == 503
        body = res.json()
        assert body == {"status": "not_ready", "reason": "schema_not_initialized"}
        assert "users" not in str(body)
        assert "api_credentials" not in str(body)
    finally:
        actions_module.app.dependency_overrides.clear()
        engine.dispose()


def test_health_ready_returns_503_when_only_api_credentials_missing(tmp_path, monkeypatch):
    db_path = tmp_path / "ready_no_creds_table.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    # Create all tables except api_credentials to verify Task 2.5 table requirement
    tables_without_creds = [
        t for name, t in Base.metadata.tables.items() if name != "api_credentials"
    ]
    Base.metadata.create_all(bind=engine, tables=tables_without_creds)
    client, _ = _make_client_for_engine(engine, monkeypatch)
    try:
        res = client.get("/health/ready")
        assert res.status_code == 503
        assert res.json() == {"status": "not_ready", "reason": "schema_not_initialized"}
    finally:
        actions_module.app.dependency_overrides.clear()
        engine.dispose()


def test_health_ready_returns_sanitized_503_when_db_unavailable():
    secret_dsn = "postgresql://user:supersecretpassword@db.internal:5432/smriti"

    class BrokenSession:
        def execute(self, *args, **kwargs):
            raise OperationalError("SELECT 1", {}, Exception(f"connection failed: {secret_dsn}"))

    def _broken_db():
        yield BrokenSession()

    actions_module.app.dependency_overrides[get_db] = _broken_db
    try:
        client = TestClient(actions_module.app)
        res = client.get("/health/ready")
        assert res.status_code == 503
        assert res.json() == {"status": "not_ready", "reason": "database_unavailable"}
        raw = res.text
        assert "supersecretpassword" not in raw
        assert "db.internal" not in raw
        assert "SELECT 1" not in raw
        assert "Traceback" not in raw
    finally:
        actions_module.app.dependency_overrides.clear()


def test_health_probes_excluded_from_openapi_and_actions_still_require_auth(tmp_path, monkeypatch):
    db_path = tmp_path / "ready_auth.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    client, Session = _make_client_for_engine(engine, monkeypatch)
    with Session() as db:
        db.add(User(id="u1", username="alice"))
        db.commit()

    monkeypatch.setenv("SMRITI_ACTIONS_API_KEY", "test-health-openapi-key")
    monkeypatch.setenv("SMRITI_ACTIONS_USER_ID", "u1")
    actions_module.app.openapi_schema = None
    try:
        # Health endpoints are unauthenticated
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200

        # Protected endpoints still reject unauthenticated requests
        assert client.get("/actions/workspaces").status_code == 401
        assert client.get("/actions/openapi.json").status_code == 401
        assert client.get("/api/v1/health").status_code == 404

        # OpenAPI contains strictly the 4 approved GET paths (no health probes)
        res = client.get(
            "/actions/openapi.json",
            headers={"Authorization": "Bearer test-health-openapi-key"},
        )
        assert res.status_code == 200
        paths = set(res.json()["paths"].keys())
        assert paths == {
            "/actions/workspaces",
            "/actions/projects",
            "/actions/search",
            "/actions/context",
        }
        assert "/health/live" not in paths
        assert "/health/ready" not in paths
    finally:
        actions_module.app.dependency_overrides.clear()
        actions_module.app.openapi_schema = None
        engine.dispose()
