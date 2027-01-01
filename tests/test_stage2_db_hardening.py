from pathlib import Path

from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import DateTime, create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from smriti.canonical_export import CanonicalExportEngine
from smriti.config import Settings, normalize_database_url
from smriti.graph import KnowledgeGraphService
from smriti.models import (
    Base,
    Memory,
    RelationshipEdge,
    User,
    Workspace,
    build_engine_kwargs,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_INDEX_NAMES = {
    "ix_workspaces_user_id",
    "ix_provider_accounts_user_id",
    "ix_conversations_provider_account_id",
    "ix_messages_conversation_id",
    "ix_projects_workspace_id",
    "ix_tasks_project_id",
    "ix_milestones_project_id",
    "ix_memories_project_id",
    "ix_memories_workspace_status",
    "ix_memories_workspace_project_status",
    "ix_memories_created_at",
    "ix_memory_versions_memory_id",
    "ix_relationship_edges_workspace_id",
    "ix_relationship_edges_workspace_source",
    "ix_relationship_edges_workspace_target",
    "ix_audit_logs_entity",
    "ix_audit_logs_created_at",
}


@pytest.mark.parametrize(
    "raw_url,expected",
    [
        ("postgresql://u:p@db.example:5432/smriti", "postgresql+psycopg://u:p@db.example:5432/smriti"),
        ("postgres://u:p@db.example:5432/smriti", "postgresql+psycopg://u:p@db.example:5432/smriti"),
        ("postgresql+psycopg://u:p@db.example:5432/smriti", "postgresql+psycopg://u:p@db.example:5432/smriti"),
        ("postgresql+psycopg2://u:p@db.example:5432/smriti", "postgresql+psycopg2://u:p@db.example:5432/smriti"),
        ("sqlite:///./smriti.db", "sqlite:///./smriti.db"),
        ("sqlite:///:memory:", "sqlite:///:memory:"),
    ],
)
def test_normalize_database_url(raw_url, expected):
    assert normalize_database_url(raw_url) == expected


def test_build_engine_kwargs_sqlite_excludes_pg_pool_settings(monkeypatch):
    monkeypatch.setenv("SMRITI_DB_POOL_SIZE", "12")
    monkeypatch.setenv("SMRITI_DB_MAX_OVERFLOW", "24")
    cfg = Settings()

    kwargs = build_engine_kwargs("sqlite:///./test.db", cfg)
    assert kwargs == {"connect_args": {"check_same_thread": False}}
    for forbidden in ("pool_size", "max_overflow", "pool_timeout", "pool_recycle", "pool_pre_ping"):
        assert forbidden not in kwargs


def test_build_engine_kwargs_postgresql_uses_configurable_pool(monkeypatch):
    monkeypatch.delenv("SMRITI_DB_POOL_SIZE", raising=False)
    monkeypatch.delenv("SMRITI_DB_MAX_OVERFLOW", raising=False)
    monkeypatch.delenv("SMRITI_DB_POOL_TIMEOUT", raising=False)
    monkeypatch.delenv("SMRITI_DB_POOL_RECYCLE", raising=False)
    monkeypatch.delenv("SMRITI_DB_POOL_PRE_PING", raising=False)
    monkeypatch.delenv("SMRITI_DB_CONNECT_TIMEOUT", raising=False)
    default_cfg = Settings()
    assert build_engine_kwargs("postgresql://u:p@localhost:5432/db", default_cfg) == {
        "pool_pre_ping": True,
        "pool_size": 5,
        "max_overflow": 10,
        "pool_timeout": 30,
        "pool_recycle": 1800,
        "connect_args": {"connect_timeout": 10},
    }

    monkeypatch.setenv("SMRITI_DB_POOL_SIZE", "8")
    monkeypatch.setenv("SMRITI_DB_MAX_OVERFLOW", "16")
    monkeypatch.setenv("SMRITI_DB_POOL_TIMEOUT", "15")
    monkeypatch.setenv("SMRITI_DB_POOL_RECYCLE", "900")
    monkeypatch.setenv("SMRITI_DB_POOL_PRE_PING", "false")
    monkeypatch.setenv("SMRITI_DB_CONNECT_TIMEOUT", "4")
    custom_cfg = Settings()
    assert build_engine_kwargs("postgres://u:p@localhost:5432/db", custom_cfg) == {
        "pool_pre_ping": False,
        "pool_size": 8,
        "max_overflow": 16,
        "pool_timeout": 15,
        "pool_recycle": 900,
        "connect_args": {"connect_timeout": 4},
    }


@pytest.mark.parametrize("bad_env,bad_val", [("SMRITI_DB_POOL_SIZE", "0"), ("SMRITI_DB_MAX_OVERFLOW", "-1"), ("SMRITI_DB_POOL_SIZE", "abc")])
def test_invalid_pool_settings_rejected(monkeypatch, bad_env, bad_val):
    monkeypatch.setenv(bad_env, bad_val)
    with pytest.raises(ValueError, match=bad_env):
        Settings()


def test_models_have_expected_indexes_fk_and_utc_datetimes():
    all_indexes = {
        idx.name
        for table in Base.metadata.tables.values()
        for idx in table.indexes
    }
    assert EXPECTED_INDEX_NAMES.issubset(all_indexes)

    rel_table = Base.metadata.tables["relationship_edges"]
    ws_col = rel_table.c["workspace_id"]
    assert ws_col.nullable is True
    assert any(fk.target_fullname == "workspaces.id" for fk in ws_col.foreign_keys)

    # Confirm all DateTime columns across ORM metadata use timezone=True
    # (21 Task 2.2 + 4 api_credentials Task 2.5 + 3 memories validity Task 3.2 + 5 sharing tables Task 3.5)
    dt_columns = [
        (table.name, col.name)
        for table in Base.metadata.tables.values()
        for col in table.columns
        if isinstance(col.type, DateTime)
    ]
    assert len(dt_columns) == 33
    for table_name, col_name in dt_columns:
        assert Base.metadata.tables[table_name].c[col_name].type.timezone is True, (
            f"{table_name}.{col_name} must use DateTime(timezone=True)"
        )


def test_relationship_edge_workspace_id_and_canonical_roundtrip():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        db.add(User(id="u1", username="user1"))
        db.add(Workspace(id="ws1", user_id="u1", name="WS1"))
        db.add_all([
            Memory(id="m1", workspace_id="ws1", memory_type="fact", statement="A"),
            Memory(id="m2", workspace_id="ws1", memory_type="fact", statement="B"),
        ])
        db.commit()

        graph = KnowledgeGraphService()
        scoped_edge = graph.add_edge(
            db, "memory", "m1", "RELATED_TO", "memory", "m2", workspace_id="ws1"
        )
        unscoped_edge = graph.add_edge(
            db, "memory", "m1", "RELATED_TO", "memory", "m2"
        )
        assert scoped_edge.workspace_id == "ws1"
        assert unscoped_edge.workspace_id is None

        bundle = CanonicalExportEngine().export_all(db, workspace_id="ws1")
        exported = {e["id"]: e for e in bundle["relationships"]}
        assert exported[scoped_edge.id]["workspace_id"] == "ws1"
        assert exported[unscoped_edge.id]["workspace_id"] is None

        # Import into fresh DB preserves explicit workspace_id and handles legacy missing field
        engine2 = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine2)
        db2 = sessionmaker(bind=engine2)()
        try:
            bundle["relationships"].append({
                "id": "legacy-edge",
                "source_type": "memory",
                "source_id": "m1",
                "relation": "RELATED_TO",
                "target_type": "memory",
                "target_id": "m2",
                "properties": {},
            })
            CanonicalExportEngine().import_all(db2, bundle)
            assert db2.query(RelationshipEdge).filter_by(id=scoped_edge.id).one().workspace_id == "ws1"
            assert db2.query(RelationshipEdge).filter_by(id="legacy-edge").one().workspace_id is None
        finally:
            db2.close()
    finally:
        db.close()


def _make_alembic_config() -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    return cfg


def test_stage2_migration_upgrade_backfill_downgrade_roundtrip(tmp_path, monkeypatch):
    db_file = tmp_path / "migration_test.db"
    db_url = f"sqlite:///{db_file}"
    monkeypatch.setenv("SMRITI_DATABASE_URL", db_url)

    import smriti.config as cfg_module
    monkeypatch.setattr(cfg_module.settings, "database_url", db_url)

    alembic_cfg = _make_alembic_config()
    command.upgrade(alembic_cfg, "5032740e5b4c")

    mig_engine = create_engine(db_url, connect_args={"check_same_thread": False})
    try:
        with mig_engine.begin() as conn:
            conn.execute(text("INSERT INTO users (id, username) VALUES ('u1', 'user1'), ('u2', 'user2')"))
            conn.execute(text(
                "INSERT INTO workspaces (id, user_id, name, is_default) "
                "VALUES ('ws-a', 'u1', 'WS A', 1), ('ws-b', 'u2', 'WS B', 1)"
            ))
            conn.execute(text(
                "INSERT INTO projects (id, workspace_id, name, status) "
                "VALUES ('p-a', 'ws-a', 'Proj A', 'active'), ('p-b', 'ws-b', 'Proj B', 'active')"
            ))
            conn.execute(text(
                "INSERT INTO tasks (id, project_id, title, status, priority) "
                "VALUES ('t-b', 'p-b', 'Task B', 'todo', 'medium')"
            ))
            conn.execute(text(
                "INSERT INTO memories (id, workspace_id, project_id, memory_type, statement, status) "
                "VALUES ('m-a1', 'ws-a', 'p-a', 'fact', 'A1', 'active'), "
                "       ('m-a2', 'ws-a', 'p-a', 'fact', 'A2', 'active'), "
                "       ('m-b1', 'ws-b', 'p-b', 'fact', 'B1', 'active')"
            ))
            conn.execute(text(
                "INSERT INTO provider_accounts (id, user_id, provider, account_label, is_active) "
                "VALUES ('pa-u1', 'u1', 'chatgpt', 'P1', 1), ('pa-u2', 'u2', 'claude', 'P2', 1)"
            ))
            conn.execute(text(
                "INSERT INTO conversations (id, provider_account_id, title, is_deleted_source) "
                "VALUES ('c-u1', 'pa-u1', 'C1', 0), ('c-u2', 'pa-u2', 'C2', 0)"
            ))
            conn.execute(text(
                "INSERT INTO messages (id, conversation_id, role, content, sequence_index) "
                "VALUES ('msg-u1', 'c-u1', 'user', 'hi', 0.0), ('msg-u2', 'c-u2', 'user', 'yo', 0.0)"
            ))
            conn.execute(text(
                "INSERT INTO relationship_edges (id, source_type, source_id, relation, target_type, target_id) VALUES "
                "('e-same-ws', 'memory', 'm-a1', 'RELATED_TO', 'memory', 'm-a2'),"
                "('e-task-ws', 'task', 't-b', 'RELATES_TO', 'memory', 'm-b1'),"
                "('e-msg-same-user', 'message', 'msg-u1', 'PRODUCED', 'memory', 'm-a1'),"
                "('e-cross-ws', 'memory', 'm-a1', 'RELATED_TO', 'memory', 'm-b1'),"
                "('e-cross-user-msg', 'message', 'msg-u2', 'PRODUCED', 'memory', 'm-a1'),"
                "('e-no-ws', 'provider_account', 'pa-u1', 'OWNS', 'conversation', 'c-u1'),"
                "('e-dangling', 'memory', 'm-a1', 'RELATED_TO', 'memory', 'missing-mem')"
            ))

        # Upgrade to Stage 2 revision
        command.upgrade(alembic_cfg, "head")

        insp = inspect(mig_engine)
        cols = {c["name"] for c in insp.get_columns("relationship_edges")}
        assert "workspace_id" in cols
        fks = insp.get_foreign_keys("relationship_edges")
        assert any(fk["referred_table"] == "workspaces" and fk["constrained_columns"] == ["workspace_id"] for fk in fks)

        present_indexes = {
            idx["name"]
            for tbl in insp.get_table_names()
            for idx in insp.get_indexes(tbl)
        }
        assert EXPECTED_INDEX_NAMES.issubset(present_indexes)

        with mig_engine.connect() as conn:
            rows = dict(conn.execute(text("SELECT id, workspace_id FROM relationship_edges")).fetchall())

        assert rows == {
            "e-same-ws": "ws-a",
            "e-task-ws": "ws-b",
            "e-msg-same-user": "ws-a",
            "e-cross-ws": None,
            "e-cross-user-msg": None,
            "e-no-ws": None,
            "e-dangling": None,
        }

        # Downgrade cleanly back to 5032740e5b4c
        command.downgrade(alembic_cfg, "5032740e5b4c")

        insp_down = inspect(mig_engine)
        cols_down = {c["name"] for c in insp_down.get_columns("relationship_edges")}
        assert "workspace_id" not in cols_down
        indexes_down = {
            idx["name"]
            for tbl in insp_down.get_table_names()
            for idx in insp_down.get_indexes(tbl)
        }
        assert EXPECTED_INDEX_NAMES.isdisjoint(indexes_down)
        with mig_engine.connect() as conn:
            edge_count = conn.execute(text("SELECT COUNT(*) FROM relationship_edges")).scalar()
        assert edge_count == 7

        # Re-upgrade to confirm repeatability
        command.upgrade(alembic_cfg, "head")
        with mig_engine.connect() as conn:
            rows_re = dict(conn.execute(text("SELECT id, workspace_id FROM relationship_edges")).fetchall())
        assert rows_re == rows
    finally:
        mig_engine.dispose()
