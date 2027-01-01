"""stage2_pg_hardening

Revision ID: 9f4c2e1b7a3d
Revises: 5032740e5b4c
Create Date: 2027-01-01 19:12:00.000000

Adds:
- Nullable workspace_id (with FK to workspaces.id) on relationship_edges plus
  strictly deterministic, non-guessing backfill for unambiguous existing rows.
- Targeted secondary/composite indexes for FK lookups and scoped queries.
- PostgreSQL-only conversion of existing naive UTC TIMESTAMP columns to
  TIMESTAMPTZ using explicit `AT TIME ZONE 'UTC'`.
"""
import logging
from typing import Dict, Optional, Sequence, Tuple, Union

from alembic import context, op
import sqlalchemy as sa

logger = logging.getLogger("alembic.runtime.migration")

# revision identifiers, used by Alembic.
revision: str = "9f4c2e1b7a3d"
down_revision: Union[str, Sequence[str], None] = "5032740e5b4c"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

WS_SCOPED_TYPES = frozenset({"workspace", "project", "memory", "task", "milestone"})
USER_SCOPED_TYPES = frozenset({"provider_account", "conversation", "message"})

INDEX_SPECS: Tuple[Tuple[str, str, Sequence[str]], ...] = (
    ("ix_workspaces_user_id", "workspaces", ("user_id",)),
    ("ix_provider_accounts_user_id", "provider_accounts", ("user_id",)),
    ("ix_conversations_provider_account_id", "conversations", ("provider_account_id",)),
    ("ix_messages_conversation_id", "messages", ("conversation_id",)),
    ("ix_projects_workspace_id", "projects", ("workspace_id",)),
    ("ix_tasks_project_id", "tasks", ("project_id",)),
    ("ix_milestones_project_id", "milestones", ("project_id",)),
    ("ix_memories_project_id", "memories", ("project_id",)),
    ("ix_memories_workspace_status", "memories", ("workspace_id", "status")),
    ("ix_memories_workspace_project_status", "memories", ("workspace_id", "project_id", "status")),
    ("ix_memories_created_at", "memories", ("created_at",)),
    ("ix_memory_versions_memory_id", "memory_versions", ("memory_id",)),
    ("ix_relationship_edges_workspace_id", "relationship_edges", ("workspace_id",)),
    ("ix_relationship_edges_workspace_source", "relationship_edges", ("workspace_id", "source_type", "source_id")),
    ("ix_relationship_edges_workspace_target", "relationship_edges", ("workspace_id", "target_type", "target_id")),
    ("ix_audit_logs_entity", "audit_logs", ("entity_type", "entity_id")),
    ("ix_audit_logs_created_at", "audit_logs", ("created_at",)),
)

DATETIME_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("users", "created_at"),
    ("workspaces", "created_at"),
    ("provider_accounts", "created_at"),
    ("conversations", "created_at"),
    ("conversations", "updated_at"),
    ("messages", "created_at"),
    ("projects", "created_at"),
    ("projects", "updated_at"),
    ("projects", "last_confirmed_at"),
    ("tasks", "due_date"),
    ("tasks", "created_at"),
    ("tasks", "updated_at"),
    ("milestones", "reached_at"),
    ("milestones", "created_at"),
    ("memories", "created_at"),
    ("memories", "updated_at"),
    ("memories", "last_confirmed_at"),
    ("memory_versions", "created_at"),
    ("relationship_edges", "created_at"),
    ("audit_logs", "created_at"),
    ("embedding_metadata", "created_at"),
)


def _resolve_workspace_for_entity(
    entity_type: str,
    entity_id: str,
    ws_users: Dict[str, str],
    proj_ws: Dict[str, str],
    mem_ws: Dict[str, str],
    task_ws: Dict[str, str],
    milestone_ws: Dict[str, str],
) -> Optional[str]:
    if entity_type == "workspace":
        return entity_id if entity_id in ws_users else None
    if entity_type == "project":
        return proj_ws.get(entity_id)
    if entity_type == "memory":
        return mem_ws.get(entity_id)
    if entity_type == "task":
        return task_ws.get(entity_id)
    if entity_type == "milestone":
        return milestone_ws.get(entity_id)
    return None


def _resolve_user_for_entity(
    entity_type: str,
    entity_id: str,
    pa_user: Dict[str, str],
    conv_user: Dict[str, str],
    msg_user: Dict[str, str],
) -> Optional[str]:
    if entity_type == "provider_account":
        return pa_user.get(entity_id)
    if entity_type == "conversation":
        return conv_user.get(entity_id)
    if entity_type == "message":
        return msg_user.get(entity_id)
    return None


def _backfill_relationship_edge_workspaces(conn: sa.Connection) -> None:
    """Assign relationship_edges.workspace_id only when ownership is unambiguous.

    Leaves rows NULL when:
    - Neither endpoint maps to a workspace-scoped entity.
    - Both endpoints map to different workspaces (cross-workspace / ambiguous).
    - One endpoint is a workspace-scoped entity whose row is missing.
    - A user-owned non-workspace endpoint belongs to a different user than the workspace.
    """
    workspaces = sa.table("workspaces", sa.column("id"), sa.column("user_id"))
    projects = sa.table("projects", sa.column("id"), sa.column("workspace_id"))
    memories = sa.table("memories", sa.column("id"), sa.column("workspace_id"))
    tasks = sa.table("tasks", sa.column("id"), sa.column("project_id"))
    milestones = sa.table("milestones", sa.column("id"), sa.column("project_id"))
    provider_accounts = sa.table("provider_accounts", sa.column("id"), sa.column("user_id"))
    conversations = sa.table("conversations", sa.column("id"), sa.column("provider_account_id"))
    messages = sa.table("messages", sa.column("id"), sa.column("conversation_id"))
    edges = sa.table(
        "relationship_edges",
        sa.column("id"),
        sa.column("workspace_id"),
        sa.column("source_type"),
        sa.column("source_id"),
        sa.column("target_type"),
        sa.column("target_id"),
    )

    ws_users = {r.id: r.user_id for r in conn.execute(sa.select(workspaces.c.id, workspaces.c.user_id))}
    proj_ws = {r.id: r.workspace_id for r in conn.execute(sa.select(projects.c.id, projects.c.workspace_id))}
    mem_ws = {r.id: r.workspace_id for r in conn.execute(sa.select(memories.c.id, memories.c.workspace_id))}
    task_ws = {
        r.id: proj_ws[r.project_id]
        for r in conn.execute(sa.select(tasks.c.id, tasks.c.project_id))
        if r.project_id in proj_ws
    }
    milestone_ws = {
        r.id: proj_ws[r.project_id]
        for r in conn.execute(sa.select(milestones.c.id, milestones.c.project_id))
        if r.project_id in proj_ws
    }

    pa_user = {
        r.id: r.user_id
        for r in conn.execute(sa.select(provider_accounts.c.id, provider_accounts.c.user_id))
    }
    conv_user = {
        r.id: pa_user[r.provider_account_id]
        for r in conn.execute(sa.select(conversations.c.id, conversations.c.provider_account_id))
        if r.provider_account_id in pa_user
    }
    msg_user = {
        r.id: conv_user[r.conversation_id]
        for r in conn.execute(sa.select(messages.c.id, messages.c.conversation_id))
        if r.conversation_id in conv_user
    }

    backfilled = 0
    left_null = 0
    pending_edges = list(
        conn.execute(
            sa.select(
                edges.c.id,
                edges.c.source_type,
                edges.c.source_id,
                edges.c.target_type,
                edges.c.target_id,
            ).where(edges.c.workspace_id.is_(None))
        )
    )

    for row in pending_edges:
        src_ws = _resolve_workspace_for_entity(
            row.source_type, row.source_id, ws_users, proj_ws, mem_ws, task_ws, milestone_ws
        )
        tgt_ws = _resolve_workspace_for_entity(
            row.target_type, row.target_id, ws_users, proj_ws, mem_ws, task_ws, milestone_ws
        )

        # Resolve single unambiguous workspace without guessing.
        candidate_ws: Optional[str] = None
        if src_ws is not None and tgt_ws is not None:
            if src_ws == tgt_ws:
                candidate_ws = src_ws
        elif src_ws is not None:
            if row.target_type not in WS_SCOPED_TYPES:
                other_user = _resolve_user_for_entity(
                    row.target_type, row.target_id, pa_user, conv_user, msg_user
                )
                if other_user is None or other_user == ws_users.get(src_ws):
                    candidate_ws = src_ws
        elif tgt_ws is not None:
            if row.source_type not in WS_SCOPED_TYPES:
                other_user = _resolve_user_for_entity(
                    row.source_type, row.source_id, pa_user, conv_user, msg_user
                )
                if other_user is None or other_user == ws_users.get(tgt_ws):
                    candidate_ws = tgt_ws

        if candidate_ws is not None and candidate_ws in ws_users:
            conn.execute(
                sa.update(edges).where(edges.c.id == row.id).values(workspace_id=candidate_ws)
            )
            backfilled += 1
        else:
            left_null += 1

    if pending_edges:
        logger.info(
            "relationship_edges workspace_id backfill: %d assigned, %d left NULL (ambiguous/unresolvable).",
            backfilled,
            left_null,
        )


def upgrade() -> None:
    """Upgrade schema for Stage 2 PostgreSQL + pgvector hardening."""
    conn = op.get_bind()
    dialect_name = conn.dialect.name

    # 1. Add nullable workspace_id + FK to relationship_edges.
    if dialect_name == "sqlite":
        with op.batch_alter_table("relationship_edges") as batch_op:
            batch_op.add_column(sa.Column("workspace_id", sa.String(length=64), nullable=True))
            batch_op.create_foreign_key(
                "fk_relationship_edges_workspace_id",
                "workspaces",
                ["workspace_id"],
                ["id"],
            )
    else:
        op.add_column(
            "relationship_edges",
            sa.Column("workspace_id", sa.String(length=64), nullable=True),
        )
        op.create_foreign_key(
            "fk_relationship_edges_workspace_id",
            "relationship_edges",
            "workspaces",
            ["workspace_id"],
            ["id"],
        )

    # 2. Safe, deterministic backfill (skipped in offline --sql mode).
    if not context.is_offline_mode():
        _backfill_relationship_edge_workspaces(conn)

    # 3. Create targeted foreign-key and query-filter indexes.
    for index_name, table_name, columns in INDEX_SPECS:
        op.create_index(index_name, table_name, list(columns), unique=False)

    # 4. On PostgreSQL, convert naive UTC TIMESTAMP columns to TIMESTAMPTZ explicitly as UTC.
    if dialect_name == "postgresql":
        for table_name, col_name in DATETIME_COLUMNS:
            op.execute(
                sa.text(
                    f'ALTER TABLE "{table_name}" '
                    f'ALTER COLUMN "{col_name}" TYPE TIMESTAMP WITH TIME ZONE '
                    f'USING "{col_name}" AT TIME ZONE \'UTC\''
                )
            )


def downgrade() -> None:
    """Revert Stage 2 PostgreSQL + pgvector hardening schema changes."""
    conn = op.get_bind()
    dialect_name = conn.dialect.name

    # 1. Revert TIMESTAMPTZ columns back to naive UTC TIMESTAMP on PostgreSQL.
    if dialect_name == "postgresql":
        for table_name, col_name in reversed(DATETIME_COLUMNS):
            op.execute(
                sa.text(
                    f'ALTER TABLE "{table_name}" '
                    f'ALTER COLUMN "{col_name}" TYPE TIMESTAMP WITHOUT TIME ZONE '
                    f'USING "{col_name}" AT TIME ZONE \'UTC\''
                )
            )

    # 2. Drop indexes added in upgrade().
    for index_name, table_name, _ in reversed(INDEX_SPECS):
        op.drop_index(index_name, table_name=table_name)

    # 3. Drop FK and workspace_id column from relationship_edges.
    if dialect_name == "sqlite":
        with op.batch_alter_table("relationship_edges") as batch_op:
            batch_op.drop_constraint("fk_relationship_edges_workspace_id", type_="foreignkey")
            batch_op.drop_column("workspace_id")
    else:
        op.drop_constraint("fk_relationship_edges_workspace_id", "relationship_edges", type_="foreignkey")
        op.drop_column("relationship_edges", "workspace_id")
