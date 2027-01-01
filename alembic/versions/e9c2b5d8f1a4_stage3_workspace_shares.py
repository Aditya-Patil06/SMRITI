"""stage3_workspace_shares

Revision ID: e9c2b5d8f1a4
Revises: d4a8f1c3e9b2
Create Date: 2027-01-01 20:58:00.000000

Adds explicit, revocable, expiring cross-workspace sharing tables:
- `workspace_shares`
- `workspace_share_items`
- `workspace_share_edges`
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "e9c2b5d8f1a4"
down_revision: Union[str, Sequence[str], None] = "d4a8f1c3e9b2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create explicit workspace sharing allowlist tables."""
    ts_type = sa.DateTime(timezone=True)

    op.create_table(
        "workspace_shares",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("source_workspace_id", sa.String(length=64), nullable=False),
        sa.Column("target_workspace_id", sa.String(length=64), nullable=False),
        sa.Column("created_by_user_id", sa.String(length=64), nullable=False),
        sa.Column("label", sa.String(length=128), nullable=False),
        sa.Column("permission", sa.String(length=32), nullable=False, server_default="read"),
        sa.Column("expose_source_workspace_id", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", ts_type, nullable=False),
        sa.Column("expires_at", ts_type, nullable=True),
        sa.Column("revoked_at", ts_type, nullable=True),
        sa.CheckConstraint("source_workspace_id != target_workspace_id", name="ck_workspace_shares_distinct_ws"),
        sa.ForeignKeyConstraint(["source_workspace_id"], ["workspaces.id"]),
        sa.ForeignKeyConstraint(["target_workspace_id"], ["workspaces.id"]),
        sa.ForeignKeyConstraint(["created_by_user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_workspace_shares_source_ws", "workspace_shares", ["source_workspace_id"], unique=False)
    op.create_index("ix_workspace_shares_target_active", "workspace_shares", ["target_workspace_id", "revoked_at"], unique=False)
    op.create_index("ix_workspace_shares_created_by", "workspace_shares", ["created_by_user_id"], unique=False)

    op.create_table(
        "workspace_share_items",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("share_id", sa.String(length=64), nullable=False),
        sa.Column("memory_id", sa.String(length=64), nullable=False),
        sa.Column("created_at", ts_type, nullable=False),
        sa.ForeignKeyConstraint(["share_id"], ["workspace_shares.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["memory_id"], ["memories.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("share_id", "memory_id", name="uq_workspace_share_items_pair"),
    )
    op.create_index("ix_workspace_share_items_share_id", "workspace_share_items", ["share_id"], unique=False)
    op.create_index("ix_workspace_share_items_memory_id", "workspace_share_items", ["memory_id"], unique=False)

    op.create_table(
        "workspace_share_edges",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("share_id", sa.String(length=64), nullable=False),
        sa.Column("edge_id", sa.String(length=64), nullable=False),
        sa.Column("created_at", ts_type, nullable=False),
        sa.ForeignKeyConstraint(["share_id"], ["workspace_shares.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["edge_id"], ["relationship_edges.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("share_id", "edge_id", name="uq_workspace_share_edges_pair"),
    )
    op.create_index("ix_workspace_share_edges_share_id", "workspace_share_edges", ["share_id"], unique=False)
    op.create_index("ix_workspace_share_edges_edge_id", "workspace_share_edges", ["edge_id"], unique=False)


def downgrade() -> None:
    """Drop workspace sharing tables cleanly."""
    op.drop_index("ix_workspace_share_edges_edge_id", table_name="workspace_share_edges")
    op.drop_index("ix_workspace_share_edges_share_id", table_name="workspace_share_edges")
    op.drop_table("workspace_share_edges")

    op.drop_index("ix_workspace_share_items_memory_id", table_name="workspace_share_items")
    op.drop_index("ix_workspace_share_items_share_id", table_name="workspace_share_items")
    op.drop_table("workspace_share_items")

    op.drop_index("ix_workspace_shares_created_by", table_name="workspace_shares")
    op.drop_index("ix_workspace_shares_target_active", table_name="workspace_shares")
    op.drop_index("ix_workspace_shares_source_ws", table_name="workspace_shares")
    op.drop_table("workspace_shares")
