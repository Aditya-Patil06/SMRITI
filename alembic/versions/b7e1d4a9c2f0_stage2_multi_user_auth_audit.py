"""stage2_multi_user_auth_audit

Revision ID: b7e1d4a9c2f0
Revises: 9f4c2e1b7a3d
Create Date: 2027-01-01 20:05:00.000000

Adds:
- `api_credentials` table for provider-neutral, hashed, revocable, expiring,
  workspace/project-scoped API credentials bound to SMRITI users.
- Nullable attribution columns (`actor_user_id`, `credential_id`) with
  `ON DELETE SET NULL` foreign keys and indexes on existing `audit_logs`.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "b7e1d4a9c2f0"
down_revision: Union[str, Sequence[str], None] = "9f4c2e1b7a3d"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema with api_credentials and audit_logs attribution columns."""
    conn = op.get_bind()
    dialect_name = conn.dialect.name
    ts_type = sa.DateTime(timezone=True)

    op.create_table(
        "api_credentials",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=False),
        sa.Column("label", sa.String(length=128), nullable=False),
        sa.Column("key_prefix", sa.String(length=24), nullable=False),
        sa.Column("secret_hash", sa.String(length=64), nullable=False),
        sa.Column("scopes", sa.JSON(), nullable=False),
        sa.Column("allowed_workspace_ids", sa.JSON(), nullable=True),
        sa.Column("allowed_project_ids", sa.JSON(), nullable=True),
        sa.Column("created_at", ts_type, nullable=False),
        sa.Column("expires_at", ts_type, nullable=True),
        sa.Column("revoked_at", ts_type, nullable=True),
        sa.Column("last_used_at", ts_type, nullable=True),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("key_prefix", name="uq_api_credentials_key_prefix"),
    )
    op.create_index("ix_api_credentials_user_id", "api_credentials", ["user_id"], unique=False)
    op.create_index("ix_api_credentials_key_prefix", "api_credentials", ["key_prefix"], unique=True)
    op.create_index("ix_api_credentials_revoked_at", "api_credentials", ["revoked_at"], unique=False)

    if dialect_name == "sqlite":
        with op.batch_alter_table("audit_logs") as batch_op:
            batch_op.add_column(sa.Column("actor_user_id", sa.String(length=64), nullable=True))
            batch_op.add_column(sa.Column("credential_id", sa.String(length=64), nullable=True))
            batch_op.create_foreign_key(
                "fk_audit_logs_actor_user_id",
                "users",
                ["actor_user_id"],
                ["id"],
                ondelete="SET NULL",
            )
            batch_op.create_foreign_key(
                "fk_audit_logs_credential_id",
                "api_credentials",
                ["credential_id"],
                ["id"],
                ondelete="SET NULL",
            )
    else:
        op.add_column("audit_logs", sa.Column("actor_user_id", sa.String(length=64), nullable=True))
        op.add_column("audit_logs", sa.Column("credential_id", sa.String(length=64), nullable=True))
        op.create_foreign_key(
            "fk_audit_logs_actor_user_id",
            "audit_logs",
            "users",
            ["actor_user_id"],
            ["id"],
            ondelete="SET NULL",
        )
        op.create_foreign_key(
            "fk_audit_logs_credential_id",
            "audit_logs",
            "api_credentials",
            ["credential_id"],
            ["id"],
            ondelete="SET NULL",
        )

    op.create_index("ix_audit_logs_actor_user_id", "audit_logs", ["actor_user_id"], unique=False)
    op.create_index("ix_audit_logs_credential_id", "audit_logs", ["credential_id"], unique=False)


def downgrade() -> None:
    """Revert api_credentials and audit_logs attribution columns."""
    conn = op.get_bind()
    dialect_name = conn.dialect.name

    op.drop_index("ix_audit_logs_credential_id", table_name="audit_logs")
    op.drop_index("ix_audit_logs_actor_user_id", table_name="audit_logs")

    if dialect_name == "sqlite":
        with op.batch_alter_table("audit_logs") as batch_op:
            batch_op.drop_constraint("fk_audit_logs_credential_id", type_="foreignkey")
            batch_op.drop_constraint("fk_audit_logs_actor_user_id", type_="foreignkey")
            batch_op.drop_column("credential_id")
            batch_op.drop_column("actor_user_id")
    else:
        op.drop_constraint("fk_audit_logs_credential_id", "audit_logs", type_="foreignkey")
        op.drop_constraint("fk_audit_logs_actor_user_id", "audit_logs", type_="foreignkey")
        op.drop_column("audit_logs", "credential_id")
        op.drop_column("audit_logs", "actor_user_id")

    op.drop_index("ix_api_credentials_revoked_at", table_name="api_credentials")
    op.drop_index("ix_api_credentials_key_prefix", table_name="api_credentials")
    op.drop_index("ix_api_credentials_user_id", table_name="api_credentials")
    op.drop_table("api_credentials")
