"""stage3_temporal_validity

Revision ID: d4a8f1c3e9b2
Revises: b7e1d4a9c2f0
Create Date: 2027-01-01 20:45:00.000000

Adds optional nullable UTC validity window columns on `memories`:
- `valid_from`
- `valid_until`
- `stale_after`

Existing records remain NULL (no invented dates).
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "d4a8f1c3e9b2"
down_revision: Union[str, Sequence[str], None] = "b7e1d4a9c2f0"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add nullable UTC temporal validity columns to memories."""
    conn = op.get_bind()
    ts_type = sa.DateTime(timezone=True)

    if conn.dialect.name == "sqlite":
        with op.batch_alter_table("memories") as batch_op:
            batch_op.add_column(sa.Column("valid_from", ts_type, nullable=True))
            batch_op.add_column(sa.Column("valid_until", ts_type, nullable=True))
            batch_op.add_column(sa.Column("stale_after", ts_type, nullable=True))
    else:
        op.add_column("memories", sa.Column("valid_from", ts_type, nullable=True))
        op.add_column("memories", sa.Column("valid_until", ts_type, nullable=True))
        op.add_column("memories", sa.Column("stale_after", ts_type, nullable=True))


def downgrade() -> None:
    """Remove optional temporal validity columns from memories."""
    conn = op.get_bind()

    if conn.dialect.name == "sqlite":
        with op.batch_alter_table("memories") as batch_op:
            batch_op.drop_column("stale_after")
            batch_op.drop_column("valid_until")
            batch_op.drop_column("valid_from")
    else:
        op.drop_column("memories", "stale_after")
        op.drop_column("memories", "valid_until")
        op.drop_column("memories", "valid_from")
