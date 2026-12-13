"""quarantine documents with unusable text

Revision ID: d4e5f6a7b8c9
Revises: c3d4e5f6a7b8
Create Date: 2026-12-13 14:10:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "d4e5f6a7b8c9"
down_revision: str | Sequence[str] | None = "c3d4e5f6a7b8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Record why a document was withheld from the index."""
    op.add_column("documents", sa.Column("quarantined_reason", sa.Text(), nullable=True))


def downgrade() -> None:
    """Drop the quarantine reason."""
    op.drop_column("documents", "quarantined_reason")
