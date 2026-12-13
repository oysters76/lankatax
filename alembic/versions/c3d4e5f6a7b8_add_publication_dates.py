"""add publication dates to documents

Revision ID: c3d4e5f6a7b8
Revises: 7980d69b2e6d
Create Date: 2026-12-13 09:30:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "c3d4e5f6a7b8"
down_revision: str | Sequence[str] | None = "7980d69b2e6d"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Record when a document was published, and how exact that date is."""
    op.add_column("documents", sa.Column("published_at", sa.Date(), nullable=True))
    op.add_column("documents", sa.Column("date_source", sa.Text(), nullable=True))
    op.add_column("documents", sa.Column("date_precision", sa.Text(), nullable=True))
    op.create_index("documents_published_at_idx", "documents", ["published_at"], unique=False)


def downgrade() -> None:
    """Drop the publication date columns."""
    op.drop_index("documents_published_at_idx", table_name="documents")
    op.drop_column("documents", "date_precision")
    op.drop_column("documents", "date_source")
    op.drop_column("documents", "published_at")
