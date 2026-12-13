"""add published date and drop chunk strategy

Revision ID: 8f3a1c2b9d10
Revises: d4e5f6a7b8c9
Create Date: 2026-12-13 15:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "8f3a1c2b9d10"
down_revision: str | Sequence[str] | None = "d4e5f6a7b8c9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Remove the unused chunk strategy."""
    op.drop_column("chunks", "chunk_strategy")
    op.execute("DROP TYPE IF EXISTS chunk_strategy_enum")


def downgrade() -> None:
    """Restore the chunk strategy enum."""
    op.execute("CREATE TYPE chunk_strategy_enum AS ENUM ('structural', 'semantic', 'recursive')")
    op.add_column(
        "chunks",
        sa.Column(
            "chunk_strategy",
            sa.Enum(
                "structural",
                "semantic",
                "recursive",
                name="chunk_strategy_enum",
                create_type=False,
            ),
            nullable=True,
        ),
    )
