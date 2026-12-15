"""a dataset has at most one next version (Phase 6A bug sweep)

Revision ID: 0010
Revises: 0009

Two simultaneous appends to the same dataset both created "version N+1" with the same parent,
forking the lineage; ``newest_descendant`` then silently dropped one branch's rows. A unique
index makes the second append fail, and the API answers 409 so the caller retries on the
newest version. If a fork already exists, this migration stops and names it instead of
choosing a branch to delete.
"""

import sqlalchemy as sa
from alembic import op

revision = "0010"
down_revision = "0009"


def upgrade() -> None:
    forks = (
        op.get_bind()
        .execute(
            sa.text(
                "SELECT tenant_id, parent_id, count(*) AS n FROM datasets "
                "WHERE parent_id IS NOT NULL GROUP BY tenant_id, parent_id HAVING count(*) > 1"
            )
        )
        .fetchall()
    )
    if forks:
        listing = ", ".join(f"{t}/{p} ({n} children)" for t, p, n in forks)
        raise RuntimeError(
            f"these datasets were appended to concurrently and have more than one next "
            f"version; keep one branch and delete the other before upgrading: {listing}"
        )
    op.execute(
        "CREATE UNIQUE INDEX datasets_one_child_idx ON datasets (tenant_id, parent_id) "
        "WHERE parent_id IS NOT NULL"
    )


def downgrade() -> None:
    op.execute("DROP INDEX datasets_one_child_idx")
