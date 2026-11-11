"""saga lifecycle + transactional outbox

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-12

Two additions that let upload and delete survive a crash anywhere in the middle:

* `file_nodes.lifecycle` — where a row is in its create/delete saga:
  creating | ready | deleting. A row exists *before* the first side effect
  (the MinIO write) and survives until the last one is done, so whatever a
  crash leaves behind has a row pointing at it and a recovery sweep can finish
  or undo the work. Every existing row is `ready`; nothing to backfill.

* `outbox` — messages to publish, written in the same transaction as the state
  change that makes them necessary. The relay publishes them afterwards, so a
  broker outage delays a message instead of losing it.
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "file_nodes",
        sa.Column("lifecycle", sa.Text(), nullable=False, server_default="ready"),
    )
    op.add_column(
        "file_nodes",
        sa.Column(
            "lifecycle_updated_at", sa.DateTime(timezone=True), nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_check_constraint(
        "ck_file_nodes_lifecycle",
        "file_nodes",
        "lifecycle IN ('creating','ready','deleting')",
    )
    # Recovery only ever looks at rows that are not `ready`, which is almost
    # none of them — a partial index keeps that sweep from scanning the table.
    op.create_index(
        "ix_file_nodes_lifecycle_unsettled",
        "file_nodes",
        ["lifecycle_updated_at"],
        postgresql_where=sa.text("lifecycle <> 'ready'"),
    )

    op.create_table(
        "outbox",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("queue", sa.Text(), nullable=False),
        sa.Column("payload", postgresql.JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("dedupe_key", sa.Text(), nullable=True),
    )
    op.create_index(
        "ix_outbox_unsent", "outbox", ["id"], postgresql_where=sa.text("sent_at IS NULL"),
    )
    # At most one *unsent* message per key: asking twice for the same ingest
    # (a retry, the recovery sweep) collapses into one instead of queuing a
    # second copy.
    op.create_index(
        "ux_outbox_dedupe_unsent", "outbox", ["dedupe_key"], unique=True,
        postgresql_where=sa.text("sent_at IS NULL"),
    )


def downgrade() -> None:
    op.drop_index("ux_outbox_dedupe_unsent", table_name="outbox")
    op.drop_index("ix_outbox_unsent", table_name="outbox")
    op.drop_table("outbox")
    op.drop_index("ix_file_nodes_lifecycle_unsettled", table_name="file_nodes")
    op.drop_constraint("ck_file_nodes_lifecycle", "file_nodes", type_="check")
    op.drop_column("file_nodes", "lifecycle_updated_at")
    op.drop_column("file_nodes", "lifecycle")
