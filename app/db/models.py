from datetime import datetime
from sqlalchemy import (
    Text, DateTime, ForeignKey, BigInteger, Integer, Index, func, text, UniqueConstraint, CheckConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class FileNode(Base):
    """One row per folder or file, forming a per-user tree via self-referencing
    parent_id (NULL = root — no row exists for "/" itself).

    Metadata DB owns the tree; MinIO owns bytes (see minio_object_key) —
    Dropbox/Drive-style split, not raw S3 key-prefix folders. A rename/move
    is a pure Postgres update of parent_id/name; MinIO is never touched,
    since objects are keyed by opaque id, never by path."""

    __tablename__ = "file_nodes"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    parent_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("file_nodes.id", ondelete="CASCADE"), nullable=True, index=True
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    type: Mapped[str] = mapped_column(Text, nullable=False)  # "folder" | "file"
    mime_type: Mapped[str | None] = mapped_column(Text, nullable=True)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # f"{user_id}/{id}" — set only for type="file". Never derived from name/
    # path, so renames/moves never touch MinIO.
    minio_object_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Plaintext extracted at upload time (phase 2) — powers grep_files
    # directly and is the chunking source for embeddings (phase 3). NULL
    # until ingestion runs, or forever for unsupported/binary types.
    extracted_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    # pending|extracting|chunking|embedding|indexing|done|failed|skipped —
    # see repository.py and app/queue/consumer.py (jarvis-ocr-worker) for
    # the transitions. Everything is "pending" until the worker picks it up.
    indexing_status: Mapped[str] = mapped_column(Text, nullable=False, server_default="pending")
    # Which status was active when this row last failed — NULL unless
    # indexing_status="failed". Lets an operator tell "died during OCR"
    # from "died calling the embedding API" without re-running anything.
    error_stage: Mapped[str | None] = mapped_column(Text, nullable=True)
    # The actual exception text (truncated by the writer), discarded
    # entirely before this column existed — a bare `except Exception` just
    # flipped the status and threw the reason away.
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Bumped by the worker on each retryable failure; attempt_count >= the
    # queue's MAX_ATTEMPTS is what routes a message to the dead-letter
    # queue instead of retrying again. Lives here, not in an AMQP header,
    # so there's one source of truth, inspectable with a plain SELECT.
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    # Set every time indexing_status changes — a row whose stage hasn't
    # moved in an implausibly long time is a stuck job, not a slow one.
    stage_started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Where this row is in its create/delete saga — see app/db/repository.py
    # (create_file, delete_node) and app/saga/. `creating` and `deleting` are
    # never shown to a user and never searched; they exist so that a crash in
    # the middle of either operation leaves a row that recovery can find.
    lifecycle: Mapped[str] = mapped_column(Text, nullable=False, server_default="ready")
    # Set every time `lifecycle` changes: a row that has been `creating` or
    # `deleting` for far longer than an operation takes is an interrupted one.
    lifecycle_updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        # Backstop only — standard SQL unique constraints treat NULL as
        # distinct from NULL, so this does NOT actually stop two root-level
        # (parent_id IS NULL) items from sharing a name. repository.py does
        # the real check-then-insert at the application layer for that case;
        # this constraint still catches the common (non-root) case even if
        # a caller ever bypasses the repository.
        UniqueConstraint("user_id", "parent_id", "name", name="uq_file_nodes_user_parent_name"),
        CheckConstraint("type IN ('folder', 'file')", name="ck_file_nodes_type"),
        CheckConstraint(
            "indexing_status IN ('pending','extracting','chunking','embedding','indexing',"
            "'done','failed','skipped')",
            name="ck_file_nodes_indexing_status",
        ),
        CheckConstraint(
            "lifecycle IN ('creating','ready','deleting')", name="ck_file_nodes_lifecycle"
        ),
        Index(
            "ix_file_nodes_lifecycle_unsettled", "lifecycle_updated_at",
            postgresql_where=text("lifecycle <> 'ready'"),
        ),
    )


class Outbox(Base):
    """Messages waiting to be published, written in the same transaction as
    the state change that requires them (transactional outbox).

    Publishing straight after a commit has a hole: if the broker is down at
    that moment, or the process dies between the two, the row is committed
    and the message never exists — a file stuck `pending` forever. Writing the
    message into the database with the change closes it: either both are
    committed or neither, and app/saga/outbox.py's relay publishes what is
    still unsent, at least once.
    """

    __tablename__ = "outbox"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    queue: Mapped[str] = mapped_column(Text, nullable=False)
    payload: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    # At most one *unsent* message per key (see the unique index below).
    dedupe_key: Mapped[str | None] = mapped_column(Text, nullable=True)

    __table_args__ = (
        Index("ix_outbox_unsent", "id", postgresql_where=text("sent_at IS NULL")),
        Index(
            "ux_outbox_dedupe_unsent", "dedupe_key", unique=True,
            postgresql_where=text("sent_at IS NULL"),
        ),
    )
