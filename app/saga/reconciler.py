"""Recovery: finishes or undoes whatever a crash left half-done.

The sagas in app/db/repository.py write their state to Postgres before they
touch anything else, so an interrupted operation is always visible as a row
that has been in a transitional state for too long. This sweep is what acts on
that. Without it the state would be recorded and never read.

Three things are looked for, each with the same shape — find rows that are
stuck, apply the action the saga's own design says is safe:

  creating, stale   an upload died between reserving the name and committing.
                    Roll it back (delete the blob if there is one, then the
                    row), so the client's retry starts clean.
  deleting, stale   a delete died after committing its intent. Finish it —
                    every step is idempotent.
  pending, stale    a ready file whose ingest message never reached a worker.
                    Queue it again through the outbox.

Everything is idempotent and every action re-checks the row's state in the
same statement that changes it, so a sweep racing a live request, or two
sweeps racing each other, do no damage.
"""

import asyncio
import logging
from datetime import timedelta

from sqlalchemy import and_, exists, func, select, text, update
from sqlalchemy.orm import aliased

from app.core.config import settings
from app.db import repository
from app.db.connection import get_engine, get_sessionmaker
from app.db.models import FileNode

logger = logging.getLogger(__name__)

# Arbitrary, fixed: the key of the Postgres advisory lock that makes the sweep
# run on one replica at a time. (The relay needs no such lock; see outbox.py.)
_SWEEP_LOCK_KEY = 7_204_911_003


async def recover_stale_creating(stale: timedelta) -> int:
    """Roll back uploads that were interrupted. See create_file."""
    async with get_sessionmaker()() as session:
        ids = [
            r[0]
            for r in await session.execute(
                select(FileNode.id).where(
                    FileNode.lifecycle == "creating",
                    FileNode.lifecycle_updated_at < func.now() - stale,
                )
            )
        ]
    for node_id in ids:
        logger.warning("saga recovery: rolling back stale upload %s", node_id)
        await repository._abort_create(node_id)
    return len(ids)


async def recover_stale_deleting(stale: timedelta) -> int:
    """Finish deletes that were interrupted. Only the topmost `deleting` node
    of a deleted subtree is a root; finish_delete handles everything under it."""
    parent = aliased(FileNode)
    async with get_sessionmaker()() as session:
        ids = [
            r[0]
            for r in await session.execute(
                select(FileNode.id).where(
                    FileNode.lifecycle == "deleting",
                    FileNode.lifecycle_updated_at < func.now() - stale,
                    ~exists().where(and_(parent.id == FileNode.parent_id, parent.lifecycle == "deleting")),
                )
            )
        ]
    for node_id in ids:
        logger.warning("saga recovery: finishing stale delete %s", node_id)
        await repository.finish_delete(node_id)
    return len(ids)


async def requeue_stuck_pending(older_than: timedelta) -> int:
    """Queue the ingest again for ready files that never started it.

    A worker moves a file out of `pending` the moment it picks the message up,
    so a file still `pending` long after it was made ready means the message
    was lost on the way. Files the pipeline gave up on are `failed`, not
    `pending`, and are left alone — that is a decision, not a loss.

    `stage_started_at` is moved forward as it is requeued, so a pipeline that is
    down is retried once per interval rather than once per sweep.
    """
    async with get_sessionmaker()() as session:
        ids = [
            r[0]
            for r in await session.execute(
                select(FileNode.id).where(
                    FileNode.type == "file",
                    FileNode.lifecycle == "ready",
                    FileNode.indexing_status == "pending",
                    func.coalesce(FileNode.stage_started_at, FileNode.lifecycle_updated_at)
                    < func.now() - older_than,
                )
            )
        ]
        for node_id in ids:
            await repository._enqueue_ingest(session, node_id)
        if ids:
            await session.execute(
                update(FileNode).where(FileNode.id.in_(ids)).values(stage_started_at=func.now())
            )
        await session.commit()
    if ids:
        logger.warning("saga recovery: re-queued ingest for %d stuck file(s)", len(ids))
    return len(ids)


async def sweep_once() -> dict[str, int] | None:
    """One recovery pass. None if another replica is already running one."""
    stale = timedelta(seconds=settings.SAGA_STALE_SECONDS)
    async with get_engine().connect() as conn:
        got = (await conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": _SWEEP_LOCK_KEY})).scalar()
        if not got:
            return None
        try:
            return {
                "creating": await recover_stale_creating(stale),
                "deleting": await recover_stale_deleting(stale),
                "pending": await requeue_stuck_pending(timedelta(seconds=settings.PENDING_REQUEUE_SECONDS)),
            }
        finally:
            await conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": _SWEEP_LOCK_KEY})
            await conn.commit()


async def sweep_forever() -> None:
    # Not at startup: right after a deploy is when in-flight requests were just
    # cut off, and their rows are not stale yet — nothing would be found.
    await asyncio.sleep(settings.RECONCILE_INTERVAL_SECONDS)
    while True:
        try:
            await sweep_once()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("saga recovery sweep failed")
        await asyncio.sleep(settings.RECONCILE_INTERVAL_SECONDS)
