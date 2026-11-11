"""The outbox relay: publishes the messages the service decided to send.

A message that must go out is written to the `outbox` table in the same
transaction as the change that requires it (repository._enqueue_ingest). This
relay is the only thing that talks to RabbitMQ about them. Splitting the two
is what removes the failure the old code had — commit, then publish — where a
broker outage or a crash in between left a committed row and no message.
Now the worst a broker outage can do is delay the message until it is back.

Delivery is at-least-once: a message is marked sent only after the broker has
confirmed it, so a crash between the confirm and the mark publishes it again.
That is safe because the consumers are idempotent (re-running ingest for a file
replaces its chunks).
"""

import asyncio
import logging

from sqlalchemy import func, select

from app.core.config import settings
from app.db.connection import get_sessionmaker
from app.db.models import Outbox
from app.queue import publisher

logger = logging.getLogger(__name__)

_BATCH = 50


async def relay_once(batch_size: int = _BATCH) -> int:
    """Publish one batch of unsent messages. Returns how many were sent.

    FOR UPDATE SKIP LOCKED: two relays (two replicas, or one overlapping its
    own previous tick) never take the same row, and neither waits for the
    other. The row locks are held across the publish, which is one short
    round trip to the broker.
    """
    async with get_sessionmaker()() as session:
        rows = list(
            (
                await session.execute(
                    select(Outbox)
                    .where(Outbox.sent_at.is_(None))
                    .order_by(Outbox.id)
                    .limit(batch_size)
                    .with_for_update(skip_locked=True)
                )
            ).scalars()
        )
        if not rows:
            return 0
        try:
            await asyncio.to_thread(publisher.publish_messages, [(r.queue, r.payload) for r in rows])
        except Exception as e:  # noqa: BLE001 — the broker being down is expected, not fatal
            logger.warning("outbox: publish failed (%d message(s) stay queued): %s", len(rows), e)
            for r in rows:
                r.attempts += 1
                r.last_error = str(e)[:500]
            await session.commit()
            return 0
        for r in rows:
            r.sent_at = func.now()
        await session.commit()
        return len(rows)


async def relay_forever() -> None:
    while True:
        sent = 0
        try:
            sent = await relay_once()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("outbox relay tick failed")
        # A full batch means there is probably more waiting; don't sleep on it.
        if sent < _BATCH:
            await asyncio.sleep(settings.OUTBOX_POLL_SECONDS)
