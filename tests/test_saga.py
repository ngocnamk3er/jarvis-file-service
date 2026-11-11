"""The upload and delete sagas, the outbox, and recovery.

Two kinds of failure are exercised, and the difference matters:

* an `Exception` — the operation fails but the process lives, so the saga's own
  compensation runs;
* `Crash` (a BaseException) — the process is killed on the spot, so only what
  was already committed survives and recovery has to do the rest.

After every scenario the same invariants are asserted (see `settled`): no row is
left in a transitional state, every file row has its blob, every blob has its
row. Those are what "consistent" means here.
"""

from datetime import timedelta

import pytest
from sqlalchemy import select, text

from app.db import connection, repository
from app.db.models import FileNode, Outbox
from app.queue import topology
from app.saga import outbox, reconciler
from tests.conftest import Crash

USER = "u1"
EVERYTHING_IS_STALE = timedelta(seconds=-1)  # "older than -1s": any row qualifies


async def rows():
    async with connection.get_sessionmaker()() as s:
        return list((await s.execute(select(FileNode))).scalars())


async def outbox_rows():
    async with connection.get_sessionmaker()() as s:
        return list((await s.execute(select(Outbox).order_by(Outbox.id))).scalars())


async def sweep():
    return {
        "creating": await reconciler.recover_stale_creating(EVERYTHING_IS_STALE),
        "deleting": await reconciler.recover_stale_deleting(EVERYTHING_IS_STALE),
    }


async def settled(world):
    """The invariants that define a consistent store."""
    rs = await rows()
    assert [r.lifecycle for r in rs if r.lifecycle != "ready"] == [], "a row is stuck mid-saga"
    keys = {r.minio_object_key for r in rs if r.type == "file"}
    assert set(world.store.objects) == keys, (
        f"blobs and rows disagree: orphan blobs={set(world.store.objects) - keys}, "
        f"rows without blob={keys - set(world.store.objects)}"
    )


# ───────────────────────────── upload ─────────────────────────────


async def test_upload_happy_path(world):
    node = await repository.create_file(USER, "/", "a.txt", b"hello", "text/plain")

    assert node["name"] == "a.txt" and node["size_bytes"] == 5
    (row,) = await rows()
    assert row.lifecycle == "ready"
    assert world.store.objects[f"{USER}/{node['id']}"] == b"hello"
    # The message is queued in the same commit that made the file visible ...
    (msg,) = await outbox_rows()
    assert msg.queue == topology.INGEST_QUEUE and msg.payload == {"file_id": node["id"]}
    assert msg.sent_at is None and world.broker.sent == []
    # ... and the relay is what publishes it.
    assert await outbox.relay_once() == 1
    assert world.broker.sent == [(topology.INGEST_QUEUE, {"file_id": node["id"]})]
    assert (await outbox_rows())[0].sent_at is not None
    await settled(world)


async def test_store_failure_leaves_nothing_behind(world):
    world.store.fail_put = RuntimeError("minio down")
    with pytest.raises(RuntimeError, match="minio down"):
        await repository.create_file(USER, "/", "a.txt", b"x", None)

    assert await rows() == [] and await outbox_rows() == []
    await settled(world)


async def test_commit_failure_removes_the_blob(world, monkeypatch):
    async def broken(_node_id):
        raise RuntimeError("postgres dropped the connection")

    monkeypatch.setattr(repository, "_finish_create", broken)
    with pytest.raises(RuntimeError, match="dropped"):
        await repository.create_file(USER, "/", "a.txt", b"x", None)

    assert world.store.objects == {}, "the blob written in step 2 must be compensated"
    assert await rows() == [] and await outbox_rows() == []


async def test_compensation_that_fails_is_recovered_later(world, monkeypatch):
    """Commit fails AND MinIO is down for the cleanup: the original code could
    only log a warning and leave an orphan nothing would ever revisit."""

    async def broken(_node_id):
        raise RuntimeError("commit failed")

    monkeypatch.setattr(repository, "_finish_create", broken)
    world.store.fail_delete = RuntimeError("minio down")
    with pytest.raises(RuntimeError, match="commit failed"):  # the *original* error, not the cleanup's
        await repository.create_file(USER, "/", "a.txt", b"x", None)

    (row,) = await rows()
    assert row.lifecycle == "deleting", "the intent to undo is recorded, so recovery can resume it"
    assert len(world.store.objects) == 1

    world.store.fail_delete = None  # MinIO is back
    assert (await sweep())["deleting"] == 1
    await settled(world)
    assert await rows() == []


@pytest.mark.parametrize("crash_at", ["reserved", "stored"])
async def test_crash_during_upload_is_rolled_back_by_recovery(world, monkeypatch, crash_at):
    if crash_at == "reserved":
        def die():
            raise Crash()
        world.store.on_put = die  # killed before a byte reaches MinIO
    else:
        async def die(_node_id):
            raise Crash()
        monkeypatch.setattr(repository, "_finish_create", die)  # killed after MinIO, before the commit

    with pytest.raises(Crash):
        await repository.create_file(USER, "/", "a.txt", b"x", None)

    # What a crash leaves: a reservation, and (for "stored") the blob it points at.
    (row,) = await rows()
    assert row.lifecycle == "creating"
    assert len(world.store.objects) == (1 if crash_at == "stored" else 0)

    assert (await sweep())["creating"] == 1
    assert await rows() == []
    await settled(world)  # no orphan blob: the row existed before the blob did


async def test_crash_after_commit_does_not_lose_the_message(world):
    """The hole the outbox closes: committed, then the process dies before it
    could publish. The message is already in the database."""
    node = await repository.create_file(USER, "/", "a.txt", b"x", None)
    # (the process dies here; the relay never ran)
    assert world.broker.sent == []

    assert await outbox.relay_once() == 1  # next process, next tick
    assert world.broker.sent == [(topology.INGEST_QUEUE, {"file_id": node["id"]})]
    await settled(world)


async def test_a_reserved_upload_is_invisible_and_holds_its_name(world):
    def die():
        raise Crash()

    world.store.on_put = die
    with pytest.raises(Crash):
        await repository.create_file(USER, "/", "a.txt", b"x", None)

    assert await repository.list_children(USER, "/") == []
    assert await repository.resolve_path(USER, "/a.txt") is None
    with pytest.raises(ValueError, match="already exists"):  # the name is taken while it is in flight
        await repository.create_file(USER, "/", "a.txt", b"y", None)


async def test_recovery_leaves_a_fresh_upload_alone(world):
    def die():
        raise Crash()

    world.store.on_put = die
    with pytest.raises(Crash):
        await repository.create_file(USER, "/", "a.txt", b"x", None)

    # With the real threshold, a row this young is an upload still in flight.
    assert await reconciler.recover_stale_creating(timedelta(minutes=10)) == 0
    assert len(await rows()) == 1


async def test_upload_reaped_while_in_flight_does_not_leave_a_blob(world, monkeypatch):
    """Recovery wrongly judges a slow upload abandoned and removes its row; the
    upload then finishes writing. It must notice and clean up after itself."""
    real_finish = repository._finish_create

    async def finish_after_row_vanished(node_id):
        async with connection.get_sessionmaker()() as s:  # what the sweep would have done
            await s.execute(text("DELETE FROM file_nodes WHERE id = :i"), {"i": node_id})
            await s.commit()
        return await real_finish(node_id)

    monkeypatch.setattr(repository, "_finish_create", finish_after_row_vanished)
    with pytest.raises(RuntimeError, match="cancelled"):
        await repository.create_file(USER, "/", "a.txt", b"x", None)

    assert world.store.objects == {} and await rows() == []
    assert await outbox_rows() == []


async def test_concurrent_uploads_of_one_name_have_one_winner(world):
    import asyncio

    folder = await repository.create_folder(USER, "/", "docs")
    results = await asyncio.gather(
        *[repository.create_file(USER, "/docs", "same.txt", bytes([i]), None) for i in range(4)],
        return_exceptions=True,
    )
    winners = [r for r in results if isinstance(r, dict)]
    losers = [r for r in results if isinstance(r, ValueError)]
    assert len(winners) == 1 and len(losers) == 3, results
    assert len(world.store.objects) == 1, "a loser must not have written anything"
    assert folder["id"]
    await settled(world)


# ───────────────────────────── delete ─────────────────────────────


async def _tree(world):
    folder = await repository.create_folder(USER, "/", "docs")
    sub = await repository.create_folder(USER, "/docs", "sub")
    a = await repository.create_file(USER, "/docs", "a.txt", b"a", None)
    b = await repository.create_file(USER, "/docs/sub", "b.txt", b"b", None)
    keep = await repository.create_file(USER, "/", "keep.txt", b"k", None)
    return folder, sub, a, b, keep


async def test_delete_removes_everything(world):
    folder, _, a, b, keep = await _tree(world)
    await repository.delete_node(USER, folder["id"])

    assert [r.name for r in await rows()] == ["keep.txt"]
    assert sorted(world.index.deleted) == sorted([a["id"], b["id"]])
    assert list(world.store.objects) == [f"{USER}/{keep['id']}"]
    await settled(world)


@pytest.mark.parametrize("failing_step", ["index", "blobs"])
async def test_delete_is_hidden_at_once_and_finished_by_recovery(world, failing_step):
    folder, _, a, b, keep = await _tree(world)
    if failing_step == "index":
        world.index.crash_on_delete = True
    else:
        world.store.fail_delete = Crash()

    with pytest.raises(Crash):  # the process dies partway through the cleanup
        await repository.delete_node(USER, folder["id"])

    # From the moment the intent committed, the user sees it gone ...
    assert [n["name"] for n in await repository.list_children(USER, "/")] == ["keep.txt"]
    assert await repository.resolve_path(USER, "/docs/a.txt") is None
    # ... while the rows and (maybe) blobs that remain are all marked, not lost.
    assert {r.lifecycle for r in await rows() if r.name != "keep.txt"} == {"deleting"}

    world.index.crash_on_delete = False
    world.store.fail_delete = None
    assert (await sweep())["deleting"] == 1  # one root: the folder; its subtree goes with it
    await settled(world)
    assert [r.name for r in await rows()] == ["keep.txt"]
    assert {a["id"], b["id"]} <= set(world.index.deleted)


async def test_recovery_is_idempotent(world):
    folder, *_ = await _tree(world)
    world.index.crash_on_delete = True
    with pytest.raises(Crash):
        await repository.delete_node(USER, folder["id"])
    world.index.crash_on_delete = False

    await sweep()
    again = await sweep()  # nothing left: a second pass changes nothing and does not fail
    assert again == {"creating": 0, "deleting": 0}
    await settled(world)


async def test_nothing_can_be_added_under_a_folder_being_deleted(world):
    folder, *_ = await _tree(world)
    world.index.crash_on_delete = True
    with pytest.raises(Crash):
        await repository.delete_node(USER, folder["id"])

    with pytest.raises(ValueError, match="Parent folder not found"):
        await repository.create_file(USER, "/docs", "late.txt", b"x", None)


# ───────────────────────────── outbox ─────────────────────────────


async def test_broker_down_delays_the_message_it_does_not_lose_it(world):
    node = await repository.create_file(USER, "/", "a.txt", b"x", None)
    world.broker.down = ConnectionError("rabbitmq unreachable")

    assert await outbox.relay_once() == 0
    (msg,) = await outbox_rows()
    assert msg.sent_at is None and msg.attempts == 1 and "unreachable" in msg.last_error

    world.broker.down = None  # broker is back
    assert await outbox.relay_once() == 1
    assert world.broker.sent == [(topology.INGEST_QUEUE, {"file_id": node["id"]})]
    assert (await outbox_rows())[0].sent_at is not None


async def test_a_message_is_not_published_twice_once_sent(world):
    await repository.create_file(USER, "/", "a.txt", b"x", None)
    assert await outbox.relay_once() == 1
    assert await outbox.relay_once() == 0
    assert len(world.broker.sent) == 1


async def test_asking_twice_for_an_unsent_ingest_queues_one(world):
    node = await repository.create_file(USER, "/", "a.txt", b"x", None)
    async with connection.get_sessionmaker()() as s:
        await repository._enqueue_ingest(s, node["id"])
        await repository._enqueue_ingest(s, node["id"])
        await s.commit()
    assert len(await outbox_rows()) == 1

    await outbox.relay_once()  # sent: a new request is a new message
    async with connection.get_sessionmaker()() as s:
        await repository._enqueue_ingest(s, node["id"])
        await s.commit()
    assert len(await outbox_rows()) == 2


async def test_reindex_queues_through_the_outbox(world):
    a = await repository.create_file(USER, "/", "a.txt", b"a", None)
    b = await repository.create_file(USER, "/", "b.txt", b"b", None)
    await outbox.relay_once()  # the original ingests are out
    async with connection.get_sessionmaker()() as s:
        await s.execute(text("UPDATE file_nodes SET indexing_status='failed', attempt_count=3, error_stage='embedding'"))
        await s.commit()

    assert await repository.reindex_files(USER) == 2
    for r in await rows():
        assert (r.indexing_status, r.attempt_count, r.error_stage) == ("pending", 0, None)
    assert {m.payload["file_id"] for m in await outbox_rows() if m.sent_at is None} == {a["id"], b["id"]}


# ─────────────────────── lost-message recovery ───────────────────────


async def test_a_file_whose_message_was_lost_is_queued_again(world):
    node = await repository.create_file(USER, "/", "a.txt", b"x", None)
    await outbox.relay_once()  # sent ... and then lost (broker restart, purged queue)

    assert await reconciler.requeue_stuck_pending(EVERYTHING_IS_STALE) == 1
    unsent = [m for m in await outbox_rows() if m.sent_at is None]
    assert [m.payload["file_id"] for m in unsent] == [node["id"]]
    # It does not pile up while the pipeline is down: the clock was restarted.
    assert await reconciler.requeue_stuck_pending(timedelta(minutes=15)) == 0


async def test_only_stuck_pending_files_are_requeued(world):
    done = await repository.create_file(USER, "/", "done.txt", b"x", None)
    failed = await repository.create_file(USER, "/", "failed.txt", b"x", None)
    await outbox.relay_once()
    async with connection.get_sessionmaker()() as s:
        await s.execute(text("UPDATE file_nodes SET indexing_status='done' WHERE id=:i"), {"i": done["id"]})
        await s.execute(text("UPDATE file_nodes SET indexing_status='failed' WHERE id=:i"), {"i": failed["id"]})
        await s.commit()

    assert await reconciler.requeue_stuck_pending(EVERYTHING_IS_STALE) == 0  # failed is a decision, not a loss


# ───────────────────────────── sweep ─────────────────────────────


async def test_only_one_replica_sweeps_at_a_time(world):
    async with connection.get_engine().connect() as other:
        await other.execute(text("SELECT pg_advisory_lock(:k)"), {"k": reconciler._SWEEP_LOCK_KEY})
        try:
            assert await reconciler.sweep_once() is None  # another replica holds it
        finally:
            await other.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": reconciler._SWEEP_LOCK_KEY})
            await other.commit()
    assert await reconciler.sweep_once() == {"creating": 0, "deleting": 0, "pending": 0}
