import asyncio
import logging
from uuid import uuid4

from sqlalchemy import select, delete, or_, update, func, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.connection import get_sessionmaker
from app.db.models import FileNode, Outbox
from app.queue import topology
from app.storage import minio_client

logger = logging.getLogger(__name__)


def _node_dict(n: FileNode) -> dict:
    return {
        "id": n.id,
        "user_id": n.user_id,
        "parent_id": n.parent_id,
        "name": n.name,
        "type": n.type,
        "mime_type": n.mime_type,
        "size_bytes": n.size_bytes,
        "indexing_status": n.indexing_status,
        "error_stage": n.error_stage,
        "error_message": n.error_message,
        "attempt_count": n.attempt_count,
        "created_at": n.created_at,
        "updated_at": n.updated_at,
    }


def _visible():
    """Rows a user can see, open, search or rename. `creating` and `deleting`
    rows are saga bookkeeping (see create_file / delete_node): present so a
    crash leaves something recovery can act on, invisible to everything else.
    The one query that must still see them is _check_name_free — a name that
    is reserved by an upload in progress is taken."""
    return FileNode.lifecycle == "ready"


def _split_path(path: str) -> list[str]:
    return [p for p in path.strip("/").split("/") if p]


async def _resolve_folder(session: AsyncSession, user_id: str, path: str) -> FileNode | None:
    """Resolve a "/a/b/c" path to its FileNode, walking one folder segment at
    a time from the root. Returns None for the root itself ("/" or "") — it
    has no row of its own, since parent_id=None already means "root" for
    every top-level node. Also returns None if any segment doesn't exist or
    isn't a folder; callers distinguish "root" from "not found" by checking
    whether `path` was non-empty."""
    parts = _split_path(path)
    parent_id: str | None = None
    node: FileNode | None = None
    for part in parts:
        result = await session.execute(
            select(FileNode).where(
                FileNode.user_id == user_id,
                # SQLAlchemy's `==` special-cases None into "IS NULL", so this
                # works for both a root-level lookup (parent_id=None) and a
                # nested one.
                FileNode.parent_id == parent_id,
                FileNode.name == part,
                FileNode.type == "folder",
                _visible(),
            )
        )
        node = result.scalar_one_or_none()
        if node is None:
            return None
        parent_id = node.id
    return node


async def _resolve_node(session: AsyncSession, user_id: str, path: str) -> FileNode | None:
    """Like _resolve_folder, but the last path segment may be a file too —
    used by the read_file/grep_files agent tools' `path` argument."""
    parts = _split_path(path)
    if not parts:
        return None
    *parent_parts, last = parts
    parent_id: str | None = None
    if parent_parts:
        parent = await _resolve_folder(session, user_id, "/".join(parent_parts))
        if parent is None:
            return None
        parent_id = parent.id
    result = await session.execute(
        select(FileNode).where(
            FileNode.user_id == user_id,
            FileNode.parent_id == parent_id,
            FileNode.name == last,
            _visible(),
        )
    )
    return result.scalar_one_or_none()


async def _check_name_free(
    session: AsyncSession, user_id: str, parent_id: str | None, name: str, exclude_id: str | None = None
) -> None:
    stmt = select(FileNode).where(
        FileNode.user_id == user_id,
        FileNode.parent_id == parent_id,
        FileNode.name == name,
    )
    if exclude_id is not None:
        stmt = stmt.where(FileNode.id != exclude_id)
    result = await session.execute(stmt)
    if result.scalar_one_or_none() is not None:
        raise ValueError(f"'{name}' already exists in that folder")


async def _resolve_parent_or_raise(session: AsyncSession, user_id: str, parent_path: str) -> str | None:
    if not _split_path(parent_path):
        return None
    parent = await _resolve_folder(session, user_id, parent_path)
    if parent is None:
        raise ValueError(f"Parent folder not found: {parent_path}")
    return parent.id


async def create_folder(user_id: str, parent_path: str, name: str) -> dict:
    async with get_sessionmaker()() as session:
        parent_id = await _resolve_parent_or_raise(session, user_id, parent_path)
        await _check_name_free(session, user_id, parent_id, name)

        node = FileNode(id=str(uuid4()), user_id=user_id, parent_id=parent_id, name=name, type="folder")
        session.add(node)
        await session.commit()
        await session.refresh(node)
        return _node_dict(node)


async def list_children(user_id: str, path: str) -> list[dict]:
    async with get_sessionmaker()() as session:
        parent_id = await _resolve_parent_or_raise(session, user_id, path)
        result = await session.execute(
            select(FileNode)
            .where(FileNode.user_id == user_id, FileNode.parent_id == parent_id, _visible())
            .order_by(FileNode.type.desc(), FileNode.name)  # folders first, then alphabetical
        )
        return [_node_dict(n) for n in result.scalars()]


async def _enqueue_ingest(session: AsyncSession, file_id: str) -> None:
    """Queue one ingest message, inside the caller's transaction. A second
    request for the same file while the first is still unsent collapses into
    it (the unique index on unsent dedupe keys), so a retry or the recovery
    sweep never piles up copies."""
    await session.execute(
        pg_insert(Outbox)
        .values(queue=topology.INGEST_QUEUE, payload={"file_id": file_id}, dedupe_key=f"ingest:{file_id}")
        .on_conflict_do_nothing(index_elements=["dedupe_key"], index_where=text("sent_at IS NULL"))
    )


async def create_file(
    user_id: str, parent_path: str, name: str, content: bytes, mime_type: str | None
) -> dict:
    """Upload, as a saga whose state lives in the database.

    MinIO and Postgres cannot share a transaction, so "the file exists" is two
    writes that can fail between each other. The order below is what makes
    every failure recoverable — the row exists before the first thing that
    needs cleaning up does:

      1. reserve   INSERT the row as `creating`           (Postgres, committed)
      2. store     put_object                             (MinIO)
      3. publish   `ready` + outbox row, ONE transaction  (Postgres)

    Any failure in 2 or 3 — an exception here, or the process dying outright —
    leaves a `creating` row, which is all recovery needs: app/saga/
    reconciler.py rolls it back (deletes the blob, then the row) once it is
    stale. A blob can therefore never exist without a row pointing at it,
    which the old order (blob first, row second) could not promise.

    Rolled back rather than forward on purpose: a client that saw an error will
    retry the upload, and a retry should not meet its own half-finished
    ghost as "already exists".
    """
    node_id = str(uuid4())
    object_key = f"{user_id}/{node_id}"

    # 1. reserve — also claims the name, so a concurrent upload of the same
    # name fails here, before it writes a byte.
    async with get_sessionmaker()() as session:
        parent_id = await _resolve_parent_or_raise(session, user_id, parent_path)
        await _check_name_free(session, user_id, parent_id, name)
        session.add(
            FileNode(
                id=node_id, user_id=user_id, parent_id=parent_id, name=name, type="file",
                mime_type=mime_type, size_bytes=len(content), minio_object_key=object_key,
                lifecycle="creating",
            )
        )
        try:
            await session.commit()
        except IntegrityError as e:  # lost a race for the name
            raise ValueError(f"'{name}' already exists in that folder") from e

    # 2. store. Blocking SDK call — off the event loop (see minio_client's docstring).
    try:
        await asyncio.to_thread(minio_client.put_object, object_key, content, mime_type, name)
    except Exception:
        await _abort_create(node_id)
        raise

    # 3. publish: the row becomes visible and its ingest message is queued in
    # the same commit — there is no state where one exists without the other.
    try:
        committed = await _finish_create(node_id)
    except Exception:
        await _abort_create(node_id)
        raise
    if not committed:
        # Recovery judged this upload abandoned and removed its row while the
        # bytes were still on their way. The blob is ours to remove.
        await _abort_create(node_id, object_key=object_key)
        raise RuntimeError("Upload took too long and was cancelled; please try again")

    async with get_sessionmaker()() as session:
        node = (await session.execute(select(FileNode).where(FileNode.id == node_id))).scalar_one()
        return _node_dict(node)


async def _finish_create(node_id: str) -> bool:
    """creating -> ready, plus the ingest message, in one transaction. False if
    the row was no longer `creating` (already finished, or rolled back by
    recovery) — nothing is changed in that case."""
    async with get_sessionmaker()() as session:
        result = await session.execute(
            update(FileNode)
            .where(FileNode.id == node_id, FileNode.lifecycle == "creating")
            .values(lifecycle="ready", lifecycle_updated_at=func.now())
        )
        if result.rowcount == 0:
            await session.rollback()
            return False
        await _enqueue_ingest(session, node_id)
        await session.commit()
        return True


async def _abort_create(node_id: str, object_key: str | None = None) -> None:
    """Compensation for a failed upload: record the intent to undo it, then
    undo it.

    The intent is recorded first (`creating` -> `deleting`) because the undo
    itself can fail — MinIO down, the process killed halfway — and a row
    marked `deleting` is something the recovery sweep resumes, where a row
    still marked `creating` would only ever be judged by its age. Never
    raises: the caller is already propagating the original error, and a
    failing cleanup must not replace it. Whatever could not be cleaned now is
    left for the sweep.
    """
    try:
        async with get_sessionmaker()() as session:
            await session.execute(
                update(FileNode)
                .where(FileNode.id == node_id, FileNode.lifecycle == "creating")
                .values(lifecycle="deleting", lifecycle_updated_at=func.now())
            )
            await session.commit()
        await finish_delete(node_id)
    except Exception:
        logger.warning(
            "Could not roll back upload %s now; recovery will finish it", node_id, exc_info=True
        )
    if object_key is not None:
        try:
            await asyncio.to_thread(minio_client.delete_object, object_key)
        except Exception:
            logger.warning("Could not remove orphaned object %s", object_key, exc_info=True)


async def get_content_ref(user_id: str, node_id: str) -> dict | None:
    """Ownership-checked accessor for GET /nodes/{id}/content — unlike
    get_file_for_ingest (internal/trusted, no user_id filter), this is
    reached from a user-facing request, so it must verify the caller owns
    the node before handing back the MinIO object key to read."""
    async with get_sessionmaker()() as session:
        result = await session.execute(
            select(FileNode).where(
                FileNode.id == node_id, FileNode.user_id == user_id, FileNode.type == "file", _visible()
            )
        )
        node = result.scalar_one_or_none()
        if node is None:
            return None
        return {"name": node.name, "mime_type": node.mime_type, "minio_object_key": node.minio_object_key}


async def get_display_path(node_id: str) -> str:
    """Walks parent_id up to the root, for the Qdrant payload's `path` field
    (so search_files results can cite a human-readable location)."""
    async with get_sessionmaker()() as session:
        parts: list[str] = []
        current_id: str | None = node_id
        while current_id is not None:
            result = await session.execute(select(FileNode).where(FileNode.id == current_id))
            node = result.scalar_one_or_none()
            if node is None:
                break
            parts.append(node.name)
            current_id = node.parent_id
        return "/" + "/".join(reversed(parts))


async def get_node(user_id: str, node_id: str) -> dict | None:
    async with get_sessionmaker()() as session:
        result = await session.execute(
            select(FileNode).where(FileNode.id == node_id, FileNode.user_id == user_id, _visible())
        )
        node = result.scalar_one_or_none()
        if node is None:
            return None
        d = _node_dict(node)
        d["extracted_text"] = node.extracted_text
        return d


async def resolve_path(user_id: str, path: str) -> dict | None:
    """Turns a "/a/b.txt"-style path into a node — what read_file/grep_files
    (agent tools) use, since they only have a path string, not an id."""
    async with get_sessionmaker()() as session:
        node = await _resolve_node(session, user_id, path)
        if node is None:
            return None
        d = _node_dict(node)
        d["extracted_text"] = node.extracted_text
        return d


async def rename_or_move(user_id: str, node_id: str, name: str | None, parent_path: str | None) -> dict:
    async with get_sessionmaker()() as session:
        result = await session.execute(
            select(FileNode).where(FileNode.id == node_id, FileNode.user_id == user_id, _visible())
        )
        node = result.scalar_one_or_none()
        if node is None:
            raise ValueError("Not found")

        new_parent_id = node.parent_id
        if parent_path is not None:
            new_parent_id = await _resolve_parent_or_raise(session, user_id, parent_path)
        new_name = name if name is not None else node.name

        await _check_name_free(session, user_id, new_parent_id, new_name, exclude_id=node_id)

        node.parent_id = new_parent_id
        node.name = new_name
        await session.commit()
        await session.refresh(node)
        return _node_dict(node)


async def _collect_descendants(session: AsyncSession, node_id: str) -> list[FileNode]:
    """BFS over parent_id — every node (folder or file) under node_id, not
    including node_id itself. Shared by delete_node (needs MinIO object keys
    before the Postgres cascade fires — ON DELETE CASCADE knows nothing about
    MinIO) and search_grep (needs the id set to scope a subtree search)."""
    all_nodes: list[FileNode] = []
    frontier = [node_id]
    while frontier:
        result = await session.execute(select(FileNode).where(FileNode.parent_id.in_(frontier)))
        children = list(result.scalars())
        frontier = [c.id for c in children]
        all_nodes.extend(children)
    return all_nodes


async def delete_node(user_id: str, node_id: str) -> None:
    """Delete, as a saga that only ever moves forward.

      1. mark      `deleting` on the node and everything under it   (committed)
      2. index     remove its points from Qdrant
      3. blobs     remove its objects from MinIO
      4. row       delete the Postgres row (cascades to descendants)

    Step 1 is the saga's state. From the moment it commits the files are gone
    as far as any user or search is concerned, and the remaining steps are
    cleanup that is allowed to take a while and to be retried: each is
    idempotent (removing something already gone is a no-op), so a failure or a
    crash anywhere in 2-4 is finished by finish_delete() — called again from
    the recovery sweep — rather than undone. Nothing here has to be
    compensated, because nothing is ever half-done in a way that cannot be
    finished.
    """
    async with get_sessionmaker()() as session:
        result = await session.execute(
            select(FileNode).where(FileNode.id == node_id, FileNode.user_id == user_id, _visible())
        )
        node = result.scalar_one_or_none()
        if node is None:
            return
        ids = [node.id] + [d.id for d in await _collect_descendants(session, node_id)]
        await session.execute(
            update(FileNode)
            .where(FileNode.id.in_(ids))
            .values(lifecycle="deleting", lifecycle_updated_at=func.now())
        )
        await session.commit()

    await finish_delete(node_id)


async def finish_delete(node_id: str) -> None:
    """Steps 2-4 of delete_node for a node already marked `deleting`.
    Idempotent, and safe to call on a node that is already gone."""
    async with get_sessionmaker()() as session:
        root = (await session.execute(select(FileNode).where(FileNode.id == node_id))).scalar_one_or_none()
        if root is None:
            return
        nodes = [root] + await _collect_descendants(session, node_id)
        object_keys = [n.minio_object_key for n in nodes if n.minio_object_key]
        file_ids = [n.id for n in nodes if n.type == "file"]

    if settings.EMBEDDING_API_KEY:
        # Local import: keeps a hard Qdrant dependency out of this function
        # for deployments with no embedding key — nothing was ever embedded,
        # so there's nothing in Qdrant to clean up.
        from app.search import vector_store

        for file_id in file_ids:
            await asyncio.to_thread(vector_store.delete_by_file_id, file_id)

    for key in object_keys:
        await asyncio.to_thread(minio_client.delete_object, key)

    async with get_sessionmaker()() as session:
        await session.execute(delete(FileNode).where(FileNode.id == node_id))
        await session.commit()


async def search_grep(user_id: str, query: str, path: str = "/", limit: int = 50) -> list[dict]:
    """ILIKE over name + extracted_text, optionally scoped to the subtree
    rooted at `path`. No Qdrant/embeddings involved — this is the plain
    keyword-search half of hybrid search; see search_vector (phase 3) for
    the semantic half."""
    async with get_sessionmaker()() as session:
        scope_ids: list[str] | None = None
        if _split_path(path):
            node = await _resolve_node(session, user_id, path)
            if node is None:
                raise ValueError(f"Path not found: {path}")
            if node.type == "file":
                scope_ids = [node.id]
            else:
                scope_ids = [node.id] + [d.id for d in await _collect_descendants(session, node.id)]

        stmt = select(FileNode).where(
            FileNode.user_id == user_id,
            FileNode.type == "file",
            _visible(),
            or_(FileNode.name.ilike(f"%{query}%"), FileNode.extracted_text.ilike(f"%{query}%")),
        )
        if scope_ids is not None:
            stmt = stmt.where(FileNode.id.in_(scope_ids))
        result = await session.execute(stmt.order_by(FileNode.name).limit(limit))
        matches = list(result.scalars())

    # Display path per match — grep_files' main value over a bare listing is
    # telling the caller *where* a hit lives. Result sets are capped at
    # `limit`, so the extra per-match round trip stays cheap.
    out = []
    for n in matches:
        d = _node_dict(n)
        d["path"] = await get_display_path(n.id)
        out.append(d)
    return out


async def set_indexing_status(node_id: str, status: str) -> None:
    async with get_sessionmaker()() as session:
        await session.execute(
            update(FileNode)
            .where(FileNode.id == node_id)
            .values(indexing_status=status, stage_started_at=func.now())
        )
        await session.commit()


async def set_extracted_text(node_id: str, text: str) -> None:
    async with get_sessionmaker()() as session:
        await session.execute(update(FileNode).where(FileNode.id == node_id).values(extracted_text=text))
        await session.commit()


async def reindex_files(user_id: str | None = None, batch_size: int = 200) -> int:
    """Puts files back at the front of the pipeline — POST /files/reindex, for
    after an embedding-model change or to recover failed rows. Each file is
    reset to `pending` and its ingest message queued through the outbox in the
    same transaction, so a file is never left reset with no message to run it.
    Clears the previous run's error/attempt state so a row that failed last
    time doesn't start its new attempts already at the DLQ threshold. Returns
    how many files were queued.
    """
    async with get_sessionmaker()() as session:
        stmt = select(FileNode.id).where(FileNode.type == "file", _visible())
        if user_id is not None:
            stmt = stmt.where(FileNode.user_id == user_id)
        ids = [row[0] for row in await session.execute(stmt)]

    for i in range(0, len(ids), batch_size):
        batch = ids[i : i + batch_size]
        async with get_sessionmaker()() as session:
            await session.execute(
                update(FileNode)
                .where(FileNode.id.in_(batch), _visible())
                .values(
                    indexing_status="pending",
                    attempt_count=0,
                    error_stage=None,
                    error_message=None,
                    stage_started_at=func.now(),
                )
            )
            for file_id in batch:
                await _enqueue_ingest(session, file_id)
            await session.commit()
    return len(ids)
