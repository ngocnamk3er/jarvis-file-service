# Upload and delete as sagas

A file lives in three places that cannot share a transaction: Postgres (the
tree), MinIO (the bytes), Qdrant (the search index). Upload and delete each
write to more than one of them, so each is a saga: a sequence of steps whose
state is stored in Postgres, so that a crash anywhere leaves something that
recovery can finish or undo.

## State

`file_nodes.lifecycle`: `creating` → `ready`, and `ready` → `deleting` → (row gone).
Only `ready` rows are visible to users, to search, and to the workers.
`outbox` holds messages waiting to be published.

## Upload (`repository.create_file`)

| # | Step | Where | If it fails |
|---|------|-------|-------------|
| 1 | reserve the name, row = `creating` | Postgres | nothing happened yet |
| 2 | `put_object` | MinIO | roll back (below) |
| 3 | row = `ready` **and** outbox row, one transaction | Postgres | roll back |

The row exists *before* the blob, so a blob can never exist without a row.
Rolling back = mark `deleting`, then run the delete steps. A `creating` row that
is never rolled back by its own request (the process was killed) is rolled back
by the recovery sweep once it is older than `SAGA_STALE_SECONDS`.

## Delete (`repository.delete_node`)

1. mark the node and everything under it `deleting` (committed — this is the saga's state)
2. delete its points from Qdrant
3. delete its objects from MinIO
4. delete the row

Moves only forward: 2–4 are idempotent, so a failure is *finished* by calling
`finish_delete` again (the sweep does) rather than undone.

## Outbox (`app/saga/outbox.py`)

Nothing publishes to RabbitMQ at request time. The message is inserted in the
transaction that makes it necessary; a background relay publishes unsent rows
and marks them sent only after the broker confirms. At-least-once, so consumers
must be idempotent (they are: ingest replaces a file's chunks).

## Recovery sweep (`app/saga/reconciler.py`, every `RECONCILE_INTERVAL_SECONDS`)

| Finds | Does |
|-------|------|
| `creating` older than `SAGA_STALE_SECONDS` | roll the upload back |
| `deleting` older than `SAGA_STALE_SECONDS` | finish the delete |
| `ready` + `pending` older than `PENDING_REQUEUE_SECONDS` | queue the ingest again |

Runs on one replica at a time (Postgres advisory lock).

## Looking at it in production

```sql
-- operations that did not finish
SELECT id, name, lifecycle, now() - lifecycle_updated_at AS stuck_for
FROM file_nodes WHERE lifecycle <> 'ready' ORDER BY lifecycle_updated_at;

-- messages not yet published (backlog / broker trouble)
SELECT queue, count(*), min(created_at), max(attempts), max(last_error)
FROM outbox WHERE sent_at IS NULL GROUP BY queue;
```

A few rows in either, for seconds, is normal. Rows that stay there for more than
a few minutes mean the relay or the sweep is not running (check the pod's log
for `outbox:` and `saga recovery:` lines).

## Not covered

* A file deleted while a worker is mid-embed: handled by the embedding worker
  re-checking after it writes (`jarvis-embedding-worker/app/services/embed_chunks.py`).
* Two uploads of the same name into the **root** folder can both succeed: the
  unique constraint treats `parent_id IS NULL` as distinct. Pre-existing.

## Tests

```
docker run -d --name fs-test-pg -p 55433:5432 -e POSTGRES_PASSWORD=test postgres:16-alpine
make test
```

They use real Postgres and in-memory fakes for MinIO/Qdrant/RabbitMQ, and
simulate a killed process (`Crash`, a `BaseException`) at each step.
