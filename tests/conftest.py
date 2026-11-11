"""Test harness for the upload/delete sagas.

Needs a real Postgres — the point is to exercise transactions, partial unique
indexes, FOR UPDATE SKIP LOCKED and advisory locks, none of which a mock
reproduces. MinIO, Qdrant and RabbitMQ are replaced by in-memory fakes that can
be told to fail, or to "kill the process".

    docker run -d --name fs-test-pg -p 55433:5432 -e POSTGRES_PASSWORD=test postgres:16-alpine
    make test
"""

import os

os.environ.setdefault("DATABASE_URL", "postgresql://postgres:test@127.0.0.1:55433/postgres")
os.environ["EMBEDDING_API_KEY"] = "test-key"  # makes delete_node clean Qdrant too

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import pytest_asyncio  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from sqlalchemy import text  # noqa: E402

from app.db import connection  # noqa: E402
from app.queue import publisher  # noqa: E402
from app.search import vector_store  # noqa: E402
from app.storage import minio_client  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class Crash(BaseException):
    """The process is killed here. A BaseException on purpose: the saga's own
    `except Exception` compensation must NOT run, exactly as it would not for a
    SIGKILL — whatever has been committed is all that is left."""


class FakeStore:
    """MinIO."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.fail_put: Exception | None = None
        self.fail_delete: Exception | None = None
        self.on_put = None  # called at the start of every put

    def put_object(self, key, content, content_type, filename):
        if self.on_put:
            self.on_put()
        if self.fail_put:
            raise self.fail_put
        self.objects[key] = content

    def delete_object(self, key):
        if self.fail_delete:
            raise self.fail_delete
        self.objects.pop(key, None)  # removing a missing key is a no-op, as in MinIO


class FakeIndex:
    """Qdrant: only what the sagas call."""

    def __init__(self):
        self.deleted: list[str] = []
        self.crash_on_delete = False

    def delete_by_file_id(self, file_id):
        if self.crash_on_delete:
            raise Crash()
        self.deleted.append(file_id)


class FakeBroker:
    """RabbitMQ, as publisher.publish_messages sees it."""

    def __init__(self):
        self.sent: list[tuple[str, dict]] = []
        self.down: Exception | None = None

    def publish_messages(self, messages):
        if self.down:
            raise self.down
        self.sent.extend(messages)


@pytest.fixture(scope="session", autouse=True)
def _migrated():
    """Run the real migrations against a clean schema — this is also the test
    that 0003 applies, and reverses, cleanly."""
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    try:
        command.downgrade(cfg, "base")
    except Exception:
        pass
    try:
        command.upgrade(cfg, "head")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no Postgres reachable for saga tests ({e.__class__.__name__}) — see tests/conftest.py")
    yield


@pytest_asyncio.fixture
async def db():
    connection.init_db()
    async with connection.get_engine().begin() as conn:
        await conn.execute(text("TRUNCATE file_nodes, outbox RESTART IDENTITY CASCADE"))
    yield
    await connection.close_db()


@pytest.fixture
def store(monkeypatch):
    s = FakeStore()
    monkeypatch.setattr(minio_client, "put_object", s.put_object)
    monkeypatch.setattr(minio_client, "delete_object", s.delete_object)
    return s


@pytest.fixture
def index(monkeypatch):
    i = FakeIndex()
    monkeypatch.setattr(vector_store, "delete_by_file_id", i.delete_by_file_id)
    return i


@pytest.fixture
def broker(monkeypatch):
    b = FakeBroker()
    monkeypatch.setattr(publisher, "publish_messages", b.publish_messages)
    return b


@pytest.fixture
def world(db, store, index, broker):
    """Everything wired up; tests take the pieces they care about."""
    return type("World", (), {"store": store, "index": index, "broker": broker})()
