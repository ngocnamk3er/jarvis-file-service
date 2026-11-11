import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.core.config import settings
from app.api.v1.router import router as api_v1_router
from app.db.connection import init_db, close_db
from app.saga import outbox, reconciler


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    background = []
    if settings.SAGA_BACKGROUND_ENABLED:
        # The outbox relay publishes queued messages; the sweep finishes or
        # undoes uploads and deletes that were interrupted. See app/saga/.
        background = [
            asyncio.create_task(outbox.relay_forever(), name="outbox-relay"),
            asyncio.create_task(reconciler.sweep_forever(), name="saga-sweep"),
        ]
    yield
    for task in background:
        task.cancel()
    await asyncio.gather(*background, return_exceptions=True)
    await close_db()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.include_router(api_v1_router, prefix=settings.API_PREFIX)


@app.get("/")
async def root():
    return {"message": f"Welcome to {settings.APP_NAME}"}
