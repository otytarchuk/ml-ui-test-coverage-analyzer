from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from tca import __version__
from tca.api.routers import analytics, projects, review, runs, trace
from tca.db import init_db
from tca.settings import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    app.state.arq = None
    if settings.redis_url:
        from arq import create_pool
        from arq.connections import RedisSettings

        app.state.arq = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    yield
    if app.state.arq is not None:
        await app.state.arq.aclose()


app = FastAPI(title="ML UI Test Coverage Analyzer", version=__version__, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(projects.router)
app.include_router(runs.router)
app.include_router(review.router)
app.include_router(trace.router)
app.include_router(analytics.router)

settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
app.mount("/api/artifacts", StaticFiles(directory=settings.artifacts_dir), name="artifacts")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}
