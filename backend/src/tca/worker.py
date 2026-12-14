"""arq worker: `arq tca.worker.WorkerSettings`."""

import asyncio

from arq.connections import RedisSettings

from tca.db import init_db
from tca.execution import execute_run
from tca.settings import settings


async def run_job(_ctx: dict, run_id: int) -> str:
    # Playwright's sync API and the ONNX model are blocking; keep them off the event loop.
    return await asyncio.to_thread(execute_run, run_id)


async def startup(_ctx: dict) -> None:
    init_db()


class WorkerSettings:
    functions = [run_job]
    on_startup = startup
    redis_settings = RedisSettings.from_dsn(settings.redis_url or "redis://localhost:6379")
    job_timeout = 3600
    max_jobs = 1  # one browser run at a time for now
