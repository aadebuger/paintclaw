"""PaintClaw FastAPI application."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from paintclaw.config import get_settings
from paintclaw.providers.registry import build_registry
from paintclaw.router import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
log = logging.getLogger("paintclaw")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    log.info("PaintClaw starting — default model=%s", settings.paintclaw_default_model)
    registry = build_registry()
    await registry.load_all()
    app.state.registry = registry
    try:
        yield
    finally:
        log.info("PaintClaw shutting down")
        await registry.unload_all()


app = FastAPI(
    title="PaintClaw",
    version="0.1.0",
    description="OpenAI-compatible image generation gateway.",
    lifespan=lifespan,
)
app.include_router(router)


if __name__ == "__main__":
    import uvicorn

    s = get_settings()
    uvicorn.run(
        "paintclaw.main:app",
        host=s.paintclaw_host,
        port=s.paintclaw_port,
        log_level=s.paintclaw_log_level,
    )
