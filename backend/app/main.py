"""FastAPI application entrypoint for ChronoGym — Keenable RL Studio."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api import billing, health, rl
from app.clients.creem import CreemClient
from app.clients.keenable import KeenableClient
from app.clients.llm import LLMClient
from app.config import Settings, get_settings
from app.rl.anticheat import AntiCheatAuditor
from app.rl.environment import TimeLockedEnvManager
from app.rl.forge import RLTaskForge
from app.rl.sanitizer import PreRLSanitizer
from app.rl.storage import RLStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


def create_app(
    *,
    settings: Settings | None = None,
    keenable_client: KeenableClient | None = None,
    llm_client: LLMClient | None = None,
    creem_client: CreemClient | None = None,
    rl_store: RLStore | None = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        keenable = keenable_client or KeenableClient(cfg)
        llm = llm_client or LLMClient(cfg)
        creem = creem_client or CreemClient(cfg)

        rstore = rl_store or RLStore(cfg.rl_database_path)
        await rstore.init()

        rl_forge = RLTaskForge(
            settings=cfg,
            keenable=keenable,
            llm=llm,
            creem=creem,
            store=rstore,
        )
        rl_auditor = AntiCheatAuditor(
            settings=cfg,
            keenable=keenable,
            llm=llm,
            creem=creem,
            store=rstore,
        )
        rl_env = TimeLockedEnvManager(
            keenable=keenable,
            llm=llm,
            store=rstore,
            auditor=rl_auditor,
        )
        rl_sanitizer = PreRLSanitizer(
            keenable=keenable,
            llm=llm,
            store=rstore,
        )

        app.state.settings = cfg
        app.state.keenable = keenable
        app.state.llm = llm
        app.state.creem = creem
        app.state.rl_store = rstore
        app.state.rl_forge = rl_forge
        app.state.rl_auditor = rl_auditor
        app.state.rl_env = rl_env
        app.state.rl_sanitizer = rl_sanitizer
        try:
            yield
        finally:
            if keenable_client is None:
                await keenable.aclose()
            if llm_client is None:
                await llm.aclose()
            if creem_client is None:
                await creem.aclose()

    app = FastAPI(
        title="ChronoGym — Keenable RL Studio API",
        version="0.2.0",
        description=(
            "Prompt-to-RL-Dataset Forge, Pre-RL Injection & Hygiene Gate, "
            "Time-Locked Keenable Training Environment Proxy, and Dual-Era Anti-Cheat Trajectory Auditor."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(rl.router)
    app.include_router(billing.router)

    if FRONTEND_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_frontend() -> FileResponse:
            return FileResponse(FRONTEND_DIR / "index.html")

    return app


app = create_app()
