"""FastAPI dependency helpers reading shared ChronoGym services from app.state."""

from __future__ import annotations

from fastapi import Request

from app.clients.creem import CreemClient
from app.config import Settings
from app.rl.anticheat import AntiCheatAuditor
from app.rl.environment import TimeLockedEnvManager
from app.rl.forge import RLTaskForge
from app.rl.sanitizer import PreRLSanitizer
from app.rl.storage import RLStore


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_creem_client(request: Request) -> CreemClient:
    return request.app.state.creem


def get_rl_store(request: Request) -> RLStore:
    return request.app.state.rl_store


def get_rl_forge(request: Request) -> RLTaskForge:
    return request.app.state.rl_forge


def get_rl_env(request: Request) -> TimeLockedEnvManager:
    return request.app.state.rl_env


def get_rl_auditor(request: Request) -> AntiCheatAuditor:
    return request.app.state.rl_auditor


def get_rl_sanitizer(request: Request) -> PreRLSanitizer:
    return request.app.state.rl_sanitizer
