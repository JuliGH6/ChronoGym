"""Healthcheck and service readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_app_settings
from app.config import Settings
from app.schemas import ProviderStatus

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/api/v1/status", response_model=ProviderStatus)
async def status(settings: Settings = Depends(get_app_settings)) -> ProviderStatus:
    fast_model, strong_model = settings.active_llm_models
    return ProviderStatus(
        app_name=settings.app_name,
        keenable_mode=settings.keenable_mode,
        keenable_time_machine_configured=bool(
            settings.keenable_api_key and settings.keenable_enable_time_machine
        ),
        wayback_fallback_enabled=settings.enable_wayback_fallback,
        active_llm_provider=settings.active_llm_provider,
        fast_model=fast_model,
        strong_model=strong_model,
        creem_enabled=bool(settings.creem_enabled and settings.creem_api_key),
        creem_test_mode=settings.creem_test_mode,
    )
