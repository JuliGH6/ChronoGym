"""Shared platform schemas for ChronoGym health/status and CREEM billing endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ProviderStatus(BaseModel):
    app_name: str
    keenable_mode: Literal["keyed", "keyless"]
    keenable_time_machine_configured: bool
    wayback_fallback_enabled: bool
    active_llm_provider: Literal["anthropic", "verda", "heuristic"]
    fast_model: str
    strong_model: str
    creem_enabled: bool
    creem_test_mode: bool


class CreateCreditAccountRequest(BaseModel):
    customer_id: str = Field(..., min_length=1)
    name: str = "chronogym_credits"
    unit_label: str = "rl_runs"
    initial_credits: int = Field(default=10, ge=0, le=10000)


class CreateCheckoutRequest(BaseModel):
    product_id: str | None = None
    customer_email: str | None = None
    success_url: str | None = None
    metadata: dict[str, Any] | None = None
