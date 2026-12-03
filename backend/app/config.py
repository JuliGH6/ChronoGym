"""Application settings for ChronoGym loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    app_name: str = "ChronoGym"
    app_env: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    rl_database_path: str = "data/chronogym.db"

    # Keenable
    keenable_base_url: str = "https://api.keenable.ai"
    keenable_api_key: str = ""
    keenable_app_title: str = "ChronoGym"
    keenable_enable_time_machine: bool = True
    keenable_default_search_mode: Literal["realtime", "pro"] = "realtime"
    keenable_timeout_seconds: float = 25.0
    enable_wayback_fallback: bool = True

    # LLM routing
    llm_provider: Literal["auto", "anthropic", "verda", "heuristic"] = "auto"

    # Anthropic
    anthropic_api_key: str = ""
    anthropic_fast_model: str = "claude-haiku-4-5-20251001"
    anthropic_strong_model: str = "claude-sonnet-4-5-20250929"

    # Verda Inference (OpenAI-compatible)
    verda_inference_base_url: str = "https://inference.verda.com/v1"
    verda_inference_api_key: str = ""
    verda_fast_model: str = "kimi-k3-1-pro"
    verda_strong_model: str = "kimi-k3-1-pro"
    verda_reasoning_effort: Literal["none", "low", "high", "max"] = "low"

    # Boat Cloud Sandboxes (boat.dev)
    boat_api_base_url: str = "https://boat.dev/api/v1"
    boat_api_key: str = ""

    # CREEM
    creem_enabled: bool = False
    creem_test_mode: bool = True
    creem_api_key: str = ""
    creem_product_id: str = ""
    creem_credits_per_verify: int = 1

    @property
    def active_llm_provider(self) -> Literal["anthropic", "verda", "heuristic"]:
        if self.llm_provider == "anthropic":
            return "anthropic" if self.anthropic_api_key else "heuristic"
        if self.llm_provider == "verda":
            return "verda" if self.verda_inference_api_key else "heuristic"
        if self.llm_provider == "heuristic":
            return "heuristic"
        if self.anthropic_api_key:
            return "anthropic"
        if self.verda_inference_api_key:
            return "verda"
        return "heuristic"

    @property
    def active_llm_models(self) -> tuple[str, str]:
        provider = self.active_llm_provider
        if provider == "anthropic":
            return self.anthropic_fast_model, self.anthropic_strong_model
        if provider == "verda":
            return self.verda_fast_model, self.verda_strong_model
        return "heuristic-v1", "heuristic-v1"

    @property
    def keenable_mode(self) -> Literal["keyed", "keyless"]:
        return "keyed" if self.keenable_api_key else "keyless"

    @property
    def creem_base_url(self) -> str:
        return "https://test-api.creem.io" if self.creem_test_mode else "https://api.creem.io"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
