"""ClearGuard AI Orchestrator configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed environment settings with safe defaults (zero hardcoded production secrets)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(
        default="postgresql://clearguard_app:change_me_app_dev_only@localhost:5432/clearguard"
    )
    mcp_server_url: str = Field(default="http://localhost:8010/mcp")
    mcp_auth_token: str = Field(default="")

    local_llm_base_url: str = Field(default="http://localhost:11434/v1")
    local_llm_model: str = Field(default="qwen2.5:7b-instruct")
    local_llm_api_key: str = Field(default="ollama-local")

    frontier_llm_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    frontier_llm_model: str = Field(default="gemini-2.5-flash")
    frontier_llm_api_key: str = Field(default="")

    execution_mode: Literal["live", "replay_fallback", "replay_only"] = Field(
        default="replay_fallback"
    )
    otel_exporter_otlp_endpoint: str = Field(default="http://localhost:4317")

    ml_model_dir: Path = Field(default=Path("artifacts/models/v1"))
    ml_risk_escalation_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    ml_high_risk_threshold: float = Field(default=0.75, ge=0.0, le=1.0)


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
