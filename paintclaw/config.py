"""Environment-driven settings for PaintClaw."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
    )

    # Server
    paintclaw_host: str = "0.0.0.0"
    paintclaw_port: int = 8787
    paintclaw_log_level: str = "info"
    paintclaw_api_key: str = ""

    # Default model id the gateway advertises
    paintclaw_default_model: str = "zimage-turbo"

    # Local Z-Image-Turbo backend
    paintclaw_zimage_repo: str = "Tongyi-MAI/Z-Image-Turbo"
    paintclaw_zimage_device: str = "cuda"
    paintclaw_zimage_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    paintclaw_zimage_attention: Literal["sdpa", "flash", "_flash_3"] = "sdpa"
    paintclaw_zimage_cpu_offload: bool = False
    paintclaw_zimage_steps: int = 9

    # Local ERNIE-Image backend
    # Leave repo empty to disable this provider entirely.
    paintclaw_ernie_repo: str = ""
    paintclaw_ernie_device: str = "cuda"
    paintclaw_ernie_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    paintclaw_ernie_cpu_offload: bool = True
    paintclaw_ernie_steps: int = 8
    paintclaw_ernie_guidance_scale: float = 1.0
    paintclaw_ernie_use_pe: bool = True

    # fal.ai fallback
    fal_key: str = ""
    fal_model_slug: str = "fal-ai/z-image-turbo"


@lru_cache
def get_settings() -> Settings:
    return Settings()
