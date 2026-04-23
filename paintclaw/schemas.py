"""OpenAI-compatible request/response schemas, plus PaintClaw extensions."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ImageGenerationRequest(BaseModel):
    """Superset of OpenAI's `images.generate` body.

    Fields beyond the OpenAI spec (`seed`, `steps`, `negative_prompt`, `extra`)
    are PaintClaw extensions. Clients that only speak OpenAI will never send
    them; that's fine — sensible defaults apply.
    """

    model: str = Field(default="zimage-turbo")
    prompt: str
    n: int = Field(default=1, ge=1, le=4)
    size: str = Field(default="1024x1024", description="WxH, e.g. 1024x1024")
    response_format: Literal["b64_json", "url"] = "b64_json"

    # PaintClaw extensions
    seed: int | None = None
    steps: int | None = None
    negative_prompt: str | None = None
    extra: dict = Field(default_factory=dict)


class ImageData(BaseModel):
    b64_json: str | None = None
    url: str | None = None
    revised_prompt: str | None = None


class ImageGenerationResponse(BaseModel):
    created: int
    data: list[ImageData]
    model: str
    provider: str


class ModelInfo(BaseModel):
    id: str
    provider: str
    local: bool


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelInfo]
