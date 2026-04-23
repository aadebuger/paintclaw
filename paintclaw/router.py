"""HTTP routes: OpenAI-compatible images endpoint, models list, health."""
from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from paintclaw.config import get_settings
from paintclaw.providers import GenerationJob
from paintclaw.schemas import (
    ImageData,
    ImageGenerationRequest,
    ImageGenerationResponse,
    ModelInfo,
    ModelList,
)
from paintclaw.utils import parse_size, pil_to_b64

router = APIRouter()
log = logging.getLogger("paintclaw.router")


def _check_auth(authorization: str | None) -> None:
    key = get_settings().paintclaw_api_key
    if not key:
        return  # auth disabled
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    if authorization.removeprefix("Bearer ").strip() != key:
        raise HTTPException(status_code=401, detail="invalid api key")


@router.get("/healthz")
async def healthz(request: Request):
    reg = request.app.state.registry
    return {
        "status": "ok",
        "providers": [p.name for p in reg.providers],
        "models": [m[0] for m in reg.list_models()],
    }


@router.get("/v1/models", response_model=ModelList)
async def list_models(
    request: Request, authorization: str | None = Header(default=None)
):
    _check_auth(authorization)
    reg = request.app.state.registry
    return ModelList(
        data=[
            ModelInfo(id=m, provider=p, local=local)
            for (m, p, local) in reg.list_models()
        ]
    )


@router.post("/v1/images/generations", response_model=ImageGenerationResponse)
async def generate_image(
    req: ImageGenerationRequest,
    request: Request,
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)
    reg = request.app.state.registry

    try:
        w, h = parse_size(req.size)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    job = GenerationJob(
        prompt=req.prompt,
        width=w,
        height=h,
        n=req.n,
        steps=req.steps,
        seed=req.seed,
        negative_prompt=req.negative_prompt,
        extra=req.extra,
    )

    prompt_short = req.prompt[:60] + ("..." if len(req.prompt) > 60 else "")
    log.info("[%s] generating %dx%d n=%d prompt=%r", req.model, w, h, req.n, prompt_short)

    try:
        t0 = time.time()
        provider, images = await reg.generate(req.model, job)
        dt = time.time() - t0
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"generation failed: {e}")

    log.info("[%s] done in %.2fs via %s", req.model, dt, provider.name)

    data = [ImageData(b64_json=pil_to_b64(img)) for img in images]
    return ImageGenerationResponse(
        created=int(time.time()),
        data=data,
        model=req.model,
        provider=provider.name,
    )
