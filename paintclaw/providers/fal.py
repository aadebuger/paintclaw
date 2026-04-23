"""fal.ai fallback provider (stub).

Fills in the REST call to fal's hosted Z-Image-Turbo so PaintClaw can fail
over to it when the local GPU is busy or unavailable. Exact endpoint shape
may drift — check https://fal.ai/models before flipping this on in prod.
"""
from __future__ import annotations

import base64
import logging

import httpx
from PIL import Image

from paintclaw.config import get_settings
from paintclaw.providers import GenerationJob, Provider
from paintclaw.utils import b64_to_pil

log = logging.getLogger("paintclaw.fal")


class FalProvider(Provider):
    name = "fal"
    model_ids = ("zimage-turbo-fal",)
    local = False

    def __init__(self) -> None:
        self._client: httpx.AsyncClient | None = None

    @property
    def enabled(self) -> bool:
        return bool(get_settings().fal_key)

    async def load(self) -> None:
        if not self.enabled:
            log.info("fal provider disabled (FAL_KEY not set)")
            return
        self._client = httpx.AsyncClient(timeout=120.0)

    async def unload(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def generate(self, job: GenerationJob) -> list[Image.Image]:
        if not self.enabled or self._client is None:
            raise RuntimeError("fal provider not enabled")

        s = get_settings()
        url = f"https://fal.run/{s.fal_model_slug}"
        headers = {"Authorization": f"Key {s.fal_key}"}
        payload = {
            "prompt": job.prompt,
            "image_size": {"width": job.width, "height": job.height},
            "num_images": job.n,
            "num_inference_steps": job.steps or 9,
            "seed": job.seed,
        }
        r = await self._client.post(url, json=payload, headers=headers)
        r.raise_for_status()
        body = r.json()

        # fal typically returns either `images: [{url, ...}]` or base64 blobs.
        images: list[Image.Image] = []
        for item in body.get("images", []):
            if "url" in item:
                ir = await self._client.get(item["url"])
                ir.raise_for_status()
                import io
                images.append(Image.open(io.BytesIO(ir.content)))
            elif "b64_json" in item:
                images.append(b64_to_pil(item["b64_json"]))
            elif "content" in item:
                images.append(b64_to_pil(base64.b64encode(item["content"]).decode()))
        return images
