"""Local Z-Image-Turbo backend via diffusers.ZImagePipeline."""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from PIL import Image

from paintclaw.config import get_settings
from paintclaw.providers import GenerationJob, Provider

if TYPE_CHECKING:
    import torch

log = logging.getLogger("paintclaw.zimage_local")


class ZImageLocalProvider(Provider):
    name = "zimage_local"
    model_ids = ("zimage-turbo",)
    local = True

    def __init__(self) -> None:
        self._pipe = None
        self._lock = asyncio.Lock()

    async def load(self) -> None:
        # Import lazily so the server can boot even when torch is missing
        # (useful for unit tests that only exercise remote providers).
        import torch
        from diffusers import ZImagePipeline

        s = get_settings()
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        dtype = dtype_map[s.paintclaw_zimage_dtype]

        log.info("loading Z-Image-Turbo from %s", s.paintclaw_zimage_repo)
        pipe = ZImagePipeline.from_pretrained(
            s.paintclaw_zimage_repo,
            torch_dtype=dtype,
            low_cpu_mem_usage=False,
        )

        if s.paintclaw_zimage_cpu_offload:
            gpu_id = 0
            dev = s.paintclaw_zimage_device
            if ":" in dev:
                gpu_id = int(dev.split(":")[1])
            pipe.enable_model_cpu_offload(gpu_id=gpu_id)
        else:
            pipe.to(s.paintclaw_zimage_device)

        if s.paintclaw_zimage_attention != "sdpa":
            try:
                pipe.transformer.set_attention_backend(s.paintclaw_zimage_attention)
                log.info("attention backend: %s", s.paintclaw_zimage_attention)
            except Exception as e:  # noqa: BLE001
                log.warning("failed to set attention backend: %s", e)

        self._pipe = pipe
        log.info("Z-Image-Turbo ready")

    async def unload(self) -> None:
        self._pipe = None

    async def generate(self, job: GenerationJob) -> list[Image.Image]:
        import torch

        if self._pipe is None:
            raise RuntimeError("ZImageLocalProvider.generate() called before load()")

        s = get_settings()
        steps = job.steps or s.paintclaw_zimage_steps

        def _run() -> list[Image.Image]:
            # Serialize with a lock to keep a single request on the GPU at a
            # time — simplest safe default. Swap for a proper queue later.
            images: list[Image.Image] = []
            for i in range(job.n):
                seed = job.seed if job.seed is not None else torch.seed()
                generator = torch.Generator(s.paintclaw_zimage_device).manual_seed(
                    seed + i
                )
                out = self._pipe(  # type: ignore[misc]
                    prompt=job.prompt,
                    negative_prompt=job.negative_prompt or None,
                    height=job.height,
                    width=job.width,
                    num_inference_steps=steps,
                    guidance_scale=0.0,  # Turbo is CFG-free
                    generator=generator,
                )
                images.append(out.images[0])
            return images

        async with self._lock:
            return await asyncio.to_thread(_run)
