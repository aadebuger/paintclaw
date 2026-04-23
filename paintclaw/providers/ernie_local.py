"""Local ERNIE-Image backend via diffusers.ErnieImagePipeline."""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from PIL import Image

from paintclaw.config import get_settings
from paintclaw.providers import GenerationJob, Provider

if TYPE_CHECKING:
    import torch

log = logging.getLogger("paintclaw.ernie_local")


class ErnieLocalProvider(Provider):
    name = "ernie_local"
    model_ids = ("ernie-image-turbo", "ernie-image")
    local = True

    def __init__(self) -> None:
        self._pipe = None
        self._lock = asyncio.Lock()

    async def load(self) -> None:
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, PreTrainedTokenizerFast
        from diffusers import (
            ErnieImagePipeline,
            ErnieImageTransformer2DModel,
            AutoencoderKLFlux2,
            FlowMatchEulerDiscreteScheduler,
        )

        s = get_settings()
        repo = s.paintclaw_ernie_repo
        if not repo:
            log.info("ernie provider disabled (PAINTCLAW_ERNIE_REPO not set)")
            return

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        dtype = dtype_map[s.paintclaw_ernie_dtype]

        log.info("loading ERNIE-Image from %s (6 components)", repo)

        # ERNIE-Image requires component-by-component loading
        transformer = ErnieImageTransformer2DModel.from_pretrained(
            repo, subfolder="transformer", torch_dtype=dtype
        )
        vae = AutoencoderKLFlux2.from_pretrained(
            repo, subfolder="vae", torch_dtype=dtype
        )
        text_encoder = AutoModel.from_pretrained(
            repo, subfolder="text_encoder", dtype=dtype
        )
        tokenizer = PreTrainedTokenizerFast.from_pretrained(
            repo, subfolder="tokenizer"
        )
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            repo, subfolder="scheduler"
        )
        pe = AutoModelForCausalLM.from_pretrained(
            repo, subfolder="pe", dtype=dtype
        )
        pe_tokenizer = PreTrainedTokenizerFast.from_pretrained(
            repo, subfolder="pe_tokenizer"
        )

        pipe = ErnieImagePipeline(
            transformer=transformer,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=scheduler,
            pe=pe,
            pe_tokenizer=pe_tokenizer,
        )

        if s.paintclaw_ernie_cpu_offload:
            # extract gpu id from device string: "cuda:1" -> 1, "cuda" -> 0
            gpu_id = 0
            dev = s.paintclaw_ernie_device
            if ":" in dev:
                gpu_id = int(dev.split(":")[1])
            pipe.enable_model_cpu_offload(gpu_id=gpu_id)
        else:
            pipe.to(s.paintclaw_ernie_device)

        self._pipe = pipe
        log.info("ERNIE-Image ready")

    async def unload(self) -> None:
        self._pipe = None

    async def generate(self, job: GenerationJob) -> list[Image.Image]:
        import torch

        if self._pipe is None:
            raise RuntimeError("ErnieLocalProvider not loaded (check PAINTCLAW_ERNIE_REPO)")

        s = get_settings()
        steps = job.steps or s.paintclaw_ernie_steps
        use_pe = job.extra.get("use_pe", s.paintclaw_ernie_use_pe)

        def _run() -> list[Image.Image]:
            images: list[Image.Image] = []
            for i in range(job.n):
                seed = job.seed if job.seed is not None else torch.seed()
                generator = torch.Generator(s.paintclaw_ernie_device).manual_seed(
                    seed + i
                )
                out = self._pipe(
                    prompt=job.prompt,
                    height=job.height,
                    width=job.width,
                    num_inference_steps=steps,
                    guidance_scale=s.paintclaw_ernie_guidance_scale,
                    use_pe=use_pe,
                    generator=generator,
                )
                images.append(out.images[0])
            return images

        async with self._lock:
            return await asyncio.to_thread(_run)
