"""Provider abstraction — one backend per class."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from PIL import Image


@dataclass
class GenerationJob:
    prompt: str
    width: int
    height: int
    n: int
    steps: int | None
    seed: int | None
    negative_prompt: str | None
    extra: dict


class Provider(ABC):
    """Base class for all image generation backends.

    Subclasses implement `load()` (called once at startup) and `generate()`
    (called per request). The registry picks a provider by `name` and by the
    set of model ids it claims to serve.
    """

    name: str = "abstract"
    #: model ids this provider can serve
    model_ids: tuple[str, ...] = ()
    local: bool = False

    async def load(self) -> None:
        """Optional: preload weights, warm caches."""

    async def unload(self) -> None:
        """Optional: free GPU memory on shutdown."""

    @abstractmethod
    async def generate(self, job: GenerationJob) -> list[Image.Image]:
        """Run one generation job and return PIL images."""

    def supports(self, model_id: str) -> bool:
        return model_id in self.model_ids
