"""Provider registry: maps `model` ids to backends and owns the fallback order."""
from __future__ import annotations

import logging
from dataclasses import dataclass

from paintclaw.providers import GenerationJob, Provider
from paintclaw.providers.ernie_local import ErnieLocalProvider
from paintclaw.providers.fal import FalProvider
from paintclaw.providers.zimage_local import ZImageLocalProvider

log = logging.getLogger("paintclaw.registry")


@dataclass
class Registry:
    providers: list[Provider]

    async def load_all(self) -> None:
        for p in self.providers:
            try:
                await p.load()
            except Exception as e:  # noqa: BLE001
                log.exception("provider %s failed to load: %s", p.name, e)

    async def unload_all(self) -> None:
        for p in self.providers:
            try:
                await p.unload()
            except Exception:  # noqa: BLE001
                log.exception("provider %s failed to unload", p.name)

    def resolve(self, model_id: str) -> Provider:
        for p in self.providers:
            if p.supports(model_id):
                return p
        raise KeyError(f"no provider registered for model '{model_id}'")

    async def generate(self, model_id: str, job: GenerationJob):
        provider = self.resolve(model_id)
        return provider, await provider.generate(job)

    def list_models(self) -> list[tuple[str, str, bool]]:
        out = []
        for p in self.providers:
            for m in p.model_ids:
                out.append((m, p.name, p.local))
        return out


def build_registry() -> Registry:
    # Order matters: first match wins. Local backends first, then remote.
    # ERNIE provider only activates if PAINTCLAW_ERNIE_REPO is set in .env.
    return Registry(providers=[
        ZImageLocalProvider(),
        ErnieLocalProvider(),
        FalProvider(),
    ])
