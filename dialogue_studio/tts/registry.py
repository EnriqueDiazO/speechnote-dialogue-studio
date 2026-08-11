"""Explicit, ordered registry for TTS providers."""

from __future__ import annotations

import re

from .base import TTSProvider


class UnknownProviderError(KeyError):
    """A stable provider ID is not registered."""


class ProviderRegistry:
    def __init__(self, providers: tuple[TTSProvider, ...] = ()) -> None:
        self._providers: dict[str, TTSProvider] = {}
        for provider in providers:
            self.register(provider)

    def register(self, provider: TTSProvider) -> None:
        provider_id = provider.provider_id
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", provider_id):
            raise ValueError(f"provider_id no válido: {provider_id}")
        if provider_id in self._providers:
            raise ValueError(f"Proveedor ya registrado: {provider_id}")
        self._providers[provider_id] = provider

    def get(self, provider_id: str) -> TTSProvider:
        try:
            return self._providers[provider_id]
        except KeyError as exc:
            raise UnknownProviderError(f"Proveedor TTS desconocido: {provider_id}") from exc

    def list(self) -> tuple[TTSProvider, ...]:
        return tuple(self._providers.values())

    def available(self) -> tuple[TTSProvider, ...]:
        return tuple(provider for provider in self.list() if provider.get_status().available)
