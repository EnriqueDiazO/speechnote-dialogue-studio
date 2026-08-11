"""Canonical, path-independent identity for an effective TTS request."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .tts.base import SynthesisRequest, TTSProvider

IDENTITY_VERSION = 1


class UnsupportedIdentityValueError(TypeError):
    """A provider supplied a value that cannot be persisted deterministically."""


def canonicalize_identity_value(value: object, *, path: str = "provider_options") -> object:
    """Return JSON primitives with deterministic mappings and explicit type checks."""

    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise UnsupportedIdentityValueError(f"{path} contiene un float no finito")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise UnsupportedIdentityValueError(f"{path} necesita claves string")
            normalized[key] = canonicalize_identity_value(item, path=f"{path}.{key}")
        return {key: normalized[key] for key in sorted(normalized)}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [
            canonicalize_identity_value(item, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise UnsupportedIdentityValueError(
        f"{path} usa un tipo no soportado: {type(value).__name__}"
    )


@dataclass(frozen=True)
class SynthesisIdentity:
    """Canonical payload and SHA-256 key for one effective synthesis request."""

    version: int
    key: str
    effective_text_sha256: str
    payload: dict[str, object]


def provider_identity_options(
    provider: TTSProvider,
    request: SynthesisRequest,
) -> dict[str, object]:
    """Ask a provider for stable optional identity data without coupling to its type."""

    contribution = getattr(provider, "get_identity_options", None)
    if contribution is None:
        return {}
    raw = contribution(request)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise UnsupportedIdentityValueError("provider_options debe ser un mapping")
    canonical = canonicalize_identity_value(raw)
    assert isinstance(canonical, dict)
    return canonical


def build_synthesis_identity(
    provider_id: str,
    request: SynthesisRequest,
    *,
    provider_options: Mapping[str, object] | None = None,
) -> SynthesisIdentity:
    """Build a stable key from exactly the request fields that can affect audio."""

    if not provider_id.strip():
        raise ValueError("provider_id no puede estar vacío")
    raw_options = provider_options or {}
    canonical_options = canonicalize_identity_value(raw_options)
    assert isinstance(canonical_options, dict)
    sampling = request.sampling.to_dict() if request.sampling is not None else {}
    payload: dict[str, object] = {
        "identity_version": IDENTITY_VERSION,
        "provider_id": provider_id,
        "model_id": request.model_id,
        "voice_id": request.voice_id,
        "language": request.language,
        "text": request.text,
        "speed": request.speed,
        "pitch": request.pitch,
        "emotion": request.emotion,
        "instruction_text": request.instruction_text,
        "sampling": canonicalize_identity_value(sampling, path="sampling"),
        "execution_mode": request.execution_mode,
        "provider_options": canonical_options,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return SynthesisIdentity(
        version=IDENTITY_VERSION,
        key=hashlib.sha256(encoded).hexdigest(),
        effective_text_sha256=hashlib.sha256(request.text.encode("utf-8")).hexdigest(),
        payload=payload,
    )


def identity_for_provider(
    provider: TTSProvider,
    request: SynthesisRequest,
) -> SynthesisIdentity:
    return build_synthesis_identity(
        provider.provider_id,
        request,
        provider_options=provider_identity_options(provider, request),
    )
