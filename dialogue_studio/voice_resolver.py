"""Capability-driven resolution contract for portable voice profiles."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol

from .tts import (
    ProviderCapabilities,
    ProviderRegistry,
    SynthesisRequest,
    UnknownProviderError,
)
from .tts.base import validate_request_capabilities
from .voice_profiles import VoiceBinding, VoiceProfile


class VoiceResolutionSource(str, Enum):
    EXPLICIT_PROFILE_BINDING = "explicit_profile_binding"
    RESOLVER_STRATEGY = "resolver_strategy"
    LEGACY_CONFIGURATION = "legacy_configuration"


class VoiceResolutionStatus(str, Enum):
    RESOLVED = "resolved"
    MISSING_BINDING = "missing_binding"
    UNKNOWN_PROVIDER = "unknown_provider"
    INVALID_BINDING = "invalid_binding"
    PROVIDER_UNAVAILABLE = "provider_unavailable"


@dataclass(frozen=True)
class VoiceResolutionContext:
    require_provider_available: bool = True
    validate_catalogs: bool = True


@dataclass(frozen=True)
class BindingValidation:
    ok: bool
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class VoiceResolution:
    status: VoiceResolutionStatus
    profile_id: str
    binding: VoiceBinding | None
    source: VoiceResolutionSource
    warnings: tuple[str, ...] = ()
    message: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is VoiceResolutionStatus.RESOLVED and self.binding is not None


class VoiceResolver(Protocol):
    def resolve(
        self,
        profile: VoiceProfile,
        registry: ProviderRegistry,
        context: VoiceResolutionContext | None = None,
    ) -> VoiceResolution: ...


def validate_voice_binding(
    binding: VoiceBinding,
    registry: ProviderRegistry,
    *,
    validate_catalogs: bool = True,
) -> BindingValidation:
    """Central capability and optional catalog validation used by resolver and UI."""

    try:
        provider = registry.get(binding.provider_id)
    except UnknownProviderError:
        return BindingValidation(False, (f"Proveedor desconocido: {binding.provider_id}",))
    try:
        capabilities = provider.get_capabilities(binding.model_id)
        models = provider.list_models() if validate_catalogs else ()
        voices = provider.list_voices(binding.model_id) if validate_catalogs else ()
        languages = provider.list_languages(binding.model_id) if validate_catalogs else ()
        return validate_binding_capabilities(
            binding,
            capabilities,
            model_ids=tuple(item.model_id for item in models),
            voice_ids=tuple(item.voice_id for item in voices),
            language_ids=tuple(item.language_id for item in languages),
        )
    except (OSError, RuntimeError, ValueError) as exc:
        return BindingValidation(False, (str(exc),))


def validate_binding_capabilities(
    binding: VoiceBinding,
    capabilities: ProviderCapabilities,
    *,
    model_ids: tuple[str, ...] = (),
    voice_ids: tuple[str, ...] = (),
    language_ids: tuple[str, ...] = (),
) -> BindingValidation:
    """Validate one binding against already-discovered provider information."""

    invalid = validate_request_capabilities(
        binding.provider_id,
        SynthesisRequest(
            text="binding-validation",
            output_path=Path("binding-validation.wav"),
            model_id=binding.model_id,
            voice_id=binding.voice_id,
            language=binding.language,
            speed=binding.speed,
            pitch=binding.pitch,
            emotion=binding.emotion,
            instruction_text=binding.instruction_text,
            sampling=binding.sampling,
        ),
        capabilities,
    )
    errors: list[str] = []
    if invalid is not None:
        errors.append(invalid.message or "Binding no soportado")
    if capabilities.model_selection and binding.model_id is None:
        errors.append("El proveedor necesita model_id")
    if capabilities.voice_selection and binding.voice_id is None:
        errors.append("El proveedor necesita voice_id")
    if model_ids and binding.model_id is not None and binding.model_id not in model_ids:
        errors.append(f"Modelo desconocido: {binding.model_id}")
    if voice_ids and binding.voice_id is not None and binding.voice_id not in voice_ids:
        errors.append(f"Voz desconocida: {binding.voice_id}")
    if (
        language_ids
        and binding.language is not None
        and binding.language not in language_ids
    ):
        errors.append(f"Idioma desconocido: {binding.language}")
    return BindingValidation(not errors, tuple(errors))


class ExplicitVoiceResolver:
    """Predictable O4-A strategy: validate and return only the explicit binding."""

    def resolve(
        self,
        profile: VoiceProfile,
        registry: ProviderRegistry,
        context: VoiceResolutionContext | None = None,
    ) -> VoiceResolution:
        context = context or VoiceResolutionContext()
        binding = profile.binding
        if binding is None:
            return VoiceResolution(
                VoiceResolutionStatus.MISSING_BINDING,
                profile.profile_id,
                None,
                VoiceResolutionSource.EXPLICIT_PROFILE_BINDING,
                message="El perfil no tiene un binding explícito",
            )
        validation = validate_voice_binding(
            binding,
            registry,
            validate_catalogs=context.validate_catalogs,
        )
        if not validation.ok:
            status = (
                VoiceResolutionStatus.UNKNOWN_PROVIDER
                if any(
                    error.lower().startswith("proveedor desconocido")
                    for error in validation.errors
                )
                else VoiceResolutionStatus.INVALID_BINDING
            )
            return VoiceResolution(
                status,
                profile.profile_id,
                None,
                VoiceResolutionSource.EXPLICIT_PROFILE_BINDING,
                message="; ".join(validation.errors),
            )
        if context.require_provider_available:
            provider = registry.get(binding.provider_id)
            try:
                provider_status = provider.get_status()
            except (OSError, RuntimeError, ValueError) as exc:
                return VoiceResolution(
                    VoiceResolutionStatus.PROVIDER_UNAVAILABLE,
                    profile.profile_id,
                    None,
                    VoiceResolutionSource.EXPLICIT_PROFILE_BINDING,
                    message=str(exc),
                )
            if not provider_status.available:
                return VoiceResolution(
                    VoiceResolutionStatus.PROVIDER_UNAVAILABLE,
                    profile.profile_id,
                    None,
                    VoiceResolutionSource.EXPLICIT_PROFILE_BINDING,
                    message=provider_status.message or "El proveedor no está disponible",
                )
        return VoiceResolution(
            VoiceResolutionStatus.RESOLVED,
            profile.profile_id,
            binding,
            VoiceResolutionSource.EXPLICIT_PROFILE_BINDING,
        )
