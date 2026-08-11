"""Small, provider-neutral contracts for text-to-speech backends."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable


class ProviderState(str, Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    NOT_INSTALLED = "not_installed"
    NOT_RUNNING = "not_running"
    BUSY = "busy"
    MISCONFIGURED = "misconfigured"
    ERROR = "error"


class ProviderErrorCode(str, Enum):
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    PROVIDER_BUSY = "provider_busy"
    PROVIDER_MISCONFIGURED = "provider_misconfigured"
    INVALID_REQUEST = "invalid_request"
    TIMEOUT = "timeout"
    SYNTHESIS_FAILED = "synthesis_failed"
    OUTPUT_MISSING = "output_missing"
    OUTPUT_INVALID = "output_invalid"
    UNSUPPORTED_CAPABILITY = "unsupported_capability"


@dataclass(frozen=True)
class ProviderStatus:
    provider_id: str
    available: bool
    state: ProviderState
    message: str | None = None
    version: str | None = None
    active_model_id: str | None = None

    def __post_init__(self) -> None:
        if not self.provider_id.strip():
            raise ValueError("provider_id no puede estar vacío")
        if self.available != (self.state is ProviderState.AVAILABLE):
            raise ValueError("available debe corresponder al estado AVAILABLE")


@dataclass(frozen=True)
class ProviderCapabilities:
    synthesis: bool = True
    model_selection: bool = False
    voice_selection: bool = False
    language_selection: bool = False
    speed_control: bool = False
    pitch_control: bool = False
    emotion_control: bool = False
    instruct_control: bool = False
    voice_cloning: bool = False
    seed_control: bool = False
    sampling_controls: bool = False
    cpu_execution: bool = False
    requires_gpu: bool = False


@dataclass(frozen=True)
class TTSModelInfo:
    model_id: str
    name: str
    provider_id: str


@dataclass(frozen=True)
class TTSVoiceInfo:
    voice_id: str
    name: str
    provider_id: str


@dataclass(frozen=True)
class TTSLanguageInfo:
    language_id: str
    name: str
    provider_id: str


@dataclass(frozen=True)
class SamplingOptions:
    seed: int | None = None
    max_new_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None

    @property
    def has_non_seed_controls(self) -> bool:
        return any(
            value is not None
            for value in (
                self.max_new_tokens,
                self.temperature,
                self.top_p,
                self.top_k,
                self.repetition_penalty,
            )
        )

    def to_dict(self) -> dict[str, int | float]:
        values: tuple[tuple[str, int | float | None], ...] = (
            ("seed", self.seed),
            ("max_new_tokens", self.max_new_tokens),
            ("temperature", self.temperature),
            ("top_p", self.top_p),
            ("top_k", self.top_k),
            ("repetition_penalty", self.repetition_penalty),
        )
        return {name: value for name, value in values if value is not None}


ExecutionMode = Literal["default", "cuda", "cpu"]


@dataclass(frozen=True)
class SynthesisRequest:
    text: str
    output_path: Path
    model_id: str | None = None
    voice_id: str | None = None
    language: str | None = None
    speed: float | None = None
    pitch: float | None = None
    emotion: str | None = None
    instruction_text: str | None = None
    sampling: SamplingOptions | None = None
    execution_mode: ExecutionMode = "default"
    confirm_cpu_fallback: bool = False


@dataclass(frozen=True)
class SynthesisResult:
    ok: bool
    provider_id: str
    output_path: Path | None = None
    error_code: ProviderErrorCode | None = None
    message: str | None = None
    backend_error_code: str | None = None
    exit_code: int | None = None
    timed_out: bool = False
    elapsed_seconds: float | None = None

    def __post_init__(self) -> None:
        if not self.provider_id.strip():
            raise ValueError("provider_id no puede estar vacío")
        if self.ok and (self.output_path is None or self.error_code is not None):
            raise ValueError("Un resultado exitoso necesita output_path y no puede tener error")
        if not self.ok and self.error_code is None:
            raise ValueError("Un resultado fallido necesita error_code")


class ProviderSynthesisError(RuntimeError):
    """Expose a provider-neutral synthesis failure without losing its metadata."""

    def __init__(self, result: SynthesisResult) -> None:
        if result.ok:
            raise ValueError("No se puede crear una excepción con un resultado exitoso")
        self.result = result
        super().__init__(result.message or "Falló la síntesis TTS")


@runtime_checkable
class TTSProvider(Protocol):
    provider_id: str
    display_name: str

    def get_status(self) -> ProviderStatus: ...

    def get_capabilities(self, model_id: str | None = None) -> ProviderCapabilities: ...

    def list_models(self) -> tuple[TTSModelInfo, ...]: ...

    def list_voices(self, model_id: str | None = None) -> tuple[TTSVoiceInfo, ...]: ...

    def list_languages(
        self, model_id: str | None = None
    ) -> tuple[TTSLanguageInfo, ...]: ...

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult: ...


def validate_request_capabilities(
    provider_id: str,
    request: SynthesisRequest,
    capabilities: ProviderCapabilities,
) -> SynthesisResult | None:
    """Return a provider-neutral validation failure, or ``None`` when supported."""

    if not capabilities.synthesis:
        return _request_error(
            provider_id,
            ProviderErrorCode.PROVIDER_UNAVAILABLE,
            "El proveedor no ofrece síntesis",
        )
    if not request.text.strip():
        return _request_error(
            provider_id,
            ProviderErrorCode.INVALID_REQUEST,
            "No se puede sintetizar texto vacío",
        )
    unsupported = []
    checks = (
        (request.model_id, capabilities.model_selection, "selección de modelo"),
        (request.voice_id, capabilities.voice_selection, "selección de voz"),
        (request.language, capabilities.language_selection, "selección de idioma"),
        (request.speed, capabilities.speed_control, "control de velocidad"),
        (request.pitch, capabilities.pitch_control, "control de tono"),
        (request.emotion, capabilities.emotion_control, "control de emoción"),
        (request.instruction_text, capabilities.instruct_control, "instrucciones"),
    )
    unsupported.extend(
        label
        for value, supported, label in checks
        if value is not None and not supported
    )
    if request.sampling is not None:
        if request.sampling.seed is not None and not capabilities.seed_control:
            unsupported.append("semilla")
        if request.sampling.has_non_seed_controls and not capabilities.sampling_controls:
            unsupported.append("controles de sampling")
    if request.execution_mode == "cpu" and not capabilities.cpu_execution:
        unsupported.append("ejecución CPU")
    if unsupported:
        return _request_error(
            provider_id,
            ProviderErrorCode.UNSUPPORTED_CAPABILITY,
            "El proveedor no admite: " + ", ".join(unsupported),
        )
    if request.execution_mode not in {"default", "cuda", "cpu"}:
        return _request_error(
            provider_id,
            ProviderErrorCode.INVALID_REQUEST,
            "Modo de ejecución desconocido",
        )
    return None


def _request_error(
    provider_id: str,
    error_code: ProviderErrorCode,
    message: str,
) -> SynthesisResult:
    return SynthesisResult(
        ok=False,
        provider_id=provider_id,
        error_code=error_code,
        message=message,
    )
