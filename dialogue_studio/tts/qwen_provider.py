"""Common-provider adapter over the isolated Qwen client/service/worker stack."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..qwen_client import QwenClient, QwenClientError, synthesize_qwen_text
from ..qwen_service import (
    DEFAULT_GENERATION_OPTIONS,
    DEFAULT_MODEL,
    FALLBACK_LANGUAGES,
    FALLBACK_SPEAKERS,
)
from ..synthesis import SynthesisBusyError
from .base import (
    ProviderCapabilities,
    ProviderErrorCode,
    ProviderState,
    ProviderStatus,
    SynthesisRequest,
    SynthesisResult,
    TTSLanguageInfo,
    TTSModelInfo,
    TTSVoiceInfo,
    validate_request_capabilities,
)

QwenSynthesizer = Callable[..., object]
QwenClientFactory = Callable[[], QwenClient]


class QwenProvider:
    provider_id = "qwen"
    display_name = "Qwen3-TTS"

    def __init__(
        self,
        controlled_root: Path,
        *,
        synthesizer: QwenSynthesizer = synthesize_qwen_text,
        client_factory: QwenClientFactory = QwenClient,
        discover_backend: bool = True,
    ) -> None:
        self.controlled_root = controlled_root
        self._synthesizer = synthesizer
        self._client_factory = client_factory
        self._discover_backend = discover_backend
        self._client: QwenClient | None = None
        self.backend_health: dict[str, Any] = {
            "ok": False,
            "state": "offline",
            "model": DEFAULT_MODEL,
            "last_error": None,
        }
        self.backend_preflight: dict[str, Any] | None = None
        self.backend_capabilities: dict[str, Any] = self._fallback_capabilities()
        self.backend_diagnostic: dict[str, Any] | None = None

    def _client_instance(self) -> QwenClient:
        if self._client is None:
            self._client = self._client_factory()
        return self._client

    def get_status(self) -> ProviderStatus:
        try:
            client = self._client_instance()
            self.backend_health = client.health()
            self.backend_preflight = client.preflight()
        except QwenClientError as exc:
            self.backend_health["last_error"] = str(exc)
            if exc.code == "offline":
                state = ProviderState.NOT_RUNNING
            elif exc.code in {
                "qwen_runtime_not_found",
                "qwen_runtime_missing_qwen_tts",
            }:
                state = ProviderState.NOT_INSTALLED
            else:
                state = ProviderState.MISCONFIGURED
            return ProviderStatus(
                self.provider_id,
                False,
                state,
                message=str(exc),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            self.backend_health["last_error"] = str(exc)
            return ProviderStatus(
                self.provider_id,
                False,
                ProviderState.NOT_RUNNING,
                message=str(exc),
            )
        state_name = str(self.backend_health.get("state", "offline"))
        preflight_allowed = (
            self.backend_preflight is None or self.backend_preflight.get("allowed") is True
        )
        if state_name == "idle" and preflight_allowed:
            state = ProviderState.AVAILABLE
        elif state_name == "offline":
            state = ProviderState.NOT_RUNNING
        elif state_name in {
            "starting",
            "starting_worker",
            "loading_model",
            "generating",
            "validating",
            "cpu_emergency",
        }:
            state = ProviderState.BUSY
        elif state_name in {"blocked", "gpu_fault"} or not preflight_allowed:
            state = ProviderState.MISCONFIGURED
        elif state_name == "error":
            state = ProviderState.ERROR
        else:
            state = ProviderState.UNAVAILABLE
        last_error = self.backend_health.get("last_error")
        return ProviderStatus(
            provider_id=self.provider_id,
            available=state is ProviderState.AVAILABLE,
            state=state,
            message=str(last_error) if last_error else None,
            active_model_id=str(self.backend_health.get("model") or DEFAULT_MODEL),
        )

    def get_capabilities(self, model_id: str | None = None) -> ProviderCapabilities:
        if self._discover_backend:
            try:
                self.backend_capabilities = self._client_instance().capabilities()
            except (OSError, RuntimeError, ValueError):
                self.backend_capabilities = self._fallback_capabilities()
        data = self.backend_capabilities
        return ProviderCapabilities(
            voice_selection=data.get("supports_speaker_selection") is True,
            language_selection=data.get("supports_language_selection") is True,
            instruct_control=data.get("supports_instruct") is True,
            voice_cloning=data.get("supports_voice_cloning") is True,
            seed_control=data.get("supports_sampling_controls") is True,
            sampling_controls=data.get("supports_sampling_controls") is True,
            cpu_execution=True,
            requires_gpu=True,
        )

    def get_identity_options(self, request: SynthesisRequest) -> dict[str, object]:
        """Contribute only stable values known without starting or loading the worker."""

        generation_options = dict(DEFAULT_GENERATION_OPTIONS)
        if request.sampling is not None:
            generation_options.update(request.sampling.to_dict())
        return {
            "adapter": "isolated-qwen-worker",
            "adapter_version": "1",
            "fixed_model_id": DEFAULT_MODEL,
            "generation_options": generation_options,
        }

    def get_effective_model_id(self, request: SynthesisRequest) -> str:
        return DEFAULT_MODEL

    def get_backend_diagnostic(self) -> dict[str, Any] | None:
        try:
            self.backend_diagnostic = self._client_instance().diagnostic()
        except (OSError, RuntimeError, ValueError):
            self.backend_diagnostic = None
        return self.backend_diagnostic

    def list_models(self) -> tuple[TTSModelInfo, ...]:
        return (TTSModelInfo(DEFAULT_MODEL, DEFAULT_MODEL, self.provider_id),)

    def list_voices(self, model_id: str | None = None) -> tuple[TTSVoiceInfo, ...]:
        self.get_capabilities(model_id)
        speakers = self.backend_capabilities.get("speakers", FALLBACK_SPEAKERS)
        return tuple(
            TTSVoiceInfo(str(voice).lower(), str(voice).replace("_", " ").title(), self.provider_id)
            for voice in speakers
        )

    def list_languages(
        self, model_id: str | None = None
    ) -> tuple[TTSLanguageInfo, ...]:
        self.get_capabilities(model_id)
        languages = self.backend_capabilities.get("languages", FALLBACK_LANGUAGES)
        return tuple(
            TTSLanguageInfo(
                str(language).lower(),
                str(language).replace("_", " ").title(),
                self.provider_id,
            )
            for language in languages
        )

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        capabilities = self.get_capabilities(request.model_id)
        invalid = validate_request_capabilities(self.provider_id, request, capabilities)
        if invalid is not None:
            return invalid
        if not request.voice_id or not request.voice_id.strip():
            return self._error(
                ProviderErrorCode.INVALID_REQUEST,
                "Qwen necesita un voice_id",
            )
        if not request.language or not request.language.strip():
            return self._error(
                ProviderErrorCode.INVALID_REQUEST,
                "Qwen necesita un idioma",
            )
        generation_options = dict(DEFAULT_GENERATION_OPTIONS)
        if request.sampling is not None:
            generation_options.update(request.sampling.to_dict())
        execution_mode = "cuda" if request.execution_mode == "default" else request.execution_mode
        arguments = (
            request.voice_id,
            request.text,
            request.language,
            generation_options,
            request.output_path,
        )
        try:
            if execution_mode == "cpu":
                response = self._synthesizer(
                    *arguments,
                    execution_mode="cpu",
                    confirm_cpu_fallback=request.confirm_cpu_fallback,
                )
            else:
                response = self._synthesizer(*arguments)
        except SynthesisBusyError as exc:
            return self._error(ProviderErrorCode.PROVIDER_BUSY, str(exc), "gpu_busy")
        except QwenClientError as exc:
            return self._qwen_error(exc)
        except (OSError, RuntimeError, ValueError) as exc:
            return self._error(ProviderErrorCode.SYNTHESIS_FAILED, str(exc))
        if not request.output_path.is_file():
            return self._error(
                ProviderErrorCode.OUTPUT_MISSING,
                "Qwen no creó el archivo de salida",
            )
        if request.output_path.stat().st_size <= 0:
            return self._error(
                ProviderErrorCode.OUTPUT_INVALID,
                "Qwen produjo un archivo vacío",
            )
        elapsed = None
        if isinstance(response, dict) and isinstance(response.get("elapsed_seconds"), (int, float)):
            elapsed = float(response["elapsed_seconds"])
        return SynthesisResult(
            ok=True,
            provider_id=self.provider_id,
            output_path=request.output_path,
            elapsed_seconds=elapsed,
        )

    def _qwen_error(self, error: QwenClientError) -> SynthesisResult:
        if error.code in {"offline", "qwen_runtime_not_found"}:
            code = ProviderErrorCode.PROVIDER_UNAVAILABLE
        elif error.code == "gpu_busy":
            code = ProviderErrorCode.PROVIDER_BUSY
        elif error.code in {"synthesis_timeout", "model_load_timeout"}:
            code = ProviderErrorCode.TIMEOUT
        elif error.code in {"output_missing", "output_not_found"}:
            code = ProviderErrorCode.OUTPUT_MISSING
        elif error.code in {"invalid_output", "output_invalid"}:
            code = ProviderErrorCode.OUTPUT_INVALID
        elif error.code in {
            "cpu_fallback_not_confirmed",
            "gpu_preflight_blocked",
            "qwen_runtime_missing_qwen_tts",
            "qwen_runtime_not_found",
        }:
            code = ProviderErrorCode.PROVIDER_MISCONFIGURED
        elif error.code in {"invalid_mode", "invalid_request", "unsupported_option"}:
            code = ProviderErrorCode.INVALID_REQUEST
        else:
            code = ProviderErrorCode.SYNTHESIS_FAILED
        return self._error(code, str(error), error.code)

    def _error(
        self,
        code: ProviderErrorCode,
        message: str,
        backend_code: str | None = None,
    ) -> SynthesisResult:
        return SynthesisResult(
            ok=False,
            provider_id=self.provider_id,
            error_code=code,
            message=message,
            backend_error_code=backend_code,
            timed_out=code is ProviderErrorCode.TIMEOUT,
        )

    @staticmethod
    def _fallback_capabilities() -> dict[str, Any]:
        return {
            "speakers": list(FALLBACK_SPEAKERS),
            "languages": list(FALLBACK_LANGUAGES),
            "source": "verified_fallback",
            "supports_instruct": False,
            "supports_voice_design": False,
            "supports_voice_cloning": False,
            "supports_sampling_controls": True,
            "supports_speaker_selection": True,
            "supports_language_selection": True,
            "defaults": dict(DEFAULT_GENERATION_OPTIONS),
        }
