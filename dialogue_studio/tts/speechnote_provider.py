"""Common-provider adapter over the validated Speech Note O1 integration."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .. import speechnote as backend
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

AvailabilityGetter = Callable[[], backend.SpeechNoteAvailability]
ModelLister = Callable[[], list[backend.TTSModel]]
ActiveModelGetter = Callable[[], backend.TTSModel | None]
SpeechNoteSynthesizer = Callable[..., backend.SpeechNoteSynthesisResult | None]


class SpeechNoteProvider:
    provider_id = "speechnote"
    display_name = "Speech Note"

    def __init__(
        self,
        controlled_root: Path,
        *,
        availability_getter: AvailabilityGetter = backend.get_availability,
        model_lister: ModelLister = backend.list_tts_models,
        active_model_getter: ActiveModelGetter = backend.get_active_tts_model,
        synthesizer: SpeechNoteSynthesizer = backend.synthesize,
    ) -> None:
        self.controlled_root = controlled_root
        self._availability_getter = availability_getter
        self._model_lister = model_lister
        self._active_model_getter = active_model_getter
        self._synthesizer = synthesizer

    def get_status(self) -> ProviderStatus:
        try:
            availability = self._availability_getter()
        except (OSError, RuntimeError, ValueError) as exc:
            return ProviderStatus(
                self.provider_id,
                False,
                ProviderState.ERROR,
                message=str(exc),
            )
        state = {
            backend.SpeechNoteAvailabilityStatus.AVAILABLE: ProviderState.AVAILABLE,
            backend.SpeechNoteAvailabilityStatus.NOT_INSTALLED: ProviderState.NOT_INSTALLED,
            backend.SpeechNoteAvailabilityStatus.COMMAND_FAILED: ProviderState.ERROR,
            backend.SpeechNoteAvailabilityStatus.BUSY: ProviderState.BUSY,
            backend.SpeechNoteAvailabilityStatus.TEMPORARILY_UNAVAILABLE: (
                ProviderState.NOT_RUNNING
            ),
        }[availability.status]
        active_model_id: str | None = None
        if availability.running:
            try:
                active = self._active_model_getter()
                active_model_id = active.model_id if active is not None else None
            except (OSError, RuntimeError, ValueError) as exc:
                return ProviderStatus(
                    self.provider_id,
                    False,
                    ProviderState.ERROR,
                    message=str(exc),
                    version=availability.version,
                )
        return ProviderStatus(
            provider_id=self.provider_id,
            available=state is ProviderState.AVAILABLE,
            state=state,
            message=availability.message,
            version=availability.version,
            active_model_id=active_model_id,
        )

    def get_capabilities(self, model_id: str | None = None) -> ProviderCapabilities:
        return ProviderCapabilities(model_selection=True, requires_gpu=False)

    def get_identity_options(self, request: SynthesisRequest) -> dict[str, str]:
        """Stable adapter fingerprint; runtime discovery is deliberately not required."""

        return {
            "adapter": "speech-note-flatpak-cli",
            "adapter_version": "1",
        }

    def list_models(self) -> tuple[TTSModelInfo, ...]:
        try:
            models = self._model_lister()
        except (OSError, RuntimeError, ValueError):
            return ()
        return tuple(
            TTSModelInfo(model.model_id, model.label, self.provider_id) for model in models
        )

    def list_voices(self, model_id: str | None = None) -> tuple[TTSVoiceInfo, ...]:
        return ()

    def list_languages(
        self, model_id: str | None = None
    ) -> tuple[TTSLanguageInfo, ...]:
        return ()

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        capabilities = self.get_capabilities(request.model_id)
        invalid = validate_request_capabilities(self.provider_id, request, capabilities)
        if invalid is not None:
            return invalid
        if not request.model_id or not request.model_id.strip():
            return SynthesisResult(
                ok=False,
                provider_id=self.provider_id,
                error_code=ProviderErrorCode.INVALID_REQUEST,
                message="Speech Note necesita un model_id",
            )
        try:
            result = self._synthesizer(
                request.text,
                request.output_path,
                self.controlled_root,
                model_id=request.model_id,
            )
        except SynthesisBusyError as exc:
            return self._error(ProviderErrorCode.PROVIDER_BUSY, str(exc), "busy")
        except backend.SpeechNoteSynthesisError as exc:
            return self._from_backend_result(exc.result)
        except (OSError, RuntimeError, ValueError) as exc:
            return self._error(ProviderErrorCode.SYNTHESIS_FAILED, str(exc))
        if result is None:
            if request.output_path.is_file() and request.output_path.stat().st_size > 0:
                return SynthesisResult(True, self.provider_id, request.output_path)
            return self._error(
                ProviderErrorCode.OUTPUT_MISSING,
                "Speech Note no creó el archivo de salida",
            )
        return self._from_backend_result(result)

    def _from_backend_result(
        self, result: backend.SpeechNoteSynthesisResult
    ) -> SynthesisResult:
        if result.ok:
            assert result.output_path is not None
            return SynthesisResult(
                ok=True,
                provider_id=self.provider_id,
                output_path=result.output_path,
                exit_code=result.exit_code,
            )
        code = {
            backend.SpeechNoteErrorCode.NOT_INSTALLED: ProviderErrorCode.PROVIDER_UNAVAILABLE,
            backend.SpeechNoteErrorCode.TEMPORARILY_UNAVAILABLE: (
                ProviderErrorCode.PROVIDER_UNAVAILABLE
            ),
            backend.SpeechNoteErrorCode.BUSY: ProviderErrorCode.PROVIDER_BUSY,
            backend.SpeechNoteErrorCode.TIMEOUT: ProviderErrorCode.TIMEOUT,
            backend.SpeechNoteErrorCode.OUTPUT_NOT_CREATED: ProviderErrorCode.OUTPUT_MISSING,
            backend.SpeechNoteErrorCode.EMPTY_OUTPUT: ProviderErrorCode.OUTPUT_INVALID,
            backend.SpeechNoteErrorCode.INVALID_OUTPUT: ProviderErrorCode.OUTPUT_INVALID,
            backend.SpeechNoteErrorCode.EXTERNAL_ACTIONS_DISABLED: (
                ProviderErrorCode.PROVIDER_MISCONFIGURED
            ),
            backend.SpeechNoteErrorCode.MODEL_UNAVAILABLE: (
                ProviderErrorCode.PROVIDER_MISCONFIGURED
            ),
            backend.SpeechNoteErrorCode.PERMISSION_DENIED: (
                ProviderErrorCode.PROVIDER_MISCONFIGURED
            ),
        }.get(result.error_code, ProviderErrorCode.SYNTHESIS_FAILED)
        return SynthesisResult(
            ok=False,
            provider_id=self.provider_id,
            error_code=code,
            message=result.message,
            backend_error_code=result.error_code.value if result.error_code else None,
            exit_code=result.exit_code,
            timed_out=result.timed_out,
        )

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
        )
