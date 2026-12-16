"""Provider-neutral adapter for the isolated KittenTTS 2 ONNX CPU service."""

from __future__ import annotations

from pathlib import Path

from ..audio import probe_audio
from ..kitten_client import (
    DEFAULT_KITTEN_MODEL,
    KITTEN_MODELS,
    KittenClient,
    KittenClientConfig,
    KittenClientError,
)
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


class KittenProvider:
    provider_id = "kitten"
    display_name = "KittenTTS"

    def __init__(self, controlled_root: Path, *, client: KittenClient | None = None) -> None:
        self.controlled_root = controlled_root
        self.client = client or KittenClient()

    def get_status(self) -> ProviderStatus:
        try:
            health = self.client.health()
        except KittenClientError as exc:
            state = (
                ProviderState.NOT_RUNNING if exc.code == "offline" else ProviderState.MISCONFIGURED
            )
            if (
                state is ProviderState.NOT_RUNNING
                and not KittenClientConfig.from_env().python.is_file()
            ):
                state = ProviderState.NOT_INSTALLED
            return ProviderStatus(self.provider_id, False, state, message=str(exc))
        state_name = str(health.get("state", "offline"))
        state = {
            "ready": ProviderState.AVAILABLE,
            "loading": ProviderState.BUSY,
            "generating": ProviderState.BUSY,
            "error": ProviderState.ERROR,
        }.get(state_name, ProviderState.NOT_RUNNING)
        return ProviderStatus(
            self.provider_id,
            state is ProviderState.AVAILABLE,
            state,
            message=str(health.get("message")) if health.get("message") else None,
            version=str(health.get("version")) if health.get("version") else None,
            active_model_id=str(health.get("model") or DEFAULT_KITTEN_MODEL),
        )

    def get_capabilities(self, model_id: str | None = None) -> ProviderCapabilities:
        return ProviderCapabilities(
            model_selection=True,
            voice_selection=True,
            language_selection=True,
            speed_control=True,
            cpu_execution=False,
            requires_gpu=False,
        )

    def get_identity_options(self, request: SynthesisRequest) -> dict[str, str]:
        return {"adapter": "isolated-kitten-onnx-cpu", "adapter_version": "1"}

    def get_effective_model_id(self, request: SynthesisRequest) -> str:
        return request.model_id or DEFAULT_KITTEN_MODEL

    def list_models(self) -> tuple[TTSModelInfo, ...]:
        return tuple(
            TTSModelInfo(model, model.rsplit("/", 1)[-1], self.provider_id)
            for model in KITTEN_MODELS
        )

    def list_voices(self, model_id: str | None = None) -> tuple[TTSVoiceInfo, ...]:
        try:
            catalog = self.client.catalog(model_id or DEFAULT_KITTEN_MODEL)
        except KittenClientError:
            return ()
        voices = catalog.get("voices", {})
        if not isinstance(voices, dict):
            return ()
        spanish = voices.get("es", [])
        return tuple(TTSVoiceInfo(str(voice), str(voice), self.provider_id) for voice in spanish)

    def list_languages(self, model_id: str | None = None) -> tuple[TTSLanguageInfo, ...]:
        # The first integration deliberately exposes Spanish only. The model has
        # more languages; each needs a matching dynamic voice selector.
        return (TTSLanguageInfo("es", "Español", self.provider_id),)

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        invalid = validate_request_capabilities(
            self.provider_id, request, self.get_capabilities(request.model_id)
        )
        if invalid is not None:
            return invalid
        if (
            request.model_id not in KITTEN_MODELS
            or not request.voice_id
            or request.language != "es"
        ):
            return self._error(
                ProviderErrorCode.INVALID_REQUEST,
                "KittenTTS necesita un modelo admitido, una voz y el idioma español",
            )
        status = self.get_status()
        if not status.available:
            return self._error(
                ProviderErrorCode.PROVIDER_UNAVAILABLE,
                status.message or "El servicio KittenTTS no está listo",
            )
        voices = {item.voice_id for item in self.list_voices(request.model_id)}
        if request.voice_id not in voices:
            return self._error(
                ProviderErrorCode.INVALID_REQUEST,
                "La voz seleccionada no existe en el catálogo español del modelo",
            )
        try:
            result = self.client.synthesize(
                request.text,
                request.output_path,
                self.controlled_root,
                model_id=request.model_id,
                voice=request.voice_id,
                language=request.language,
                speed=request.speed if request.speed is not None else 1.0,
            )
        except KittenClientError as exc:
            code = (
                ProviderErrorCode.PROVIDER_UNAVAILABLE
                if exc.code == "offline"
                else ProviderErrorCode.INVALID_REQUEST
                if exc.code in {"invalid_model", "invalid_path", "ValueError"}
                else ProviderErrorCode.SYNTHESIS_FAILED
            )
            return self._error(code, str(exc), exc.code)
        if not request.output_path.is_file():
            return self._error(ProviderErrorCode.OUTPUT_MISSING, "KittenTTS no creó el WAV")
        try:
            audio = probe_audio(request.output_path)
        except (OSError, RuntimeError, ValueError) as exc:
            return self._error(ProviderErrorCode.OUTPUT_INVALID, str(exc))
        if (
            audio.codec != "pcm_s16le"
            or audio.sample_rate != 24_000
            or audio.channels != 1
            or audio.duration_seconds <= 0
        ):
            return self._error(ProviderErrorCode.OUTPUT_INVALID, "WAV nativo KittenTTS inválido")
        elapsed = result.get("elapsed_seconds")
        return SynthesisResult(
            True,
            self.provider_id,
            request.output_path,
            elapsed_seconds=float(elapsed) if isinstance(elapsed, (int, float)) else None,
        )

    def _error(
        self,
        code: ProviderErrorCode,
        message: str,
        backend_code: str | None = None,
    ) -> SynthesisResult:
        return SynthesisResult(
            False,
            self.provider_id,
            error_code=code,
            message=message,
            backend_error_code=backend_code,
        )
