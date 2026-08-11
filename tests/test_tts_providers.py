from __future__ import annotations

from pathlib import Path

import pytest

from dialogue_studio import speechnote
from dialogue_studio.qwen_client import QwenClientError
from dialogue_studio.qwen_service import DEFAULT_MODEL
from dialogue_studio.tts import (
    ProviderCapabilities,
    ProviderErrorCode,
    ProviderRegistry,
    ProviderState,
    QwenProvider,
    SamplingOptions,
    SpeechNoteProvider,
    SynthesisRequest,
    SynthesisResult,
    TTSProvider,
    UnknownProviderError,
)


class FakeProvider:
    def __init__(self, provider_id: str) -> None:
        self.provider_id = provider_id
        self.display_name = provider_id.title()

    def get_status(self):  # pragma: no cover - registry tests do not need discovery
        raise NotImplementedError

    def get_capabilities(self, model_id=None):
        return ProviderCapabilities()

    def list_models(self):
        return ()

    def list_voices(self, model_id=None):
        return ()

    def list_languages(self, model_id=None):
        return ()

    def synthesize(self, request):
        return SynthesisResult(True, self.provider_id, request.output_path)


def test_registry_is_explicit_ordered_and_rejects_unknown_or_duplicate_ids() -> None:
    first = FakeProvider("first")
    second = FakeProvider("second")
    registry = ProviderRegistry((first, second))

    assert registry.list() == (first, second)
    assert registry.get("second") is second
    assert isinstance(first, TTSProvider)
    with pytest.raises(UnknownProviderError, match="desconocido"):
        registry.get("missing")
    with pytest.raises(ValueError, match="registrado"):
        registry.register(FakeProvider("first"))
    with pytest.raises(ValueError, match="no válido"):
        registry.register(FakeProvider("Bad ID"))


def test_speechnote_adapter_exposes_status_catalogue_and_common_success(
    tmp_path: Path,
) -> None:
    model = speechnote.TTSModel("es_test", "Español de prueba")
    calls: list[tuple[str, str, Path]] = []

    def synthesize(text, output, root, *, model_id):
        calls.append((model_id, text, root))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"RIFF-provider-test")
        return speechnote.SpeechNoteSynthesisResult(True, output)

    provider = SpeechNoteProvider(
        tmp_path,
        availability_getter=lambda: speechnote.SpeechNoteAvailability(
            speechnote.SpeechNoteAvailabilityStatus.AVAILABLE,
            flatpak_available=True,
            installed=True,
            running=True,
            version="4.8.4",
        ),
        model_lister=lambda: [model],
        active_model_getter=lambda: model,
        synthesizer=synthesize,
    )

    status = provider.get_status()
    assert status.available is True
    assert status.state is ProviderState.AVAILABLE
    assert status.version == "4.8.4"
    assert status.active_model_id == "es_test"
    assert provider.get_capabilities().model_selection is True
    assert [item.model_id for item in provider.list_models()] == ["es_test"]
    assert provider.list_voices() == ()
    output = tmp_path / "speech.wav"
    result = provider.synthesize(
        SynthesisRequest("Texto", output, model_id="es_test")
    )
    assert result.ok is True
    assert result.output_path == output
    assert calls == [("es_test", "Texto", tmp_path)]


def test_speechnote_adapter_rejects_unsupported_controls_without_invocation(
    tmp_path: Path,
) -> None:
    calls = 0

    def forbidden(*_args, **_kwargs):
        nonlocal calls
        calls += 1

    provider = SpeechNoteProvider(tmp_path, synthesizer=forbidden)
    result = provider.synthesize(
        SynthesisRequest(
            "Texto",
            tmp_path / "speech.wav",
            model_id="es_test",
            speed=1.2,
        )
    )

    assert result.ok is False
    assert result.error_code is ProviderErrorCode.UNSUPPORTED_CAPABILITY
    assert "velocidad" in (result.message or "")
    assert calls == 0


def test_speechnote_backend_error_maps_to_common_misconfiguration(tmp_path: Path) -> None:
    def fail(*_args, **_kwargs):
        raise speechnote.SpeechNoteSynthesisError(
            speechnote.SpeechNoteSynthesisResult(
                False,
                None,
                speechnote.SpeechNoteErrorCode.EXTERNAL_ACTIONS_DISABLED,
                "Habilita acciones externas",
            )
        )

    result = SpeechNoteProvider(tmp_path, synthesizer=fail).synthesize(
        SynthesisRequest("Texto", tmp_path / "speech.wav", model_id="es_test")
    )

    assert result.error_code is ProviderErrorCode.PROVIDER_MISCONFIGURED
    assert result.backend_error_code == "external_actions_disabled"


class FakeQwenClient:
    def health(self):
        return {"ok": True, "state": "idle", "model": DEFAULT_MODEL, "last_error": None}

    def preflight(self):
        return {"allowed": True, "blockers": []}

    def capabilities(self):
        return {
            "speakers": ["serena", "ryan"],
            "languages": ["spanish", "english"],
            "supports_instruct": False,
            "supports_voice_cloning": False,
            "supports_sampling_controls": True,
            "supports_speaker_selection": True,
            "supports_language_selection": True,
        }

    def diagnostic(self):
        return {"ok": True, "runtime": "isolated"}


def test_qwen_adapter_discovers_capabilities_and_translates_request(tmp_path: Path) -> None:
    calls: list[tuple[object, ...]] = []

    def synthesize(*args, **kwargs):
        calls.append((*args, kwargs))
        output = args[4]
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"RIFF-qwen-test")
        return {"elapsed_seconds": 0.25}

    provider = QwenProvider(
        tmp_path,
        synthesizer=synthesize,
        client_factory=FakeQwenClient,
    )

    status = provider.get_status()
    capabilities = provider.get_capabilities()
    assert status.available is True
    assert status.active_model_id == DEFAULT_MODEL
    assert capabilities.voice_selection is True
    assert capabilities.language_selection is True
    assert capabilities.sampling_controls is True
    assert capabilities.requires_gpu is True
    assert [voice.voice_id for voice in provider.list_voices()] == ["serena", "ryan"]
    assert [language.language_id for language in provider.list_languages()] == [
        "spanish",
        "english",
    ]
    assert provider.get_backend_diagnostic() == {"ok": True, "runtime": "isolated"}

    output = tmp_path / "qwen.wav"
    result = provider.synthesize(
        SynthesisRequest(
            "Texto",
            output,
            voice_id="serena",
            language="spanish",
            sampling=SamplingOptions(seed=7, temperature=0.8),
        )
    )
    assert result.ok is True
    assert result.elapsed_seconds == 0.25
    assert calls[0][0:3] == ("serena", "Texto", "spanish")
    assert calls[0][3]["seed"] == 7
    assert calls[0][3]["temperature"] == 0.8


def test_qwen_adapter_reports_unavailable_and_rejects_unsupported_instruct(
    tmp_path: Path,
) -> None:
    def offline():
        raise RuntimeError("Backend apagado")

    unavailable = QwenProvider(tmp_path, client_factory=offline).get_status()
    assert unavailable.available is False
    assert unavailable.state is ProviderState.NOT_RUNNING

    def missing_runtime():
        raise QwenClientError(
            "No existe el runtime Qwen",
            code="qwen_runtime_not_found",
        )

    missing = QwenProvider(tmp_path, client_factory=missing_runtime).get_status()
    assert missing.available is False
    assert missing.state is ProviderState.NOT_INSTALLED

    calls = 0

    def forbidden(*_args, **_kwargs):
        nonlocal calls
        calls += 1

    provider = QwenProvider(tmp_path, synthesizer=forbidden, discover_backend=False)
    result = provider.synthesize(
        SynthesisRequest(
            "Texto",
            tmp_path / "qwen.wav",
            voice_id="serena",
            language="spanish",
            instruction_text="Habla con entusiasmo",
        )
    )
    assert result.error_code is ProviderErrorCode.UNSUPPORTED_CAPABILITY
    assert calls == 0
