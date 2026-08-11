from __future__ import annotations

from pathlib import Path

import pytest

from dialogue_studio.audio import AudioInfo
from dialogue_studio.human_recordings import import_human_recording
from dialogue_studio.models import DialogueProject, SpeakerTTSConfig
from dialogue_studio.service import generate_utterance, update_speaker_tts
from dialogue_studio.tts import (
    ProviderCapabilities,
    ProviderErrorCode,
    ProviderRegistry,
    ProviderSynthesisError,
    SynthesisRequest,
    SynthesisResult,
)


class RecordingProvider:
    display_name = "Proveedor de prueba"

    def __init__(
        self,
        provider_id: str,
        capabilities: ProviderCapabilities,
        result_code: ProviderErrorCode | None = None,
    ) -> None:
        self.provider_id = provider_id
        self.capabilities = capabilities
        self.result_code = result_code
        self.requests: list[SynthesisRequest] = []

    def get_status(self):  # pragma: no cover - generation does not probe status
        raise NotImplementedError

    def get_capabilities(self, model_id=None):
        return self.capabilities

    def list_models(self):
        return ()

    def list_voices(self, model_id=None):
        return ()

    def list_languages(self, model_id=None):
        return ()

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        self.requests.append(request)
        if self.result_code is not None:
            return SynthesisResult(
                False,
                self.provider_id,
                error_code=self.result_code,
                message="Fallo del proveedor seleccionado",
            )
        request.output_path.parent.mkdir(parents=True, exist_ok=True)
        request.output_path.write_bytes(b"RIFF-service-test")
        return SynthesisResult(True, self.provider_id, request.output_path)


def _normalizer(make_wav):
    def normalize(_source, destination):
        make_wav(destination, duration=0.1)
        return AudioInfo("pcm_s16le", 48_000, 1, 0.1)

    return normalize


def test_generation_routes_a_common_request_through_selected_registry_provider(
    make_wav,
    tmp_path: Path,
) -> None:
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "Texto por abstracción"
    update_speaker_tts(
        project,
        utterance.speaker_id,
        SpeakerTTSConfig(
            provider="qwen",
            voice_id="serena",
            voice_label="Serena",
            language="spanish",
            generation_options={"seed": 17, "temperature": 0.8},
        ),
    )
    speech = RecordingProvider(
        "speechnote",
        ProviderCapabilities(model_selection=True),
    )
    qwen = RecordingProvider(
        "qwen",
        ProviderCapabilities(
            voice_selection=True,
            language_selection=True,
            seed_control=True,
            sampling_controls=True,
            requires_gpu=True,
        ),
    )
    project_dir = tmp_path / "project"
    project_dir.mkdir()

    generate_utterance(
        project,
        project_dir,
        utterance.utterance_id,
        tmp_path,
        provider_registry=ProviderRegistry((speech, qwen)),
        normalizer=_normalizer(make_wav),
    )

    assert speech.requests == []
    assert len(qwen.requests) == 1
    request = qwen.requests[0]
    assert request.voice_id == "serena"
    assert request.model_id is None
    assert request.language == "spanish"
    assert request.sampling is not None
    assert request.sampling.seed == 17
    assert utterance.status == "ready"


def test_selected_provider_failure_does_not_fall_back_to_another_provider(
    tmp_path: Path,
) -> None:
    project = DialogueProject.sample()
    utterance = project.utterances[0]
    selected = RecordingProvider(
        "speechnote",
        ProviderCapabilities(model_selection=True),
        ProviderErrorCode.PROVIDER_UNAVAILABLE,
    )
    fallback = RecordingProvider(
        "qwen",
        ProviderCapabilities(voice_selection=True, language_selection=True),
    )
    project_dir = tmp_path / "project"
    project_dir.mkdir()

    with pytest.raises(ProviderSynthesisError) as captured:
        generate_utterance(
            project,
            project_dir,
            utterance.utterance_id,
            tmp_path,
            provider_registry=ProviderRegistry((selected, fallback)),
        )

    assert captured.value.result.error_code is ProviderErrorCode.PROVIDER_UNAVAILABLE
    assert len(selected.requests) == 1
    assert fallback.requests == []
    assert utterance.status == "error"


def test_human_recording_bypasses_provider_registry(make_wav, tmp_path: Path) -> None:
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "Voz humana"
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "human.wav")
    import_human_recording(project, project_dir, utterance.utterance_id, source, source.name)
    provider = RecordingProvider(
        "speechnote",
        ProviderCapabilities(model_selection=True),
    )

    with pytest.raises(ValueError, match="grabación humana"):
        generate_utterance(
            project,
            project_dir,
            utterance.utterance_id,
            tmp_path,
            provider_registry=ProviderRegistry((provider,)),
        )

    assert provider.requests == []
