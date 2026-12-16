from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from dialogue_studio.audio import probe_audio
from dialogue_studio.kitten_client import DEFAULT_KITTEN_MODEL, KittenClientError
from dialogue_studio.kitten_service import KittenRuntime
from dialogue_studio.models import DialogueProject, SpeakerTTSConfig, UtteranceTTSOverride
from dialogue_studio.service import (
    add_utterance,
    build_master,
    generate_utterance,
    update_speaker_tts,
    update_utterance_tts_override,
)
from dialogue_studio.srt_export import build_srt
from dialogue_studio.tts import (
    ProviderErrorCode,
    ProviderRegistry,
    ProviderSynthesisError,
    QwenProvider,
    SynthesisRequest,
    create_provider_registry,
)
from dialogue_studio.tts.kitten_provider import KittenProvider


class FakeKittenClient:
    def __init__(self, make_wav, *, unavailable: bool = False) -> None:
        self.make_wav = make_wav
        self.unavailable = unavailable
        self.requests: list[tuple[str, str, str, str, float]] = []

    def health(self):
        if self.unavailable:
            raise KittenClientError("Servicio cerrado", code="offline")
        return {"state": "ready", "model": DEFAULT_KITTEN_MODEL, "version": "0.9.8"}

    def catalog(self, _model_id):
        return {"voices": {"es": ["Sofia", "Elena", "Pablo", "Mateo"]}}

    def synthesize(self, text, output_path, _root, *, model_id, voice, language, speed=1.0):
        if self.unavailable:
            raise KittenClientError("Servicio cerrado", code="offline")
        self.requests.append((text, model_id, voice, language, speed))
        duration = (0.1, 0.2, 0.15)[len(self.requests) - 1]
        self.make_wav(output_path, rate=24_000, duration=duration)
        return {"output_path": str(output_path), "sample_rate": 24_000, "elapsed_seconds": 0.01}


def _kitten_config() -> SpeakerTTSConfig:
    return SpeakerTTSConfig(
        provider="kitten",
        model_id=DEFAULT_KITTEN_MODEL,
        voice_id="Sofia",
        voice_label="Sofia",
        language="es",
        speed=1.0,
    )


def test_kitten_registered_without_replacing_qwen(tmp_path: Path) -> None:
    registry = create_provider_registry(tmp_path)
    assert [item.provider_id for item in registry.list()] == ["speechnote", "qwen", "kitten"]
    assert isinstance(registry.get("kitten"), KittenProvider)
    assert isinstance(registry.get("qwen"), QwenProvider)


def test_kitten_dynamic_spanish_catalog_and_native_wav(make_wav, tmp_path: Path) -> None:
    client = FakeKittenClient(make_wav)
    provider = KittenProvider(tmp_path, client=client)
    assert provider.get_status().available
    assert [item.voice_id for item in provider.list_voices(DEFAULT_KITTEN_MODEL)] == [
        "Sofia",
        "Elena",
        "Pablo",
        "Mateo",
    ]
    output = tmp_path / "native.wav"
    result = provider.synthesize(
        SynthesisRequest(
            "Texto exacto",
            output,
            model_id=DEFAULT_KITTEN_MODEL,
            voice_id="Sofia",
            language="es",
        )
    )
    assert result.ok and result.output_path == output
    assert probe_audio(output).sample_rate == 24_000
    assert client.requests == [("Texto exacto", DEFAULT_KITTEN_MODEL, "Sofia", "es", 1.0)]
    missing_voice = provider.synthesize(
        SynthesisRequest(
            "Texto exacto",
            tmp_path / "missing-voice.wav",
            model_id=DEFAULT_KITTEN_MODEL,
            voice_id="Spanish",
            language="es",
        )
    )
    assert missing_voice.error_code is ProviderErrorCode.INVALID_REQUEST
    assert len(client.requests) == 1
    invalid = provider.synthesize(
        SynthesisRequest(
            "Texto exacto",
            tmp_path / "invalid.wav",
            model_id=DEFAULT_KITTEN_MODEL,
            voice_id="Sofia",
            language="es",
            sampling=None,
            emotion="joyful",
        )
    )
    assert invalid.error_code is ProviderErrorCode.UNSUPPORTED_CAPABILITY


def test_unavailable_kitten_does_not_call_other_provider(make_wav, tmp_path: Path) -> None:
    client = FakeKittenClient(make_wav, unavailable=True)
    kitten = KittenProvider(tmp_path, client=client)
    assert not kitten.get_status().available
    project = DialogueProject.new("Prueba sin backend")
    project.utterances[0].text = "Texto conservado"
    update_speaker_tts(project, project.speakers[0].speaker_id, _kitten_config())
    qwen_calls: list[str] = []

    def qwen(_voice, text, _language, _options, output):
        qwen_calls.append(text)
        make_wav(output, rate=24_000)

    registry = ProviderRegistry(
        (kitten, QwenProvider(tmp_path, synthesizer=qwen, discover_backend=False))
    )
    with pytest.raises(ProviderSynthesisError) as captured:
        generate_utterance(
            project,
            tmp_path / "project",
            project.utterances[0].utterance_id,
            tmp_path,
            provider_registry=registry,
        )
    assert captured.value.result.error_code is ProviderErrorCode.PROVIDER_UNAVAILABLE
    assert qwen_calls == []
    assert project.utterances[0].text == "Texto conservado"

    update_speaker_tts(
        project,
        project.speakers[0].speaker_id,
        SpeakerTTSConfig(provider="qwen", voice_id="serena", language="spanish"),
    )
    generated = generate_utterance(
        project,
        tmp_path / "project",
        project.utterances[0].utterance_id,
        tmp_path,
        provider_registry=registry,
    )
    assert generated.status == "ready"
    assert qwen_calls == ["Texto conservado"]


def test_kitten_project_preserves_text_and_uses_real_wav_timing(make_wav, tmp_path: Path) -> None:
    project = DialogueProject.new("KittenTTS_Integration_Test")
    project.pause_ms = 250
    texts = ["Primera frase.", "Segunda frase.", "Tercera frase."]
    project.utterances[0].text = texts[0]
    for text in texts[1:]:
        add_utterance(project, text=text)
    update_speaker_tts(project, project.speakers[0].speaker_id, _kitten_config())
    client = FakeKittenClient(make_wav)
    registry = ProviderRegistry((KittenProvider(tmp_path, client=client),))
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    for utterance in project.utterances:
        generate_utterance(
            project,
            project_dir,
            utterance.utterance_id,
            tmp_path,
            provider_registry=registry,
            force_regenerate=True,
        )
        info = probe_audio(project_dir / utterance.audio_relative_path)
        assert info.sample_rate == 48_000 and info.channels == 1
        assert utterance.status == "ready"
    master, info = build_master(project, project_dir)
    assert master.is_file()
    assert info.duration_seconds == pytest.approx(0.95, abs=0.001)
    srt = build_srt(project, project_dir)
    assert "00:00:00,350 --> 00:00:00,550" in srt
    assert "00:00:00,800 --> 00:00:00,950" in srt
    assert all(text in srt for text in texts)
    assert [utterance.text for utterance in project.utterances] == texts


def test_kitten_model_and_voice_round_trip_without_changing_old_qwen() -> None:
    project = DialogueProject.new()
    update_speaker_tts(project, project.speakers[0].speaker_id, _kitten_config())
    project.utterances[0].tts_override = UtteranceTTSOverride(
        model_id=DEFAULT_KITTEN_MODEL, voice_id="Elena", speed=1.25
    )
    saved = project.to_dict()
    assert saved["speakers"][0]["tts"]["model_id"] == DEFAULT_KITTEN_MODEL
    assert saved["speakers"][0]["tts"]["voice_id"] == "Sofia"
    assert saved["speakers"][0]["tts"]["speed"] == 1.0
    restored = DialogueProject.from_dict(saved)
    assert restored.speakers[0].tts_config == _kitten_config()
    assert restored.utterances[0].tts_override.model_id == DEFAULT_KITTEN_MODEL
    assert restored.utterances[0].tts_override.speed == 1.25

    legacy = DialogueProject.new()
    update_speaker_tts(
        legacy,
        legacy.speakers[0].speaker_id,
        SpeakerTTSConfig(provider="qwen", voice_id="serena", language="spanish"),
    )
    saved_qwen = legacy.to_dict()
    assert "model_id" not in saved_qwen["speakers"][0]["tts"]
    assert DialogueProject.from_dict(saved_qwen).speakers[0].tts_config.provider == "qwen"


def test_kitten_utterance_override_passes_speed_to_native_api(make_wav, tmp_path: Path) -> None:
    project = DialogueProject.new("Velocidad Kitten")
    project.utterances[0].text = "Una prueba corta de velocidad."
    update_speaker_tts(project, project.speakers[0].speaker_id, _kitten_config())
    project.utterances[0].tts_override = UtteranceTTSOverride(speed=1.25)
    client = FakeKittenClient(make_wav)
    registry = ProviderRegistry((KittenProvider(tmp_path, client=client),))
    directory = tmp_path / "project"
    directory.mkdir()
    generate_utterance(
        project, directory, project.utterances[0].utterance_id, tmp_path, provider_registry=registry
    )
    assert client.requests == [
        ("Una prueba corta de velocidad.", DEFAULT_KITTEN_MODEL, "Sofia", "es", 1.25)
    ]


def test_qwen_and_kitten_can_share_order_master_and_srt(make_wav, tmp_path: Path) -> None:
    project = DialogueProject.new("Motores combinados")
    project.pause_ms = 200
    project.utterances[0].text = "Primero habla Qwen."
    update_speaker_tts(
        project,
        project.speakers[0].speaker_id,
        SpeakerTTSConfig(provider="qwen", voice_id="serena", language="spanish"),
    )
    second = add_utterance(project, text="Después habla KittenTTS.")
    update_utterance_tts_override(
        project,
        second.utterance_id,
        UtteranceTTSOverride(
            provider="kitten",
            model_id=DEFAULT_KITTEN_MODEL,
            voice_id="Sofia",
            language="es",
            speed=1.0,
        ),
    )
    qwen_calls: list[str] = []

    def qwen(_voice, text, _language, _options, output):
        qwen_calls.append(text)
        make_wav(output, rate=24_000, duration=0.2)

    client = FakeKittenClient(make_wav)
    registry = ProviderRegistry(
        (
            QwenProvider(tmp_path, synthesizer=qwen, discover_backend=False),
            KittenProvider(tmp_path, client=client),
        )
    )
    directory = tmp_path / "project"
    directory.mkdir()
    for item in project.utterances:
        generate_utterance(
            project, directory, item.utterance_id, tmp_path, provider_registry=registry
        )
    assert [item.synthesis_provenance.provider_id for item in project.utterances] == [
        "qwen",
        "kitten",
    ]
    assert qwen_calls == ["Primero habla Qwen."]
    assert client.requests[0][0] == "Después habla KittenTTS."
    master, info = build_master(project, directory)
    assert master.is_file() and info.sample_rate == 48_000
    srt = build_srt(project, directory)
    assert "Primero habla Qwen." in srt and "Después habla KittenTTS." in srt


def test_runtime_constructs_each_model_once(monkeypatch, tmp_path: Path) -> None:
    calls: list[str] = []

    class FakeModel:
        languages = ["es"]
        available_voices = {"es": ["Sofia"]}
        sample_rate = 24_000

        def __init__(self, model_id, **_options):
            calls.append(model_id)

    monkeypatch.setitem(sys.modules, "kittenml", types.SimpleNamespace(KittenTTS=FakeModel))
    runtime = KittenRuntime(tmp_path)
    assert runtime.load(DEFAULT_KITTEN_MODEL) is runtime.load(DEFAULT_KITTEN_MODEL)
    assert calls == [DEFAULT_KITTEN_MODEL]
