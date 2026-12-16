from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

import dialogue_studio.ui as ui
from dialogue_studio.audio import AudioInfo, has_ffmpeg
from dialogue_studio.human_recordings import import_human_recording
from dialogue_studio.kitten_client import DEFAULT_KITTEN_MODEL
from dialogue_studio.models import DialogueProject, SpeakerTTSConfig, effective_tts_config
from dialogue_studio.paths import AppPaths
from dialogue_studio.qwen_gpu_safety import GpuSafetyPolicy
from dialogue_studio.qwen_preview import QwenPreview
from dialogue_studio.recovery import LEGACY_BUSY_MESSAGE
from dialogue_studio.service import add_utterance
from dialogue_studio.speechnote import TTSModel
from dialogue_studio.storage import ProjectStore
from dialogue_studio.synthesis import SynthesisCoordinator
from dialogue_studio.tts import (
    ProviderCapabilities,
    ProviderRegistry,
    ProviderState,
    ProviderStatus,
    SynthesisResult,
    TTSLanguageInfo,
    TTSVoiceInfo,
)
from dialogue_studio.video_render import probe_rendered_mp4, probe_rendered_webm
from dialogue_studio.voice_profiles import VoiceBinding, VoiceProfile


def _button(app: AppTest, label: str, occurrence: int = 0):
    return [button for button in app.button if button.label == label][occurrence]


def _keyed(elements, key: str):
    return next(element for element in elements if element.key == key)


def _diagnostics(*, tts_available: bool, qwen_available: bool = False) -> dict[str, object]:
    return {
        "flatpak": tts_available,
        "installed": tts_available,
        "open": tts_available,
        "external_actions_enabled": tts_available,
        "ffmpeg": True,
        "models": [
            TTSModel("es_piper_mx_claude_high", "Profesor"),
            TTSModel("es_piper_es_sharvard_medium_1", "Estudiante"),
        ],
        "active": (TTSModel("es_piper_mx_claude_high", "Profesor") if tts_available else None),
        "error": None if tts_available else "Speech Note no está disponible",
        "speechnote_status": "available" if tts_available else "not_installed",
        "speechnote_version": "4.8.4" if tts_available else None,
        "qwen": {
            "ok": qwen_available,
            "state": "idle" if qwen_available else "offline",
            "model": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            "gpu": "Fake RTX" if qwen_available else None,
            "model_loaded": qwen_available,
            "vram_free_bytes": 4 * 1024**3 if qwen_available else None,
            "vram_total_bytes": 8 * 1024**3 if qwen_available else None,
            "supports_instruct": False,
        },
        "qwen_capabilities": {
            "speakers": [
                "aiden",
                "dylan",
                "eric",
                "ono_anna",
                "ryan",
                "serena",
                "sohee",
                "uncle_fu",
                "vivian",
            ],
            "languages": ["auto", "english", "spanish"],
            "supports_instruct": False,
            "supports_voice_design": False,
            "supports_voice_cloning": False,
            "supports_sampling_controls": True,
            "supports_speaker_selection": True,
            "supports_language_selection": True,
        },
    }


def test_sidebar_shows_speechnote_availability_version_and_active_model(
    monkeypatch, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Música")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=True))

    app = AppTest.from_file("app.py", default_timeout=30).run()

    assert not app.exception
    assert any("Speech Note Disponible" in item.value for item in app.markdown)
    assert any("versión 4.8.4" in item.value for item in app.markdown)
    assert any(
        item.value == "Speech Note · modelo activo · Profesor (es_piper_mx_claude_high)"
        for item in app.caption
    )


def test_pending_summary_and_action_render_without_provider_synthesis(
    monkeypatch,
    tmp_path: Path,
) -> None:
    class RenderOnlyProvider:
        provider_id = "speechnote"
        display_name = "Render-only Speech Note"

        def __init__(self) -> None:
            self.synthesis_calls = 0

        def get_status(self):
            return ProviderStatus(self.provider_id, True, ProviderState.AVAILABLE)

        def get_capabilities(self, model_id=None):
            return ProviderCapabilities(model_selection=True)

        def get_identity_options(self, request):
            return {"adapter": "render-only"}

        def list_models(self):
            return ()

        def list_voices(self, model_id=None):
            return ()

        def list_languages(self, model_id=None):
            return ()

        def synthesize(self, request):
            self.synthesis_calls += 1
            return SynthesisResult(True, self.provider_id, request.output_path)

    paths = AppPaths(tmp_path / "Música")
    provider = RenderOnlyProvider()
    registry = ProviderRegistry((provider,))
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=True))
    monkeypatch.setattr(ui, "create_provider_registry", lambda _root: registry)

    app = AppTest.from_file("app.py", default_timeout=30).run()

    metrics = {metric.label: metric.value for metric in app.metric}
    assert not app.exception
    assert metrics["DRAFT"] == "1"
    assert metrics["READY"] == "0"
    assert any("Pendientes de generar: 1" in item.value for item in app.caption)
    assert not _button(app, "Generar pendientes").disabled
    assert provider.synthesis_calls == 0


def test_app_loads_sample_edits_adds_and_reorders_without_synthesis(
    monkeypatch, tmp_path: Path
) -> None:
    calls = []
    paths = AppPaths(tmp_path / "Música")
    diagnostics = _diagnostics(tts_available=True)
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: diagnostics)

    def fake_generate(project, project_dir, utterance_id, controlled_root, **kwargs):
        calls.append(utterance_id)
        utterance = next(item for item in project.utterances if item.utterance_id == utterance_id)
        utterance.status = "ready"
        utterance.duration_seconds = 0.25
        return utterance

    monkeypatch.setattr(ui, "generate_utterance", fake_generate)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    assert calls == []
    assert app.title[0].value == "Diálogo sin título"

    _button(app, "Ejemplo").click().run()
    assert not app.exception
    assert app.title[0].value == "Cómo aprende una red neuronal"
    assert len(app.session_state.project.speakers) == 2
    assert len(app.session_state.project.utterances) == 3
    assert calls == []

    first_id = app.session_state.project.utterances[0].utterance_id
    first_text = next(area for area in app.text_area if area.key == f"utterance-text-{first_id}")
    first_text.set_value("Texto editado").run()
    assert app.session_state.project.utterances[0].text == "Texto editado"
    assert calls == []
    assert not _keyed(app.button, f"generate-{first_id}").disabled
    assert not _button(app, "Generar pendientes").disabled

    _button(app, "↓", 0).click().run()
    assert app.session_state.project.utterances[1].utterance_id == first_id
    _button(app, "＋ Añadir intervención").click().run()
    assert len(app.session_state.project.utterances) == 4

    target = app.session_state.project.utterances[0]
    _button(app, "Generar audio", 0).click().run()
    assert calls == [target.utterance_id]
    assert app.session_state.project.utterances[0].status == "ready"


def test_editing_remains_available_when_speechnote_is_unavailable(
    monkeypatch, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Música")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=False))
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    utterance = app.session_state.project.utterances[0]

    assert not _button(app, "＋ Añadir intervención").disabled
    assert not _keyed(app.button, f"duplicate-{utterance.utterance_id}").disabled
    assert not _keyed(app.button, f"delete-{utterance.utterance_id}").disabled
    assert _keyed(app.button, f"up-{utterance.utterance_id}").disabled
    assert _keyed(app.button, f"down-{utterance.utterance_id}").disabled
    assert not _button(app, "Guardar proyecto").disabled
    assert not _keyed(app.text_area, f"utterance-text-{utterance.utterance_id}").disabled
    assert not _keyed(app.selectbox, f"utterance-speaker-{utterance.utterance_id}").disabled
    assert _keyed(app.button, f"generate-{utterance.utterance_id}").disabled
    assert not _button(app, "Exportar proyecto ZIP").disabled
    assert _keyed(app.download_button, "export-srt-subtitles").disabled
    assert any("Falta audio en" in item.value for item in app.warning)

    utterance.audio_relative_path = "audio/normalized/previous.wav"
    utterance.status = "ready"
    app.run()
    assert _keyed(app.button, f"generate-{utterance.utterance_id}").label == "Regenerar audio"
    assert _keyed(app.button, f"generate-{utterance.utterance_id}").disabled

    _keyed(app.button, f"duplicate-{utterance.utterance_id}").click().run()
    assert len(app.session_state.project.utterances) == 2
    duplicate = app.session_state.project.utterances[1]
    _keyed(app.button, f"delete-{duplicate.utterance_id}").click().run()
    assert len(app.session_state.project.utterances) == 1
    _button(app, "＋ Añadir intervención").click().run()
    assert len(app.session_state.project.utterances) == 2


def test_human_recording_source_uses_file_import_and_disables_tts(
    monkeypatch, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Música")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=True))
    app = AppTest.from_file("app.py", default_timeout=30).run()
    utterance = app.session_state.project.utterances[0]
    source_key = f"utterance-audio-source-{utterance.utterance_id}-speechnote"

    _keyed(app.selectbox, source_key).select("human_recording").run()

    utterance = app.session_state.project.utterances[0]
    assert utterance.audio_source_kind == "human_recording"
    assert _keyed(app.button, f"generate-{utterance.utterance_id}").disabled
    assert app.get("file_uploader")
    assert any(
        "no activa el micrófono" in str(item.help).lower() for item in app.get("file_uploader")
    )


def test_audio_source_options_persist_without_changing_the_assigned_voice_profile(
    monkeypatch, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Música")
    store = ProjectStore(paths)
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(
        ui, "system_diagnostics", lambda: _diagnostics(tts_available=True, qwen_available=True)
    )
    project = DialogueProject.new("Prueba de orígenes")
    speaker = project.speakers[0]
    qwen = SpeakerTTSConfig(provider="qwen", voice_id="serena", language="spanish")
    speaker.tts = qwen
    profile = VoiceProfile.create(
        "Perfil KittenTTS",
        binding=VoiceBinding("kitten", DEFAULT_KITTEN_MODEL, "Elena", "es"),
    )
    project.voice_profiles.append(profile)
    speaker.voice_profile_id = profile.profile_id
    utterance = project.utterances[0]
    utterance.text = "Hola, ¿qué tal?"
    other = add_utterance(project, project.speakers[1].speaker_id, "Otra intervención")
    directory = store.save(project)
    source_key = f"utterance-audio-source-{utterance.utterance_id}"

    app = AppTest.from_file("app.py", default_timeout=30).run()
    _button(app, "Abrir seleccionado").click().run()
    other_speaker = _keyed(app.selectbox, f"utterance-speaker-{other.utterance_id}")
    other_speaker.select(speaker.speaker_id).run()
    assert _keyed(app.selectbox, f"utterance-audio-source-{other.utterance_id}-kitten").value == (
        "kitten"
    )
    source = _keyed(app.selectbox, f"{source_key}-speechnote")
    assert source.options == ["Grabación humana", "Qwen3-TTS", "KittenTTS"]

    source.select("kitten").run()
    assert not app.exception
    assert any("KittenTTS no está disponible." in item.value for item in app.warning)
    assert _keyed(app.button, f"generate-{utterance.utterance_id}").disabled
    saved = store.load(directory)
    assert saved.utterances[0].audio_source_kind == "kitten"
    kitten = effective_tts_config(saved, saved.utterances[0])
    assert (kitten.provider, kitten.model_id, kitten.voice_id) == (
        "kitten",
        DEFAULT_KITTEN_MODEL,
        "Elena",
    )

    _keyed(app.selectbox, f"{source_key}-kitten").select("qwen").run()
    assert not app.exception
    assert not _keyed(app.button, f"generate-{utterance.utterance_id}").disabled
    saved = store.load(directory)
    assert saved.utterances[0].audio_source_kind == "qwen"
    assert saved.utterances[1].audio_source_kind == "kitten"
    assert effective_tts_config(saved, saved.utterances[0]) == qwen
    assert saved.speakers[0].tts_config == qwen
    assert saved.speakers[0].voice_profile_id == profile.profile_id
    assert saved.voice_profiles == [profile]


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
def test_human_recording_downloads_distinguish_original_normalized_and_mp3(
    monkeypatch, make_wav, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Música")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=False))
    app = AppTest.from_file("app.py", default_timeout=30).run()
    _button(app, "Guardar proyecto").click().run()
    project = app.session_state.project
    utterance = project.utterances[0]
    directory = Path(app.session_state.project_dir)
    source = make_wav(tmp_path / "original-humano.wav", rate=24_000, channels=2)
    import_human_recording(
        project,
        directory,
        utterance.utterance_id,
        source,
        source.name,
    )
    app.session_state.reset_project_widgets = True
    app.run()

    assert (
        _keyed(
            app.download_button,
            f"human-original-{utterance.utterance_id}",
        ).label
        == "Descargar original humano"
    )
    assert (
        _keyed(
            app.download_button,
            f"human-normalized-{utterance.utterance_id}",
        ).label
        == "Descargar WAV normalizado"
    )
    assert (
        _keyed(
            app.download_button,
            f"intervention-export-wav-{utterance.utterance_id}",
        ).label
        == "WAV normalizado"
    )
    assert (
        _keyed(
            app.button,
            f"intervention-create-mp3-{utterance.utterance_id}",
        ).label
        == "Crear MP3 derivado"
    )


def test_speechnote_refresh_preserves_last_seen_unassigned_voices_when_closed(
    monkeypatch, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Música")
    available = _diagnostics(tts_available=True)
    available["models"] = [
        *available["models"],
        TTSModel("es_piper_mx_ald_extra", "Voz extra no asignada"),
    ]
    current = {"diagnostics": available}
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: current["diagnostics"])

    app = AppTest.from_file("app.py", default_timeout=30).run()
    speaker = app.session_state.project.speakers[0]
    configured_voice = speaker.tts_config.voice_id
    voice_menu = _keyed(app.selectbox, f"speaker-voice-{speaker.speaker_id}")
    assert "Voz extra no asignada" in voice_menu.options
    assert _button(app, "Actualizar proveedores TTS")

    closed = _diagnostics(tts_available=False)
    closed["models"] = []
    current["diagnostics"] = closed
    app.run()

    speaker = app.session_state.project.speakers[0]
    voice_menu = _keyed(app.selectbox, f"speaker-voice-{speaker.speaker_id}")
    assert any(option.startswith("Voz extra no asignada") for option in voice_menu.options)
    assert speaker.tts_config.voice_id == configured_voice
    assert _button(app, "Actualizar proveedores TTS")


def test_speaker_voice_uses_model_default_only_before_widget_state_exists(
    monkeypatch, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Música")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=True))
    calls = []
    update = ui.update_speaker_tts

    def tracked_update(project, speaker_id, config):
        calls.append((speaker_id, config.voice_id))
        update(project, speaker_id, config)

    monkeypatch.setattr(ui, "update_speaker_tts", tracked_update)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    speaker = app.session_state.project.speakers[0]
    key = f"speaker-voice-{speaker.speaker_id}"
    options = ["voice-a", "voice-b"]

    assert ui._selectbox_model_default({}, key, options, "voice-b") == {"index": 1}
    assert ui._selectbox_model_default({key: "voice-b"}, key, options, "voice-b") == {}

    voice = _keyed(app.selectbox, key)
    voice.select("es_piper_es_sharvard_medium_1").run()
    app.run()

    assert calls == [(speaker.speaker_id, "es_piper_es_sharvard_medium_1")]
    assert app.session_state.project.speakers[0].tts_config.voice_id == (
        "es_piper_es_sharvard_medium_1"
    )
    assert _keyed(app.selectbox, key).value == "es_piper_es_sharvard_medium_1"


def test_individual_export_controls_require_ready_audio_and_keep_uuid_keys(
    monkeypatch, make_wav, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Música")
    diagnostics = _diagnostics(tts_available=False)
    diagnostics["ffmpeg"] = False
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: diagnostics)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    utterance = app.session_state.project.utterances[0]
    wav_key = f"intervention-export-wav-{utterance.utterance_id}"
    mp3_create_key = f"intervention-create-mp3-{utterance.utterance_id}"

    assert _keyed(app.download_button, wav_key).disabled
    assert _keyed(app.button, mp3_create_key).disabled
    assert any("genera primero" in item.value.lower() for item in app.caption)

    _button(app, "Guardar proyecto").click().run()
    project_dir = Path(app.session_state.project_dir)
    audio = make_wav(project_dir / "audio" / "normalized" / f"{utterance.utterance_id}.wav")
    utterance = app.session_state.project.utterances[0]
    utterance.audio_relative_path = audio.relative_to(project_dir).as_posix()
    utterance.sha256 = ui.sha256_file(audio)
    utterance.duration_seconds = 0.1
    utterance.status = "ready"
    app.run()

    assert not _keyed(app.download_button, wav_key).disabled
    assert _keyed(app.button, mp3_create_key).disabled
    assert any("necesita ffmpeg" in item.value.lower() for item in app.caption)

    _button(app, "＋ Añadir intervención").click().run()
    duplicate = app.session_state.project.utterances[1]
    assert duplicate.utterance_id != utterance.utterance_id
    assert _keyed(app.download_button, f"intervention-export-wav-{duplicate.utterance_id}").disabled
    _keyed(app.button, f"up-{duplicate.utterance_id}").click().run()
    assert not _keyed(app.download_button, wav_key).disabled


@pytest.mark.skipif(not ui.has_ffmpeg(), reason="FFmpeg no disponible")
def test_individual_mp3_button_converts_once_then_exposes_download(
    monkeypatch, make_wav, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Música")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=False))
    calls = []
    prepare = ui.prepare_individual_mp3

    def tracked_prepare(source, temporary_root, utterance_id):
        calls.append((source, utterance_id))
        return prepare(source, temporary_root, utterance_id)

    monkeypatch.setattr(ui, "prepare_individual_mp3", tracked_prepare)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    utterance = app.session_state.project.utterances[0]
    _button(app, "Guardar proyecto").click().run()
    project_dir = Path(app.session_state.project_dir)
    audio = make_wav(project_dir / "audio" / "normalized" / f"{utterance.utterance_id}.wav")
    utterance = app.session_state.project.utterances[0]
    utterance.audio_relative_path = audio.relative_to(project_dir).as_posix()
    utterance.sha256 = ui.sha256_file(audio)
    utterance.duration_seconds = 0.1
    utterance.status = "ready"
    app.run()

    _keyed(app.button, f"intervention-create-mp3-{utterance.utterance_id}").click().run()

    mp3_key = f"intervention-export-mp3-{utterance.utterance_id}"
    assert calls == [(audio, utterance.utterance_id)]
    assert _keyed(app.download_button, mp3_key).label == "Descargar MP3"
    assert app.session_state.project.utterances[0].audio_relative_path == (
        audio.relative_to(project_dir).as_posix()
    )
    app.run()
    assert calls == [(audio, utterance.utterance_id)]
    assert _keyed(app.download_button, mp3_key)


def test_stale_legacy_busy_flag_recovers_without_locking_editing(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        ui.AppPaths,
        "discover",
        classmethod(lambda cls: AppPaths(tmp_path / "Music")),
    )
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=False))
    app = AppTest.from_file("app.py", default_timeout=30).run()
    utterance = app.session_state.project.utterances[0]
    app.session_state.busy = True
    app.run()
    assert not app.exception
    assert "busy" not in app.session_state.filtered_state
    assert not _button(app, "＋ Añadir intervención").disabled
    assert not _keyed(app.button, f"duplicate-{utterance.utterance_id}").disabled
    assert not _keyed(app.button, f"delete-{utterance.utterance_id}").disabled


def test_ready_audio_plays_then_text_edit_marks_it_stale(
    monkeypatch, make_wav, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Música")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=True))
    app = AppTest.from_file("app.py", default_timeout=30).run()
    utterance = app.session_state.project.utterances[0]
    text_area = _keyed(app.text_area, f"utterance-text-{utterance.utterance_id}")
    text_area.set_value("Audio vigente").run()
    _button(app, "Guardar proyecto").click().run()
    directory = Path(app.session_state.project_dir)
    relative = f"audio/normalized/{utterance.utterance_id}.wav"
    make_wav(directory / relative)
    utterance = app.session_state.project.utterances[0]
    utterance.audio_relative_path = relative
    utterance.duration_seconds = 0.1
    utterance.status = "ready"
    app.run()

    assert any(expander.label == "Escuchar" for expander in app.expander)
    # A legacy-looking WAV without synthesis provenance is playable as a preview,
    # but cannot be treated as current dialogue audio.
    assert _button(app, "Construir diálogo").disabled
    srt_download = _keyed(app.download_button, "export-srt-subtitles")
    assert not srt_download.disabled
    assert srt_download.label == "📄 Exportar subtítulos SRT"
    assert not _keyed(app.button, f"generate-{utterance.utterance_id}").disabled
    _keyed(app.text_area, f"utterance-text-{utterance.utterance_id}").set_value(
        "Audio ahora desactualizado"
    ).run()
    assert app.session_state.project.utterances[0].status == "stale"
    assert not _keyed(app.text_area, f"utterance-text-{utterance.utterance_id}").disabled
    assert any(expander.label == "Escuchar" for expander in app.expander)
    assert _button(app, "Construir diálogo").disabled
    assert _keyed(app.download_button, "export-srt-subtitles").disabled
    regenerate = _keyed(app.button, f"generate-{utterance.utterance_id}")
    assert regenerate.label == "Regenerar audio"
    assert not regenerate.disabled


def test_error_and_stale_are_regenerable_without_showing_a_live_lock(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        ui.AppPaths,
        "discover",
        classmethod(lambda cls: AppPaths(tmp_path / "Music")),
    )
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=True))
    app = AppTest.from_file("app.py", default_timeout=30).run()
    utterance = app.session_state.project.utterances[0]
    _keyed(app.text_area, f"utterance-text-{utterance.utterance_id}").set_value("Texto").run()
    utterance = app.session_state.project.utterances[0]
    utterance.status = "error"
    utterance.error_message = "Fallo anterior"
    app.run()
    regenerate = _keyed(app.button, f"generate-{utterance.utterance_id}")
    assert regenerate.label == "Regenerar audio"
    assert not regenerate.disabled
    assert not any("síntesis en curso" in item.value.lower() for item in app.error)

    utterance.status = "stale"
    app.run()
    regenerate = _keyed(app.button, f"generate-{utterance.utterance_id}")
    assert not regenerate.disabled


def test_manual_recovery_removes_persisted_busy_message(
    monkeypatch, make_wav, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Music")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=False))
    app = AppTest.from_file("app.py", default_timeout=30).run()
    utterance = app.session_state.project.utterances[0]
    _keyed(app.text_area, f"utterance-text-{utterance.utterance_id}").set_value("Texto").run()
    _button(app, "Guardar proyecto").click().run()
    directory = Path(app.session_state.project_dir)
    relative = f"audio/normalized/001-{utterance.utterance_id}.wav"
    make_wav(directory / relative)
    utterance = app.session_state.project.utterances[0]
    utterance.status = "error"
    utterance.error_message = LEGACY_BUSY_MESSAGE
    utterance.audio_relative_path = relative
    app.run()

    assert _button(app, "Recuperar síntesis interrumpida")
    assert not any("ya hay una síntesis" in item.value.lower() for item in app.error)
    _button(app, "Recuperar síntesis interrumpida").click().run()
    assert app.session_state.project.utterances[0].status == "stale"
    assert not [
        button for button in app.button if button.label == "Recuperar síntesis interrumpida"
    ]


def test_only_real_active_synthesis_shows_busy_state(monkeypatch, tmp_path: Path) -> None:
    paths = AppPaths(tmp_path / "Music")
    coordinator = SynthesisCoordinator()
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=True))
    monkeypatch.setattr(ui, "GLOBAL_SYNTHESIS_COORDINATOR", coordinator)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    utterance = app.session_state.project.utterances[0]
    active = coordinator.start(
        utterance.utterance_id,
        tmp_path / "active.wav",
        "another-session",
    )
    try:
        app.run()
        assert any("Sintetizando intervención 01" in item.value for item in app.info)
        assert _keyed(app.button, f"generate-{utterance.utterance_id}").disabled
        assert _keyed(app.text_area, f"utterance-text-{utterance.utterance_id}").disabled
        assert not _button(app, "＋ Añadir intervención").disabled
    finally:
        coordinator.clear(active.job_token)


def test_move_boundaries_and_order_survive_rerun(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        ui.AppPaths,
        "discover",
        classmethod(lambda cls: AppPaths(tmp_path / "Music")),
    )
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=False))
    app = AppTest.from_file("app.py", default_timeout=30).run()
    _button(app, "Ejemplo").click().run()
    utterances = list(app.session_state.project.utterances)
    first, middle, last = utterances
    assert _keyed(app.button, f"up-{first.utterance_id}").disabled
    assert not _keyed(app.button, f"down-{first.utterance_id}").disabled
    assert not _keyed(app.button, f"up-{middle.utterance_id}").disabled
    assert not _keyed(app.button, f"down-{middle.utterance_id}").disabled
    assert not _keyed(app.button, f"up-{last.utterance_id}").disabled
    assert _keyed(app.button, f"down-{last.utterance_id}").disabled

    _keyed(app.button, f"down-{first.utterance_id}").click().run()
    assert [item.utterance_id for item in app.session_state.project.utterances] == [
        middle.utterance_id,
        first.utterance_id,
        last.utterance_id,
    ]
    app.run()
    assert [item.order for item in app.session_state.project.utterances] == [1, 2, 3]


def test_insert_controls_preserve_uuid_scoped_widget_state_and_append(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        ui.AppPaths,
        "discover",
        classmethod(lambda cls: AppPaths(tmp_path / "Music")),
    )
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=False))
    app = AppTest.from_file("app.py", default_timeout=30).run()
    _button(app, "Ejemplo").click().run()
    original = list(app.session_state.project.utterances)
    first, middle, last = original
    first_text_key = f"utterance-text-{first.utterance_id}"
    _keyed(app.text_area, first_text_key).set_value("Cambio no guardado en A").run()

    start = _keyed(app.button, "insert-utterance-at-start")
    assert start.label == "＋ Insertar al inicio"
    for utterance in original:
        control = _keyed(app.button, f"insert-after-{utterance.utterance_id}")
        assert control.label == "＋ Insertar después"

    _keyed(app.button, f"insert-after-{middle.utterance_id}").click().run()
    after_middle = list(app.session_state.project.utterances)
    inserted = after_middle[2]
    assert [utterance.utterance_id for utterance in after_middle] == [
        first.utterance_id,
        middle.utterance_id,
        inserted.utterance_id,
        last.utterance_id,
    ]
    assert inserted.utterance_id not in {item.utterance_id for item in original}
    assert app.session_state.project.utterances[0].text == "Cambio no guardado en A"
    assert _keyed(app.text_area, first_text_key).value == "Cambio no guardado en A"
    assert _keyed(app.text_area, f"utterance-text-{middle.utterance_id}").value == middle.text
    assert _keyed(app.text_area, f"utterance-text-{last.utterance_id}").value == last.text

    _keyed(app.button, "insert-utterance-at-start").click().run()
    at_start = list(app.session_state.project.utterances)
    assert at_start[1].utterance_id == first.utterance_id
    assert at_start[3].utterance_id == inserted.utterance_id

    _button(app, "＋ Añadir intervención").click().run()
    appended = app.session_state.project.utterances[-1]
    assert appended.order == len(app.session_state.project.utterances)
    assert appended.utterance_id not in {item.utterance_id for item in at_start}


def test_save_and_reopen_preserves_added_utterances(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        ui.AppPaths,
        "discover",
        classmethod(lambda cls: AppPaths(tmp_path / "Music")),
    )
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=False))
    app = AppTest.from_file("app.py", default_timeout=30).run()
    first = app.session_state.project.utterances[0]
    _keyed(app.text_area, f"utterance-text-{first.utterance_id}").set_value("Primera").run()
    _button(app, "＋ Añadir intervención").click().run()
    second = app.session_state.project.utterances[1]
    _keyed(app.text_area, f"utterance-text-{second.utterance_id}").set_value("Segunda").run()
    project_id = app.session_state.project.project_id
    _button(app, "Guardar proyecto").click().run()

    _button(app, "Nuevo").click().run()
    assert app.session_state.project.project_id != project_id
    _button(app, "Abrir seleccionado").click().run()
    assert app.session_state.project.project_id == project_id
    assert [item.text for item in app.session_state.project.utterances] == [
        "Primera",
        "Segunda",
    ]


def test_title_directory_sync_happens_only_on_save_and_updates_active_paths(
    monkeypatch, make_wav, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Música")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=False))
    app = AppTest.from_file("app.py", default_timeout=30).run()
    project = app.session_state.project
    project_id = project.project_id
    _button(app, "Guardar proyecto").click().run()
    old_directory = Path(app.session_state.project_dir)
    assert old_directory.name == f"dialogo-sin-titulo-{project_id[:8]}"

    utterance = app.session_state.project.utterances[0]
    relative_audio = f"audio/normalized/{utterance.utterance_id}.wav"
    make_wav(old_directory / relative_audio)
    utterance.audio_relative_path = relative_audio
    utterance.duration_seconds = 0.1
    utterance.status = "ready"
    master = make_wav(old_directory / "exports/existing-master.wav")
    mp3 = old_directory / "exports/existing-master.mp3"
    archive = old_directory / "exports/existing-project.zip"
    mp3.write_bytes(b"ID3")
    archive.write_bytes(b"PK")
    app.session_state.master_wav = str(master)
    app.session_state.master_mp3 = str(mp3)
    app.session_state.project_zip = str(archive)
    app.run()
    assert not app.exception

    title_key = f"title-{project_id}"
    _keyed(app.text_input, title_key).set_value("Prueba de cambio de nombre").run()
    canonical = paths.new_project_dir("Prueba de cambio de nombre", project_id)

    assert Path(app.session_state.project_dir) == old_directory
    assert old_directory.is_dir()
    assert not canonical.exists()

    _button(app, "Guardar proyecto").click().run()

    assert not app.exception
    assert Path(app.session_state.project_dir) == canonical
    assert canonical.is_dir()
    assert not old_directory.exists()
    for key, relative in (
        ("master_wav", "exports/existing-master.wav"),
        ("master_mp3", "exports/existing-master.mp3"),
        ("project_zip", "exports/existing-project.zip"),
    ):
        assert Path(app.session_state[key]) == canonical / relative
        assert Path(app.session_state[key]).is_file()
    assert any(expander.label == "Escuchar" for expander in app.expander)
    assert not _keyed(app.download_button, "export-srt-subtitles").disabled

    inode = canonical.stat().st_ino
    _button(app, "Guardar proyecto").click().run()
    assert canonical.stat().st_ino == inode
    assert not old_directory.exists()

    text_key = f"utterance-text-{utterance.utterance_id}"
    _keyed(app.text_area, text_key).set_value("Edición posterior al rename").run()
    _button(app, "Guardar proyecto").click().run()
    assert Path(app.session_state.project_dir) == canonical

    _button(app, "Nuevo").click().run()
    assert app.session_state.project.project_id != project_id
    _button(app, "Abrir seleccionado").click().run()
    assert app.session_state.project.project_id == project_id
    assert app.session_state.project.utterances[0].text == "Edición posterior al rename"
    assert Path(app.session_state.project_dir) == canonical


def test_session_state_contains_paths_not_audio_bytes(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        ui.AppPaths,
        "discover",
        classmethod(lambda cls: AppPaths(tmp_path / "Music")),
    )
    monkeypatch.setattr(
        ui,
        "system_diagnostics",
        lambda: _diagnostics(tts_available=False),
    )
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    assert not any(isinstance(value, bytes) for value in app.session_state.filtered_state.values())
    generate_buttons = [button for button in app.button if button.label == "Generar audio"]
    assert generate_buttons and all(button.disabled for button in generate_buttons)


def test_hot_reload_refreshes_models_without_losing_unsaved_text(monkeypatch, tmp_path: Path):
    paths = AppPaths(tmp_path / "Música")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=False))
    app = AppTest.from_file("app.py", default_timeout=30).run()
    legacy = DialogueProject.new("En edición")
    legacy.utterances[0].text = "Texto todavía sin guardar"
    snapshot = legacy.to_dict()
    snapshot.pop("video_settings")
    app.session_state.project = SimpleNamespace(to_dict=lambda: snapshot)
    app.run()
    assert not app.exception
    assert app.session_state.project.utterances[0].text == "Texto todavía sin guardar"
    assert app.session_state.project.utterances[0].video is None
    assert list(paths.projects.iterdir()) == []


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
def test_streamlit_exports_individual_and_dialogue_from_wav_only(
    monkeypatch,
    tmp_path: Path,
    make_wav,
) -> None:
    paths = AppPaths(tmp_path / "Música")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=False))
    project = DialogueProject.new("Ensayo de video desde WAV")
    project.video_settings.width, project.video_settings.height = (640, 360)
    store = ProjectStore(paths)
    directory = store.save(project)
    utterance_id = project.utterances[0].utterance_id
    wav = make_wav(tmp_path / "ensayo.wav", duration=0.4)
    import_human_recording(project, directory, utterance_id, wav, wav.name)
    store.save(project, directory)

    app = AppTest.from_file("app.py", default_timeout=30).run()
    _button(app, "Abrir seleccionado").click().run()
    background = app.selectbox(key="video-background-type")
    assert background.options == ["Color sólido", "Video personalizado", "Transparente"]
    background.select("transparent").run()
    _button(app, "Previsualizar transparencia").click().run()
    assert any("conic-gradient" in item.value for item in app.markdown)
    assert not _button(app, "Generar video de esta intervención").disabled
    _button(app, "Generar video de esta intervención").click().run()
    assert _button(app, "Generar video del diálogo").disabled
    _button(app, "Previsualizar onda del WAV").click().run()
    assert not app.exception and app.get("video")
    assert not list((directory / "exports").glob("*.mp4"))

    _button(app, "Generar MP4").click().run()
    assert not app.exception and not app.error
    assert any(item.proto.label == "Descargar MP4" for item in app.get("download_button"))
    _button(app, "Generar WebM transparente").click().run()
    assert not app.exception and not app.error
    _button(app, "Construir diálogo").click().run()
    _button(app, "Generar video del diálogo").click().run()
    _button(app, "Generar WebM transparente del diálogo").click().run()
    assert not app.exception and not app.error
    assert any(item.proto.label == "Descargar MP4" for item in app.get("download_button"))
    assert sum(
        item.proto.label == "Descargar WebM transparente para OBS"
        for item in app.get("download_button")
    ) == 2
    outputs = sorted((directory / "exports").glob("*.mp4"))
    assert len(outputs) == 2
    assert not (directory / "video" / "assets").exists()
    for video in outputs:
        streams = probe_rendered_mp4(video)["streams"]
        assert [stream["codec_name"] for stream in streams] == ["h264", "aac"]
    overlays = sorted((directory / "exports").glob("*.webm"))
    assert len(overlays) == 2
    for video in overlays:
        streams = probe_rendered_webm(video)["streams"]
        assert [stream["codec_name"] for stream in streams] == ["vp9", "opus"]
    reopened = store.load(directory)
    artifact = reopened.utterances[0].video
    assert artifact is not None and artifact.source_audio_version == reopened.utterances[0].sha256
    overlay = reopened.utterances[0].video_webm
    assert overlay is not None and overlay.source_audio_version == artifact.source_audio_version
    second_take = make_wav(tmp_path / "segunda-toma.wav", duration=0.5)
    import_human_recording(reopened, directory, utterance_id, second_take, second_take.name)
    store.save(reopened, directory)
    _button(app, "Abrir seleccionado").click().run()
    assert any("Video desactualizado. El WAV vigente" in item.value for item in app.warning)
    assert (directory / artifact.relative_path).is_file()


def test_rendering_does_not_generate_or_modify_files(monkeypatch, tmp_path: Path) -> None:
    paths = AppPaths(tmp_path / "Music")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=True))

    def forbidden(*args, **kwargs):
        raise AssertionError("Renderizar no debe sintetizar")

    monkeypatch.setattr(ui, "generate_utterance", forbidden)
    monkeypatch.setattr(ui, "_test_voice", forbidden)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    before = sorted(
        path.relative_to(paths.root) for path in paths.root.rglob("*") if path.is_file()
    )
    app.run()
    after = sorted(path.relative_to(paths.root) for path in paths.root.rglob("*") if path.is_file())
    assert not app.exception
    assert before == after == []


def test_generation_service_calls_synthesizer_once_and_keeps_old_preview_on_failure(
    make_wav, tmp_path: Path
) -> None:
    from dialogue_studio.models import DialogueProject
    from dialogue_studio.service import generate_utterance

    project = DialogueProject.sample()
    utterance = project.utterances[0]
    project_dir = tmp_path / "project"
    (project_dir / "audio" / "raw").mkdir(parents=True)
    (project_dir / "audio" / "normalized").mkdir(parents=True)
    calls = []

    def fake_synth(model_id, text, output, controlled_root, **kwargs):
        calls.append((model_id, text))
        make_wav(output)

    def fake_normalize(source, destination):
        make_wav(destination, duration=0.2)
        return AudioInfo("pcm_s16le", 48_000, 1, 0.2)

    generate_utterance(
        project,
        project_dir,
        utterance.utterance_id,
        tmp_path,
        synthesizer=fake_synth,
        normalizer=fake_normalize,
    )
    assert len(calls) == 1
    old_path = utterance.audio_relative_path

    def broken_synth(*args, **kwargs):
        raise RuntimeError("fallo controlado")

    with pytest.raises(RuntimeError, match="fallo controlado"):
        generate_utterance(
            project,
            project_dir,
            utterance.utterance_id,
            tmp_path,
            synthesizer=broken_synth,
            normalizer=fake_normalize,
            force_regenerate=True,
        )
    assert utterance.status == "ready"
    assert utterance.audio_relative_path == old_path
    assert utterance.last_synthesis_attempt.status == "error"


def test_busy_error_does_not_overwrite_a_ready_utterance(make_wav, tmp_path: Path) -> None:
    from dialogue_studio.models import DialogueProject
    from dialogue_studio.service import generate_utterance
    from dialogue_studio.synthesis import SynthesisBusyError

    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "Texto"
    utterance.status = "ready"
    utterance.audio_relative_path = f"audio/normalized/{utterance.utterance_id}.wav"
    utterance.duration_seconds = 0.1
    utterance.sha256 = "old-hash"
    project_dir = tmp_path / "project"
    (project_dir / "audio" / "raw").mkdir(parents=True)
    (project_dir / "audio" / "normalized").mkdir(parents=True)
    make_wav(project_dir / utterance.audio_relative_path)

    def busy(*args, **kwargs):
        raise SynthesisBusyError("Hay una síntesis real activa")

    with pytest.raises(SynthesisBusyError):
        generate_utterance(
            project,
            project_dir,
            utterance.utterance_id,
            tmp_path,
            synthesizer=busy,
        )
    assert utterance.status == "stale"
    assert utterance.audio_relative_path.endswith(".wav")
    assert utterance.duration_seconds == 0.1
    assert utterance.sha256 == "old-hash"
    assert utterance.last_synthesis_attempt.status == "error"


def test_qwen_character_menu_exposes_real_capabilities_without_expression_controls(
    monkeypatch, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Music")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(
        ui,
        "system_diagnostics",
        lambda: _diagnostics(tts_available=False, qwen_available=True),
    )
    app = AppTest.from_file("app.py", default_timeout=30).run()
    speaker = app.session_state.project.speakers[0]
    _keyed(app.selectbox, f"speaker-provider-{speaker.speaker_id}").select("qwen").run()

    speaker = app.session_state.project.speakers[0]
    assert speaker.tts_config.provider == "qwen"
    voice = _keyed(app.selectbox, f"speaker-voice-{speaker.speaker_id}")
    assert voice.options == [
        "Aiden",
        "Dylan",
        "Eric",
        "Ono Anna",
        "Ryan",
        "Serena",
        "Sohee",
        "Uncle Fu",
        "Vivian",
    ]
    assert _keyed(app.selectbox, f"speaker-language-{speaker.speaker_id}").value == "spanish"
    assert any(item.label == "Temperatura" for item in app.number_input)
    active_labels = {
        item.label
        for collection in (app.selectbox, app.number_input, app.slider, app.text_area)
        for item in collection
    }
    assert not {"Emoción", "Estilo", "Ritmo", "Intensidad", "Pausas", "Claridad"} & active_labels
    assert not any(item.label == "Instrucción de voz" for item in app.text_input)


def test_registered_future_provider_controls_are_driven_by_capabilities(
    monkeypatch, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Music")
    diagnostics = _diagnostics(tts_available=True)
    providers = ui._provider_diagnostics(diagnostics)
    providers["future_local"] = ui.ProviderDiagnostic(
        ProviderStatus("future_local", True, ProviderState.AVAILABLE),
        ProviderCapabilities(
            voice_selection=True,
            language_selection=True,
            instruct_control=True,
        ),
        voices=(TTSVoiceInfo("atlas", "Atlas", "future_local"),),
        languages=(TTSLanguageInfo("spanish", "Español", "future_local"),),
    )
    diagnostics.update(
        {
            "providers": providers,
            "provider_order": ["speechnote", "qwen", "future_local"],
            "provider_labels": {
                "speechnote": "Speech Note",
                "qwen": "Qwen3-TTS",
                "future_local": "Future Local",
            },
        }
    )
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: diagnostics)

    app = AppTest.from_file("app.py", default_timeout=30).run()
    speaker = app.session_state.project.speakers[0]
    provider_menu = _keyed(app.selectbox, f"speaker-provider-{speaker.speaker_id}")
    assert provider_menu.options == ["Speech Note", "Qwen3-TTS", "Future Local"]
    provider_menu.select("future_local").run()

    speaker = app.session_state.project.speakers[0]
    assert speaker.tts_config.provider == "future_local"
    assert _keyed(app.selectbox, f"speaker-voice-{speaker.speaker_id}").options == ["Atlas"]
    assert _keyed(app.selectbox, f"speaker-language-{speaker.speaker_id}").value == ("spanish")
    assert _keyed(app.text_input, f"speaker-instruction-{speaker.speaker_id}")
    assert not any(
        str(item.key).startswith(f"speaker-future_local-{speaker.speaker_id}-")
        for item in app.number_input
    )


def test_voice_profiles_can_be_created_assigned_inspected_duplicated_and_deleted(
    monkeypatch,
    tmp_path: Path,
) -> None:
    paths = AppPaths(tmp_path / "Music")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(
        ui,
        "system_diagnostics",
        lambda: _diagnostics(tts_available=True),
    )
    app = AppTest.from_file("app.py", default_timeout=30).run()
    _keyed(app.text_input, "new-voice-profile-name").set_value("Profesor académico").run()
    _keyed(app.button, "new-voice-profile-create").click().run()

    assert not app.exception
    assert len(app.session_state.project.voice_profiles) == 1
    profile = app.session_state.project.voice_profiles[0]
    assert profile.binding.provider_id == "speechnote"
    assert profile.binding.model_id == "es_piper_mx_claude_high"

    speaker = app.session_state.project.speakers[0]
    _keyed(app.selectbox, f"speaker-profile-{speaker.speaker_id}").select(profile.profile_id).run()
    assert app.session_state.project.speakers[0].voice_profile_id == profile.profile_id
    assert any("Origen: binding explícito" in item.value for item in app.caption)
    assert _keyed(app.selectbox, f"speaker-provider-{speaker.speaker_id}").disabled
    assert _keyed(app.button, f"voice-profile-delete-{profile.profile_id}").disabled

    _keyed(app.text_input, f"voice-profile-{profile.profile_id}-name").set_value(
        "Profesor académico cálido"
    ).run()
    _keyed(app.button, f"voice-profile-save-{profile.profile_id}").click().run()
    assert app.session_state.project.voice_profile(profile.profile_id).name == (
        "Profesor académico cálido"
    )

    _keyed(app.button, f"voice-profile-duplicate-{profile.profile_id}").click().run()
    assert len(app.session_state.project.voice_profiles) == 2
    assert len({item.profile_id for item in app.session_state.project.voice_profiles}) == 2

    _keyed(app.selectbox, f"speaker-profile-{speaker.speaker_id}").select_index(0).run()
    assert app.session_state.project.speakers[0].voice_profile_id is None
    _keyed(app.button, f"voice-profile-delete-{profile.profile_id}").click().run()
    assert len(app.session_state.project.voice_profiles) == 1
    assert app.session_state.project.speakers[0].voice_profile_id is None


def test_dialogue_script_preview_maps_characters_and_imports_without_synthesis(
    monkeypatch,
    tmp_path: Path,
) -> None:
    paths = AppPaths(tmp_path / "Music")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(
        ui,
        "system_diagnostics",
        lambda: _diagnostics(tts_available=False),
    )
    synthesis_calls: list[object] = []

    def forbidden(*args, **kwargs):
        synthesis_calls.append((args, kwargs))
        raise AssertionError("Importar o previsualizar no debe sintetizar")

    monkeypatch.setattr(ui, "generate_utterance", forbidden)
    monkeypatch.setattr(ui, "_test_voice", forbidden)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    project = app.session_state.project
    before = project.to_dict()
    source = "# Clase breve\n\nPROFESOR:\nUno.\n\nCARLOS:\nDos.\n\nPROFESOR:\nTres."

    _keyed(app.text_area, "dialogue-script-input").set_value(source).run()
    assert app.session_state.project.to_dict() == before
    assert synthesis_calls == []
    _keyed(app.button, "dialogue-script-parse").click().run()

    assert app.session_state.project.to_dict() == before
    assert synthesis_calls == []
    assert any(metric.label == "Personajes" and metric.value == "2" for metric in app.metric)
    assert any(metric.label == "Intervenciones" and metric.value == "3" for metric in app.metric)
    professor = project.speakers[0]
    assert _keyed(app.selectbox, "dialogue-script-map-0").value == professor.speaker_id
    assert _keyed(app.selectbox, "dialogue-script-map-1").value is None
    assert _keyed(app.button, "dialogue-script-confirm").disabled

    _keyed(app.selectbox, "dialogue-script-map-1").select(ui.SCRIPT_CREATE_SPEAKER).run()
    _keyed(app.text_input, "dialogue-script-new-name-1").set_value("Carlos").run()
    assert not _keyed(app.button, "dialogue-script-confirm").disabled
    _keyed(app.button, "dialogue-script-confirm").click().run()

    imported_project = app.session_state.project
    assert synthesis_calls == []
    assert len(imported_project.speakers) == len(before["speakers"]) + 1
    assert len(imported_project.utterances) == len(before["utterances"]) + 3
    carlos = next(speaker for speaker in imported_project.speakers if speaker.name == "Carlos")
    assert [item.speaker_id for item in imported_project.utterances[-3:]] == [
        professor.speaker_id,
        carlos.speaker_id,
        professor.speaker_id,
    ]
    assert [item.status for item in imported_project.utterances[-3:]] == [
        "draft",
        "draft",
        "draft",
    ]


def test_qwen_sampling_and_utterance_override_persist_and_mark_stale(
    monkeypatch, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Music")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(
        ui,
        "system_diagnostics",
        lambda: _diagnostics(tts_available=True, qwen_available=True),
    )
    app = AppTest.from_file("app.py", default_timeout=30).run()
    speaker = app.session_state.project.speakers[0]
    utterance = app.session_state.project.utterances[0]
    _keyed(app.selectbox, f"speaker-provider-{speaker.speaker_id}").select("qwen").run()
    speaker = app.session_state.project.speakers[0]
    utterance = app.session_state.project.utterances[0]
    utterance.status = "ready"
    utterance.audio_relative_path = f"audio/normalized/{utterance.utterance_id}.wav"
    _keyed(app.selectbox, f"speaker-voice-{speaker.speaker_id}").select("serena").run()
    _keyed(app.number_input, f"speaker-qwen-{speaker.speaker_id}-temperature").set_value(0.7).run()
    assert speaker.tts_config.voice_id == "serena"
    assert speaker.tts_config.generation_options["temperature"] == 0.7
    assert utterance.status == "stale"

    override_toggle = _keyed(app.checkbox, f"utterance-override-enabled-{utterance.utterance_id}")
    override_toggle.check().run()
    _keyed(app.selectbox, f"utterance-qwen-voice-{utterance.utterance_id}").select("vivian").run()
    assert utterance.tts_override is not None
    assert utterance.tts_override.provider is None
    assert utterance.tts_override.voice_id == "vivian"


def test_qwen_gallery_preview_assigns_voice_without_changing_utterance_audio(
    monkeypatch, make_wav, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Music")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(
        ui,
        "system_diagnostics",
        lambda: _diagnostics(tts_available=True, qwen_available=True),
    )
    app = AppTest.from_file("app.py", default_timeout=30).run()
    utterance = app.session_state.project.utterances[0]
    preview = make_wav(paths.temporary / "qwen-previews" / "preview.wav", rate=24_000)
    app.session_state.qwen_gallery_records = [
        QwenPreview(
            fingerprint="abc123",
            voice_id="vivian",
            language="spanish",
            path=preview,
            duration_seconds=0.1,
            elapsed_seconds=1.2,
            cached=False,
        )
    ]
    app.run()
    _keyed(app.button, "qwen-preview-assign-abc123").click().run()
    speaker = app.session_state.project.speakers[0]
    assert speaker.tts_config.provider == "qwen"
    assert speaker.tts_config.voice_id == "vivian"
    assert utterance.audio_relative_path is None


def test_qwen_only_project_can_generate_without_speechnote(monkeypatch, tmp_path: Path) -> None:
    from dialogue_studio.models import SpeakerTTSConfig, effective_tts_config
    from dialogue_studio.service import update_speaker_tts

    paths = AppPaths(tmp_path / "Music")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(
        ui,
        "system_diagnostics",
        lambda: _diagnostics(tts_available=False, qwen_available=True),
    )
    calls = []

    def fake_generate(project, project_dir, utterance_id, controlled_root, **_kwargs):
        utterance = next(item for item in project.utterances if item.utterance_id == utterance_id)
        calls.append(effective_tts_config(project, utterance).provider)
        utterance.status = "ready"
        return utterance

    monkeypatch.setattr(ui, "generate_utterance", fake_generate)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    project = app.session_state.project
    utterance = project.utterances[0]
    update_speaker_tts(
        project,
        utterance.speaker_id,
        SpeakerTTSConfig(
            provider="qwen",
            voice_id="serena",
            voice_label="Serena",
            language="spanish",
        ),
    )
    app.session_state.speaker_widget_resets = [utterance.speaker_id]
    app.run()
    _keyed(app.text_area, f"utterance-text-{utterance.utterance_id}").set_value(
        "Generación local con Qwen"
    ).run()
    generate = _keyed(app.button, f"generate-{utterance.utterance_id}")
    assert not generate.disabled
    generate.click().run()
    assert calls == ["qwen"]


def test_blocked_qwen_keeps_speechnote_editing_and_generation_available(
    monkeypatch, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Music")
    diagnostics = _diagnostics(tts_available=True, qwen_available=True)
    diagnostics["qwen_preflight"] = {
        "allowed": False,
        "blockers": ["Se detectaron eventos Xid recientes"],
        "warnings": [],
        "recommended_actions": [],
    }
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: diagnostics)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    utterance = app.session_state.project.utterances[0]
    text = _keyed(app.text_area, f"utterance-text-{utterance.utterance_id}")
    text.set_value("Speech Note sigue disponible").run()
    assert not _keyed(app.button, f"generate-{utterance.utterance_id}").disabled
    speaker = app.session_state.project.speakers[0]
    _keyed(app.selectbox, f"speaker-provider-{speaker.speaker_id}").select("qwen").run()
    assert _keyed(app.button, f"generate-{utterance.utterance_id}").disabled
    assert any(
        "Generación bloqueada para proteger la sesión gráfica" in item.value for item in app.error
    )


def test_safe_qwen_requires_one_session_confirmation(monkeypatch, tmp_path: Path) -> None:
    paths = AppPaths(tmp_path / "Music")
    diagnostics = _diagnostics(tts_available=False, qwen_available=True)
    diagnostics["qwen_preflight"] = {
        "allowed": True,
        "gpu_name": "Fake RTX",
        "warnings": ["La GPU también maneja pantallas"],
        "blockers": [],
        "recommended_actions": [],
    }
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: diagnostics)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    project = app.session_state.project
    utterance = project.utterances[0]
    speaker = project.speakers[0]
    _keyed(app.selectbox, f"speaker-provider-{speaker.speaker_id}").select("qwen").run()
    _keyed(app.text_area, f"utterance-text-{utterance.utterance_id}").set_value("Hola").run()
    assert _keyed(app.button, f"generate-{utterance.utterance_id}").disabled
    _keyed(app.checkbox, "qwen-risk-confirmation").check().run()
    assert app.session_state.qwen_session_confirmed is True
    assert not _keyed(app.button, f"generate-{utterance.utterance_id}").disabled


def test_cpu_emergency_is_explicit_and_can_bypass_only_gpu_preflight(
    monkeypatch, tmp_path: Path
) -> None:
    paths = AppPaths(tmp_path / "Music")
    diagnostics = _diagnostics(tts_available=False, qwen_available=True)
    diagnostics["qwen"]["policy"] = {
        **GpuSafetyPolicy().to_dict(),
        "allow_cpu_fallback": True,
    }
    diagnostics["qwen_preflight"] = {
        "allowed": False,
        "blockers": ["GPU compartida no segura"],
        "warnings": [],
        "recommended_actions": [],
    }
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: diagnostics)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    utterance = app.session_state.project.utterances[0]
    speaker = app.session_state.project.speakers[0]
    _keyed(app.selectbox, f"speaker-provider-{speaker.speaker_id}").select("qwen").run()
    _keyed(app.text_area, f"utterance-text-{utterance.utterance_id}").set_value("CPU").run()
    assert _keyed(app.button, f"generate-{utterance.utterance_id}").disabled
    _keyed(app.checkbox, "qwen-cpu-emergency-confirmation").check().run()
    assert app.session_state.qwen_cpu_emergency_confirmed is True
    assert not _keyed(app.button, f"generate-{utterance.utterance_id}").disabled
    assert any("muy lento" in item.value.lower() for item in app.warning)


def test_rendering_inherited_qwen_override_does_not_mark_ready_audio_stale(
    monkeypatch, tmp_path: Path
) -> None:
    from dialogue_studio.models import SpeakerTTSConfig, UtteranceTTSOverride
    from dialogue_studio.service import update_speaker_tts

    paths = AppPaths(tmp_path / "Music")
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(
        ui,
        "system_diagnostics",
        lambda: _diagnostics(tts_available=True, qwen_available=True),
    )
    app = AppTest.from_file("app.py", default_timeout=30).run()
    project = app.session_state.project
    utterance = project.utterances[0]
    update_speaker_tts(
        project,
        utterance.speaker_id,
        SpeakerTTSConfig(
            provider="qwen",
            voice_id="serena",
            voice_label="Serena",
            language="spanish",
            generation_options={"seed": 1, "temperature": 0.9},
        ),
    )
    utterance.tts_override = UtteranceTTSOverride(voice_id="vivian")
    utterance.status = "ready"
    app.session_state.reset_project_widgets = True
    app.run()
    assert app.session_state.project.utterances[0].status == "ready"
    assert app.session_state.project.utterances[0].tts_override == UtteranceTTSOverride(
        voice_id="vivian"
    )
