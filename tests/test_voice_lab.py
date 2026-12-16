import json
import zipfile
from dataclasses import replace

import pytest

from dialogue_studio.audio import probe_wave, sha256_file
from dialogue_studio.export import export_project_zip
from dialogue_studio.models import DialogueProject, LabTake, Utterance
from dialogue_studio.paths import AppPaths
from dialogue_studio.service import (
    add_voice_profile,
    assign_speaker_voice_profile,
    build_master,
    duplicate_voice_profile,
    project_metrics,
    resolve_dialogue_audio,
)
from dialogue_studio.srt_export import build_srt
from dialogue_studio.tts import ProviderCapabilities, ProviderRegistry
from dialogue_studio.video_timeline import build_video_timeline
from dialogue_studio.voice_lab.direction import function, pause_after, phrases, reading, synthesize
from dialogue_studio.voice_lab.profiles import export_profile, import_profile
from dialogue_studio.voice_lab.settings import PERFORMANCES, Effects, LabSettings
from dialogue_studio.voice_lab.takes import restore, select_take
from dialogue_studio.voice_profiles import VoiceBinding, VoiceProfile
from tests.test_voice_profiles import VoiceProvider


def test_profile_exchange_and_character_assignment():
    project = DialogueProject.sample()
    line = project.utterances[0]
    line.status = "ready"
    speaker = project.speaker(line.speaker_id)
    speaker.tts_config.voice_id = "es_piper"
    act = replace(PERFORMANCES["Curiosidad"], effects=Effects(pitch=-2, copy_gain=0.2))
    lab = LabSettings("Curiosidad", {"F0": "efe cero"}, {"Curiosidad": act})
    profile = replace(
        VoiceProfile.create(
            "Voz", binding=VoiceBinding("speechnote", model_id="es_piper"), locale="es"
        ),
        lab=lab,
    )
    add_voice_profile(project, profile)
    assign_speaker_voice_profile(project, speaker.speaker_id, profile.profile_id)
    assert line.status == "ready"
    assert duplicate_voice_profile(project, profile.profile_id).lab == lab
    assert DialogueProject.from_dict(project.to_dict()).voice_profiles[0] == profile
    assert import_profile(export_profile(profile)) == profile
    kitten = replace(profile, binding=VoiceBinding("kitten", "nano", "Mateo", "es", 0.92))
    data = json.loads(export_profile(kitten))
    data.pop("studio")
    assert data["es"]["reading"] == lab.reading
    imported = import_profile(json.dumps(data))
    assert imported.binding == kitten.binding
    assert imported.lab.get("Narración").effects.copy_gain == 0.2
    data["spectral"]["factor_formantes"] = 99
    with pytest.raises(ValueError):
        import_profile(json.dumps(data))


@pytest.mark.parametrize("native", [False, True])
def test_synthesis_uses_actual_controls_and_isolated_lifecycle(tmp_path, make_wav, native):
    project = DialogueProject.new()
    speaker = project.speakers[0]
    speaker.tts_config.voice_id = "test"
    source = project.utterances[0]
    source.text = "¿Qué significa LPC?"
    original = project.to_dict()
    paths = AppPaths(tmp_path)

    class Probe(VoiceProvider):
        calls_detail = []

        def synthesize(self, request):
            self.calls_detail.append(request)
            return super().synthesize(request)

    provider = Probe(
        "speechnote",
        ProviderCapabilities(model_selection=True, speed_control=native, instruct_control=native),
        make_wav,
    )
    registry = ProviderRegistry((provider,))
    act = PERFORMANCES["Reflexión"]
    spoken = reading(project, source, {"LPC": "ele pe ce"})
    assert "ele pe ce" in spoken
    text = spoken + "\n\nOtra idea."
    for _ in range(2):
        p = synthesize(paths, project, source, registry, text, act)
        assert probe_wave(p).duration_seconds == pytest.approx(0.2 + act.phrase_ms / 1000)
    assert project.to_dict() == original
    assert len(provider.calls_detail) == 2
    for req in provider.calls_detail:
        assert req.speed == (act.rate if native else None)
        assert req.instruction_text == (act.instruction if native else None)
        assert req.model_id == "test"
    assert provider.calls_detail[0].text == spoken
    with pytest.raises(ValueError, match="humana"):
        synthesize(
            paths,
            project,
            replace(source, audio_source_kind="human_recording"),
            registry,
            text,
            act,
        )


def test_pause_rules_and_scientific_terms():
    assert len(set(PERFORMANCES.values())) == 10
    act = PERFORMANCES["Explicación académica"]
    assert function("¿Por qué cambia?") == "Pregunta abierta"
    assert function("¿Cambia?") == "Pregunta cerrada"
    assert function("f(x) = x") == "Fórmula"
    assert pause_after("Fórmula", act) > pause_after("Confirmación breve", act)
    assert phrases("3.14 y Dr. A.\n\nOtra idea.", act) == ["3.14 y Dr. A.", "Otra idea."]
    with pytest.raises(ValueError):
        LabSettings(reading={"F0": ""})
    with pytest.raises(ValueError):
        LabTake("../", "a" * 64, 100, {})
    with pytest.raises(ValueError):
        replace(
            Utterance.create(1, DialogueProject.new().speakers[0].speaker_id), pause_after_ms=-1
        ).validate()


def test_selected_wav_drives_master_srt_video_and_portable_zip(tmp_path, make_wav):
    project = DialogueProject.sample()
    project.utterances = project.utterances[:2]
    project.pause_ms = 200
    first, second = project.utterances
    for u in project.utterances:
        u.audio_relative_path = f"audio/normalized/{u.order}.wav"
        u.sha256 = sha256_file(make_wav(tmp_path / u.audio_relative_path, duration=0.4))
        u.status = "ready"
        u.duration_seconds = 0.4
    dry_hash = first.sha256
    alt = make_wav(tmp_path / "cache.wav", duration=0.7)
    first.pause_after_ms = 325
    select_take(project, tmp_path, first, alt, dry_hash, {"effect": "tempo"})
    wav, info = build_master(project, tmp_path)
    assert info.frame_count == round(1.425 * 48000)
    assert project_metrics(project)["duration_seconds"] == pytest.approx(1.425)
    assert "00:00:01,025 --> 00:00:01,425" in build_srt(project, tmp_path)
    spans = build_video_timeline(project, tmp_path)
    assert spans[-1].start_sample == 49200
    assert spans[0].audio == tmp_path / first.lab_take.relative_path
    assert first.sha256 == sha256_file(tmp_path / first.audio_relative_path) == dry_hash
    path, _ = export_project_zip(project, tmp_path, tmp_path / "export.zip", master_wav=wav)
    with zipfile.ZipFile(path) as z:
        z.extractall(tmp_path / "extracted")
    folder = tmp_path / "extracted/speech-dialogue-project"
    reread = DialogueProject.from_dict(json.loads((folder / "project.json").read_text()))
    assert build_srt(reread, folder) == build_srt(project, tmp_path)
    (tmp_path / first.lab_take.relative_path).write_bytes(b"bad")
    with pytest.raises(ValueError) as error:
        resolve_dialogue_audio(project, tmp_path)
    assert "Voice Lab" in error.value.issues[0].reason
    restore(project, first)
    assert resolve_dialogue_audio(project, tmp_path)[0].path == tmp_path / first.audio_relative_path
    assert "00:00:00,725" in build_srt(project, tmp_path)
