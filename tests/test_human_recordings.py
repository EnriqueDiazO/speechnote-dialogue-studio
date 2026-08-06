from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import pytest

from dialogue_studio.audio import has_ffmpeg
from dialogue_studio.human_recordings import (
    HumanRecordingError,
    HumanRecordingLimits,
    delete_human_recording,
    human_recording_text_changed,
    import_human_recording,
    reuse_human_recording,
    set_utterance_audio_source,
    validate_human_recording_source,
)
from dialogue_studio.models import DialogueProject, SpeakerTTSConfig, UtteranceTTSOverride
from dialogue_studio.pronunciation import PronunciationProfile
from dialogue_studio.service import (
    generate_utterance,
    update_pronunciation_profile,
    update_speaker_tts,
    update_utterance,
    update_utterance_tts_override,
)

pytestmark = pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")


def _convert(source: Path, destination: Path) -> Path:
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(source), str(destination)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        pytest.skip(f"FFmpeg no admite {destination.suffix}: {result.stderr}")
    return destination


@pytest.mark.parametrize("extension", (".wav", ".mp3", ".m4a"))
def test_validates_real_supported_audio_containers(
    extension: str, make_wav, tmp_path: Path
) -> None:
    wav = make_wav(tmp_path / "source.wav", duration=0.1, rate=24_000, channels=2)
    source = wav if extension == ".wav" else _convert(wav, tmp_path / f"source{extension}")

    validated = validate_human_recording_source(source, f"Mi toma{extension}")

    assert validated.size_bytes == source.stat().st_size
    assert validated.extension == extension
    assert validated.info.duration_seconds > 0
    assert validated.info.sample_rate > 0
    assert validated.info.channels > 0


def test_rejects_empty_and_undecodable_files(tmp_path: Path) -> None:
    empty = tmp_path / "empty.wav"
    empty.touch()
    with pytest.raises(HumanRecordingError, match="vacío"):
        validate_human_recording_source(empty, empty.name)

    invalid = tmp_path / "invalid.mp3"
    invalid.write_bytes(b"esto no es audio")
    with pytest.raises(HumanRecordingError, match="No se pudo leer"):
        validate_human_recording_source(invalid, invalid.name)


def test_rejects_nonfinite_samples_after_real_decoding(tmp_path: Path) -> None:
    raw = tmp_path / "nonfinite.f32"
    raw.write_bytes(struct.pack("<f", float("nan")) * 4_800)
    source = tmp_path / "nonfinite.wav"
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "f32le",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-i",
            str(raw),
            "-c:a",
            "pcm_f32le",
            str(source),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        pytest.skip(f"FFmpeg no pudo crear WAV float: {result.stderr}")

    with pytest.raises(HumanRecordingError, match="NaN o infinitas"):
        validate_human_recording_source(source, source.name)


def test_rejects_local_size_and_duration_limits(make_wav, tmp_path: Path) -> None:
    source = make_wav(tmp_path / "source.wav", duration=0.2)
    with pytest.raises(HumanRecordingError, match="MiB"):
        validate_human_recording_source(
            source,
            source.name,
            limits=HumanRecordingLimits(max_size_bytes=10, max_duration_seconds=10),
        )
    with pytest.raises(HumanRecordingError, match="minutos"):
        validate_human_recording_source(
            source,
            source.name,
            limits=HumanRecordingLimits(
                max_size_bytes=1024 * 1024,
                max_duration_seconds=0.1,
            ),
        )


@pytest.mark.parametrize("name", ("voice.txt", "../voice.wav", "/tmp/voice.wav"))
def test_rejects_unsupported_or_unsafe_uploaded_names(
    name: str, make_wav, tmp_path: Path
) -> None:
    source = make_wav(tmp_path / "source.wav")
    with pytest.raises(HumanRecordingError):
        validate_human_recording_source(source, name)


def test_import_preserves_original_and_normalizes_with_uuid_paths(
    make_wav, tmp_path: Path
) -> None:
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "Texto de referencia"
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "mi-toma.wav", rate=24_000, channels=2)
    source_bytes = source.read_bytes()

    recording = import_human_recording(
        project,
        project_dir,
        utterance.utterance_id,
        source,
        "mi-toma.wav",
    )

    managed_original = project_dir / recording.original_relative_path
    managed_normalized = project_dir / recording.normalized_relative_path
    assert source.read_bytes() == source_bytes == managed_original.read_bytes()
    assert managed_normalized.is_file()
    assert recording.original_filename == "mi-toma.wav"
    assert "mi-toma" not in managed_original.name
    assert recording.original_sha256 != recording.normalized_sha256
    assert utterance.audio_source_kind == "human_recording"
    assert utterance.audio_relative_path == recording.normalized_relative_path
    assert utterance.status == "ready"
    assert not list(project_dir.rglob("*.partial"))


def test_import_publishes_explicit_partial_files_with_replace(
    monkeypatch, make_wav, tmp_path: Path
) -> None:
    project = DialogueProject.new()
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "source.wav")
    replacements: list[tuple[Path, Path]] = []
    real_replace = __import__("os").replace

    def tracked_replace(source_path, destination_path):
        source_candidate = Path(source_path)
        destination_candidate = Path(destination_path)
        replacements.append((source_candidate, destination_candidate))
        real_replace(source_candidate, destination_candidate)

    monkeypatch.setattr("dialogue_studio.human_recordings.os.replace", tracked_replace)
    import_human_recording(
        project,
        project_dir,
        project.utterances[0].utterance_id,
        source,
        source.name,
    )

    published = [
        pair
        for pair in replacements
        if pair[1].parent.is_relative_to(project_dir)
        and pair[0].name.endswith(".partial")
        and not pair[1].name.endswith(".partial")
    ]
    assert len(published) == 2


def test_failed_replacement_keeps_previous_recording(make_wav, tmp_path: Path) -> None:
    project = DialogueProject.new()
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    first = make_wav(tmp_path / "first.wav", duration=0.1)
    previous = import_human_recording(
        project,
        project_dir,
        project.utterances[0].utterance_id,
        first,
        first.name,
    )
    previous_paths = (
        project_dir / previous.original_relative_path,
        project_dir / previous.normalized_relative_path,
    )
    invalid = tmp_path / "invalid.mp3"
    invalid.write_bytes(b"not audio")

    with pytest.raises(HumanRecordingError):
        import_human_recording(
            project,
            project_dir,
            project.utterances[0].utterance_id,
            invalid,
            invalid.name,
        )

    assert project.utterances[0].human_recording == previous
    assert all(path.is_file() for path in previous_paths)
    assert not list(project_dir.rglob("*.partial"))


def test_reimporting_identical_content_reuses_active_recording(
    make_wav, tmp_path: Path
) -> None:
    project = DialogueProject.new()
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "source.wav")
    first = import_human_recording(
        project,
        project_dir,
        project.utterances[0].utterance_id,
        source,
        source.name,
    )
    second = import_human_recording(
        project,
        project_dir,
        project.utterances[0].utterance_id,
        source,
        "mismo-contenido.wav",
    )

    assert second == first
    assert len(list((project_dir / "audio/human/original").iterdir())) == 1
    assert len(list((project_dir / "audio/human/normalized").iterdir())) == 1


def test_successful_replacement_cleans_only_previous_managed_files(
    make_wav, tmp_path: Path
) -> None:
    project = DialogueProject.new()
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    first_source = make_wav(tmp_path / "first.wav", duration=0.1)
    second_source = make_wav(tmp_path / "second.wav", duration=0.2)
    first = import_human_recording(
        project,
        project_dir,
        project.utterances[0].utterance_id,
        first_source,
        first_source.name,
    )

    second = import_human_recording(
        project,
        project_dir,
        project.utterances[0].utterance_id,
        second_source,
        second_source.name,
    )

    assert not (project_dir / first.original_relative_path).exists()
    assert not (project_dir / first.normalized_relative_path).exists()
    assert (project_dir / second.original_relative_path).is_file()
    assert (project_dir / second.normalized_relative_path).is_file()


def test_switch_preserves_recording_and_delete_removes_only_managed_audio(
    make_wav, tmp_path: Path
) -> None:
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "Guion que debe conservarse"
    speaker_id = utterance.speaker_id
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "source.wav")
    recording = import_human_recording(
        project,
        project_dir,
        utterance.utterance_id,
        source,
        source.name,
    )

    set_utterance_audio_source(project, project_dir, utterance.utterance_id, "speechnote")
    assert utterance.human_recording == recording
    assert utterance.audio_relative_path is None
    assert (project_dir / recording.original_relative_path).is_file()

    set_utterance_audio_source(project, project_dir, utterance.utterance_id, "human_recording")
    assert utterance.status == "ready"
    delete_human_recording(project, project_dir, utterance.utterance_id)

    assert utterance.text == "Guion que debe conservarse"
    assert utterance.speaker_id == speaker_id
    assert utterance.human_recording is None
    assert utterance.status == "draft"
    assert not (project_dir / recording.original_relative_path).exists()
    assert not (project_dir / recording.normalized_relative_path).exists()


def test_human_recording_cannot_be_overwritten_by_tts(make_wav, tmp_path: Path) -> None:
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "Texto"
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "source.wav")
    recording = import_human_recording(
        project,
        project_dir,
        utterance.utterance_id,
        source,
        source.name,
    )
    calls: list[str] = []

    with pytest.raises(ValueError, match="grabación humana"):
        generate_utterance(
            project,
            project_dir,
            utterance.utterance_id,
            tmp_path,
            synthesizer=lambda *_args, **_kwargs: calls.append("speechnote"),
            qwen_synthesizer=lambda *_args, **_kwargs: calls.append("qwen"),
        )

    assert calls == []
    assert utterance.human_recording == recording
    assert utterance.status == "ready"


def test_text_change_warns_without_invalidating_human_audio(
    make_wav, tmp_path: Path
) -> None:
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "Texto original"
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "source.wav")
    import_human_recording(
        project,
        project_dir,
        utterance.utterance_id,
        source,
        source.name,
    )

    update_utterance(project, utterance.utterance_id, text="Texto corregido")

    assert utterance.status == "ready"
    assert utterance.audio_relative_path == utterance.human_recording.normalized_relative_path
    assert human_recording_text_changed(utterance)


def test_tts_and_pronunciation_changes_do_not_stale_human_audio(
    make_wav, tmp_path: Path
) -> None:
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "Texto"
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "source.wav")
    import_human_recording(
        project,
        project_dir,
        utterance.utterance_id,
        source,
        source.name,
    )
    original_path = utterance.audio_relative_path

    update_speaker_tts(
        project,
        utterance.speaker_id,
        SpeakerTTSConfig(
            provider="qwen",
            voice_id="serena",
            generation_options={"temperature": 0.7, "seed": 9},
        ),
    )
    update_utterance_tts_override(
        project,
        utterance.utterance_id,
        UtteranceTTSOverride(generation_options={"temperature": 0.9}),
    )
    update_pronunciation_profile(project, PronunciationProfile.for_language("en"))

    assert utterance.status == "ready"
    assert utterance.audio_source_kind == "human_recording"
    assert utterance.audio_relative_path == original_path


def test_generate_all_reuses_human_segment_and_reports_missing_file(
    make_wav, tmp_path: Path
) -> None:
    project = DialogueProject.new()
    utterance = project.utterances[0]
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "source.wav")
    recording = import_human_recording(
        project,
        project_dir,
        utterance.utterance_id,
        source,
        source.name,
    )

    reused = reuse_human_recording(project, project_dir, utterance.utterance_id)
    assert reused.status == "ready"
    assert reused.audio_relative_path == recording.normalized_relative_path

    (project_dir / recording.normalized_relative_path).unlink()
    with pytest.raises(HumanRecordingError, match=f"intervención {utterance.order}"):
        reuse_human_recording(project, project_dir, utterance.utterance_id)
    assert utterance.status == "error"
    assert "grabación humana" in (utterance.error_message or "")
