from __future__ import annotations

from pathlib import Path

import pytest

from dialogue_studio.audio import probe_wave
from dialogue_studio.models import DialogueProject, HumanRecording, Utterance
from dialogue_studio.service import ResolvedDialogueAudio, build_master
from dialogue_studio.srt_export import (
    SRTCue,
    SRTExportUnavailableError,
    build_srt,
    build_srt_timeline,
    format_srt_timestamp,
    serialize_srt,
    srt_export_filename,
)


@pytest.mark.parametrize(
    ("milliseconds", "expected"),
    [
        (0, "00:00:00,000"),
        (1_000, "00:00:01,000"),
        (61_500, "00:01:01,500"),
        (3_661_234, "01:01:01,234"),
        (27_000_001, "07:30:00,001"),
    ],
)
def test_format_srt_timestamp(milliseconds: int, expected: str) -> None:
    assert format_srt_timestamp(milliseconds) == expected


def _ready_wav(project_dir: Path, utterance, make_wav, duration: float) -> Path:
    relative = f"audio/normalized/{utterance.utterance_id}.wav"
    path = make_wav(project_dir / relative, duration=duration)
    utterance.audio_relative_path = relative
    utterance.duration_seconds = duration
    utterance.status = "ready"
    return path


def test_build_srt_uses_consecutive_audio_frames_pause_order_and_unicode(
    make_wav,
    tmp_path: Path,
) -> None:
    project = DialogueProject.sample()
    project.utterances = project.utterances[:2]
    project.normalize_order()
    project.pause_ms = 500
    first, second = project.utterances
    first.text = "¡Buenos días! ¿Qué estudiaremos hoy?\n\nÁrboles, redes y función f(x)."
    second.text = "La señal incluye á é í ó ú y ñ."
    _ready_wav(tmp_path, first, make_wav, 5.25)
    _ready_wav(tmp_path, second, make_wav, 3.8)

    srt = build_srt(project, tmp_path)

    assert srt == (
        "1\n"
        "00:00:00,000 --> 00:00:05,250\n"
        "[Intervención 1]\n"
        "Profesor\n"
        "¡Buenos días! ¿Qué estudiaremos hoy?\n"
        "Árboles, redes y función f(x).\n\n"
        "2\n"
        "00:00:05,750 --> 00:00:09,550\n"
        "[Intervención 2]\n"
        "Estudiante\n"
        "La señal incluye á é í ó ú y ñ.\n"
    )
    assert srt.encode("utf-8").decode("utf-8") == srt


def test_serialize_srt_includes_optional_intervention_name_and_speaker() -> None:
    named = SRTCue(1, 3, "Nombre", "Enrique", "Texto", 0, 1_250)
    unnamed = SRTCue(2, 4, None, "Estudiante", "Respuesta", 1_250, 2_000)

    srt = serialize_srt((named, unnamed))

    assert "[Intervención 3] Nombre\nEnrique\nTexto" in srt
    assert "[Intervención 4]\nEstudiante\nRespuesta" in srt
    assert "None" not in srt
    assert "null" not in srt


def test_human_recording_frames_govern_timeline_instead_of_stale_tts_duration(
    make_wav,
    tmp_path: Path,
) -> None:
    project = DialogueProject.new("Grabación activa")
    utterance = project.utterances[0]
    relative = f"audio/human/normalized/{utterance.utterance_id}.wav"
    make_wav(tmp_path / relative, duration=9.1)
    utterance.audio_source_kind = "human_recording"
    utterance.audio_relative_path = relative
    utterance.duration_seconds = 7.4
    utterance.status = "ready"
    utterance.human_recording = HumanRecording(
        original_filename="toma.wav",
        original_relative_path=f"audio/human/original/{utterance.utterance_id}.wav",
        normalized_relative_path=relative,
        media_type="audio/wav",
        original_sha256="a" * 64,
        normalized_sha256="b" * 64,
        duration_seconds=9.1,
        original_sample_rate=24_000,
        original_channels=1,
        normalized_sample_rate=48_000,
        normalized_channels=1,
        imported_at="2026-08-09T00:00:00+00:00",
        original_size_bytes=1,
        original_codec="pcm_s16le",
        written_text_sha256="c" * 64,
    )

    srt = build_srt(project, tmp_path)

    assert "00:00:00,000 --> 00:00:09,100" in srt
    assert "00:00:07,400" not in srt


def test_missing_audio_lists_every_intervention_and_never_invents_timestamps(
    tmp_path: Path,
) -> None:
    project = DialogueProject.sample()

    with pytest.raises(SRTExportUnavailableError) as caught:
        build_srt(project, tmp_path)

    assert [item.intervention_number for item in caught.value.issues] == [1, 2, 3]
    assert "- Intervención 1" in str(caught.value)
    assert "- Intervención 3" in str(caught.value)
    assert "-->" not in str(caught.value)


def test_srt_is_deterministic_and_ends_with_the_master_audio(
    make_wav,
    tmp_path: Path,
) -> None:
    project = DialogueProject.sample()
    project.pause_ms = 333
    for index, utterance in enumerate(project.utterances, start=1):
        _ready_wav(tmp_path, utterance, make_wav, 0.111 * index)

    first = build_srt(project, tmp_path)
    second = build_srt(project, tmp_path)
    master, master_info = build_master(project, tmp_path)

    assert first == second
    assert first.rstrip().endswith(project.utterances[-1].text)
    final_timestamp = first.splitlines()[-4].split(" --> ")[1]
    assert final_timestamp == format_srt_timestamp(
        round(probe_wave(master).duration_seconds * 1_000)
    )
    assert master_info.frame_count == probe_wave(master).frame_count


def test_many_fractional_segments_accumulate_in_frames_without_float_drift(
    tmp_path: Path,
) -> None:
    project = DialogueProject.new("Timeline largo")
    speaker_id = project.speakers[0].speaker_id
    project.utterances = [
        Utterance.create(index, speaker_id, f"Intervención {index}")
        for index in range(1, 201)
    ]
    project.pause_ms = 7
    segments = tuple(
        ResolvedDialogueAudio(
            utterance=utterance,
            path=tmp_path / f"{utterance.order}.wav",
            frame_count=1_601,
            sample_rate=48_000,
        )
        for utterance in project.utterances
    )

    cues = build_srt_timeline(project, segments)

    pause_frames = round(48_000 * project.pause_ms / 1_000)
    final_frames = 200 * 1_601 + 199 * pause_frames
    expected_final_ms = (final_frames * 1_000 + 24_000) // 48_000
    assert cues[-1].end_ms == expected_final_ms
    assert [cue.cue_number for cue in cues] == list(range(1, 201))


def test_srt_filename_is_sanitized_with_an_untitled_fallback() -> None:
    assert srt_export_filename("../Álgebra / Redes") == "algebra-redes.srt"
    assert srt_export_filename("Diálogo sin título") == "dialogue.srt"
    assert srt_export_filename("  ") == "dialogue.srt"
