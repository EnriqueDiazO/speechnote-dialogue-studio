from __future__ import annotations

import struct
import wave
from dataclasses import asdict
from pathlib import Path
from uuid import UUID

import pytest

from dialogue_studio.models import (
    DialogueProject,
    HumanRecording,
    UtteranceTTSOverride,
)
from dialogue_studio.paths import AppPaths
from dialogue_studio.service import (
    add_utterance,
    build_master,
    insert_utterance,
    insert_utterance_after,
)
from dialogue_studio.srt_export import SRTExportUnavailableError, build_srt
from dialogue_studio.storage import ProjectStore


def _human_recording(utterance_id: str, *, duration: float = 0.001) -> HumanRecording:
    return HumanRecording(
        original_filename="toma-humana.wav",
        original_relative_path=f"audio/human/original/{utterance_id}.wav",
        normalized_relative_path=f"audio/human/normalized/{utterance_id}.wav",
        media_type="audio/wav",
        original_sha256="a" * 64,
        normalized_sha256="b" * 64,
        duration_seconds=duration,
        original_sample_rate=48_000,
        original_channels=1,
        normalized_sample_rate=48_000,
        normalized_channels=1,
        imported_at="2026-08-09T00:00:00+00:00",
        original_size_bytes=96,
        original_codec="pcm_s16le",
        written_text_sha256="c" * 64,
    )


def _state_without_order(utterance) -> dict[str, object]:
    state = asdict(utterance)
    state.pop("order")
    return state


def test_insert_at_beginning_preserves_existing_objects_and_creates_default() -> None:
    project = DialogueProject.sample()
    existing = list(project.utterances)
    existing_ids = [utterance.utterance_id for utterance in existing]

    inserted = insert_utterance(project, 0)

    assert project.utterances[0] is inserted
    assert all(
        current is original
        for current, original in zip(project.utterances[1:], existing, strict=True)
    )
    assert [utterance.utterance_id for utterance in project.utterances[1:]] == existing_ids
    assert [utterance.order for utterance in project.utterances] == [1, 2, 3, 4]
    UUID(inserted.utterance_id)
    assert inserted.utterance_id not in existing_ids
    assert inserted.speaker_id == project.speakers[0].speaker_id
    assert inserted.text == ""
    assert inserted.status == "draft"
    assert inserted.audio_relative_path is None
    assert inserted.human_recording is None
    assert inserted.audio_source_kind == project.speakers[0].tts_config.provider


def test_insert_after_middle_preserves_all_existing_state_and_pause() -> None:
    project = DialogueProject.sample()
    project.pause_ms = 987
    first, middle, last = project.utterances
    for utterance in project.utterances:
        utterance.audio_relative_path = f"audio/normalized/{utterance.utterance_id}.wav"
        utterance.duration_seconds = float(utterance.order)
        utterance.sha256 = str(utterance.order) * 64
        utterance.status = "ready"
    middle.audio_source_kind = "human_recording"
    middle.human_recording = _human_recording(middle.utterance_id, duration=2.0)
    middle.audio_relative_path = middle.human_recording.normalized_relative_path
    last.tts_override = UtteranceTTSOverride(voice_id="serena", language="spanish")
    original_objects = {utterance.utterance_id: utterance for utterance in project.utterances}
    original_states = {
        utterance.utterance_id: _state_without_order(utterance)
        for utterance in project.utterances
    }
    speaker_state = [asdict(speaker) for speaker in project.speakers]

    inserted = insert_utterance_after(project, middle.utterance_id)

    assert project.utterances == [first, middle, inserted, last]
    assert [utterance.order for utterance in project.utterances] == [1, 2, 3, 4]
    assert project.pause_ms == 987
    assert [asdict(speaker) for speaker in project.speakers] == speaker_state
    for utterance_id, original in original_objects.items():
        current = next(
            utterance
            for utterance in project.utterances
            if utterance.utterance_id == utterance_id
        )
        assert current is original
        assert _state_without_order(current) == original_states[utterance_id]
    assert middle.human_recording == _human_recording(middle.utterance_id, duration=2.0)
    assert last.tts_override == UtteranceTTSOverride(voice_id="serena", language="spanish")


def test_insert_after_last_and_append_both_use_default_creation() -> None:
    project = DialogueProject.sample()
    project.utterances = project.utterances[:2]
    project.normalize_order()
    original_ids = [utterance.utterance_id for utterance in project.utterances]

    inserted = insert_utterance_after(project, project.utterances[-1].utterance_id, text="X")
    appended = add_utterance(project, text="Y")

    assert [utterance.text for utterance in project.utterances] == [
        project.utterances[0].text,
        project.utterances[1].text,
        "X",
        "Y",
    ]
    assert [utterance.order for utterance in project.utterances] == [1, 2, 3, 4]
    assert [inserted.status, appended.status] == ["draft", "draft"]
    assert inserted.audio_source_kind == appended.audio_source_kind
    assert len({*original_ids, inserted.utterance_id, appended.utterance_id}) == 4


@pytest.mark.parametrize("position", (-1, 4))
def test_insert_rejects_positions_outside_the_dialogue(position: int) -> None:
    project = DialogueProject.sample()
    with pytest.raises(ValueError, match="posición"):
        insert_utterance(project, position)


def test_inserted_order_and_existing_metadata_survive_save_and_load(tmp_path: Path) -> None:
    store = ProjectStore(AppPaths(tmp_path / "Música"))
    project = DialogueProject.sample()
    first, middle, last = project.utterances
    middle.audio_source_kind = "human_recording"
    middle.human_recording = _human_recording(middle.utterance_id, duration=2.0)
    middle.audio_relative_path = middle.human_recording.normalized_relative_path
    middle.duration_seconds = 2.0
    middle.status = "ready"
    last.audio_relative_path = f"audio/normalized/{last.utterance_id}.wav"
    last.status = "ready"
    inserted = insert_utterance_after(project, first.utterance_id, text="Nueva")
    expected_ids = [
        first.utterance_id,
        inserted.utterance_id,
        middle.utterance_id,
        last.utterance_id,
    ]

    directory = store.save(project)
    loaded = store.load(directory)

    assert [utterance.utterance_id for utterance in loaded.utterances] == expected_ids
    assert [utterance.text for utterance in loaded.utterances] == [
        first.text,
        "Nueva",
        middle.text,
        last.text,
    ]
    assert loaded.utterances[2].speaker_id == middle.speaker_id
    assert loaded.utterances[2].human_recording == middle.human_recording
    assert loaded.utterances[2].audio_relative_path == middle.audio_relative_path


def _write_marker_wav(path: Path, marker: int, *, frames: int = 48) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(48_000)
        output.writeframes(struct.pack("<h", marker) * frames)


def test_master_and_srt_follow_inserted_order_and_require_new_audio(tmp_path: Path) -> None:
    project = DialogueProject.sample()
    project.pause_ms = 1
    first, middle, last = project.utterances
    markers = {
        first.utterance_id: 1_000,
        middle.utterance_id: 3_000,
        last.utterance_id: 4_000,
    }
    for utterance in project.utterances:
        relative = f"audio/normalized/{utterance.utterance_id}.wav"
        _write_marker_wav(tmp_path / relative, markers[utterance.utterance_id])
        utterance.audio_relative_path = relative
        utterance.duration_seconds = 0.001
        utterance.status = "ready"
    middle.audio_source_kind = "human_recording"
    middle.human_recording = _human_recording(middle.utterance_id)
    middle.audio_relative_path = middle.human_recording.normalized_relative_path
    _write_marker_wav(tmp_path / middle.audio_relative_path, markers[middle.utterance_id])
    inserted = insert_utterance_after(project, first.utterance_id, text="Nueva en medio")

    with pytest.raises(SRTExportUnavailableError) as caught:
        build_srt(project, tmp_path)
    assert [issue.intervention_number for issue in caught.value.issues] == [2]

    markers[inserted.utterance_id] = 2_000
    inserted.audio_relative_path = f"audio/normalized/{inserted.utterance_id}.wav"
    inserted.duration_seconds = 0.001
    inserted.status = "ready"
    _write_marker_wav(tmp_path / inserted.audio_relative_path, markers[inserted.utterance_id])

    srt = build_srt(project, tmp_path)
    master_path, master_info = build_master(project, tmp_path)

    texts = [first.text, inserted.text, middle.text, last.text]
    assert [srt.index(text) for text in texts] == sorted(srt.index(text) for text in texts)
    assert "00:00:00,000 --> 00:00:00,001" in srt
    assert "00:00:00,002 --> 00:00:00,003" in srt
    assert "00:00:00,006 --> 00:00:00,007" in srt
    assert master_info.frame_count == 336
    with wave.open(str(master_path), "rb") as master:
        samples = struct.unpack(f"<{master.getnframes()}h", master.readframes(master.getnframes()))
    assert [samples[index] for index in (0, 96, 192, 288)] == [1_000, 2_000, 3_000, 4_000]
