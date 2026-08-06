from __future__ import annotations

from uuid import UUID

import pytest

from dialogue_studio.models import (
    AmbientTrack,
    DialogueProject,
    HumanRecording,
    SpeakerTTSConfig,
    UtteranceTTSOverride,
    effective_tts_config,
)
from dialogue_studio.service import (
    add_speaker,
    add_utterance,
    audio_input_fingerprint,
    delete_utterance,
    duplicate_utterance,
    move_utterance,
    remove_speaker,
    update_speaker_name,
    update_speaker_tts,
    update_speaker_voice,
    update_utterance,
    update_utterance_tts_override,
)
from dialogue_studio.storage import deterministic_json


def test_minimum_project_has_generic_valid_domain() -> None:
    project = DialogueProject.new()
    project.validate()
    UUID(project.project_id)
    assert len(project.speakers) == 2
    assert len(project.utterances) == 1
    assert project.language == "es-MX"
    assert project.pause_ms == 650
    assert project.utterances[0].order == 1
    assert project.utterances[0].status == "draft"


def test_sample_has_expected_speakers_and_script() -> None:
    project = DialogueProject.sample()
    assert [speaker.name for speaker in project.speakers] == ["Profesor", "Estudiante"]
    assert [speaker.model_id for speaker in project.speakers] == [
        "es_piper_mx_claude_high",
        "es_piper_es_sharvard_medium_1",
    ]
    assert len(project.utterances) == 3


def test_serialization_is_deterministic_and_tolerates_known_optional_fields() -> None:
    project = DialogueProject.sample()
    encoded = deterministic_json(project.to_dict())
    assert encoded == deterministic_json(project.to_dict())
    data = project.to_dict()
    del data["description"]
    del data["speakers"][0]["enabled"]
    loaded = DialogueProject.from_dict(data)
    assert loaded.description == ""
    assert loaded.speakers[0].enabled is True


def test_future_schema_is_rejected_clearly() -> None:
    data = DialogueProject.new().to_dict()
    data["schema_version"] = 99
    with pytest.raises(ValueError, match="admite hasta"):
        DialogueProject.from_dict(data)


@pytest.mark.parametrize("path", ["/home/user/audio.wav", "../audio.wav", "audio\\x.wav"])
def test_non_portable_audio_paths_are_rejected(path: str) -> None:
    project = DialogueProject.new()
    project.utterances[0].audio_relative_path = path
    with pytest.raises(ValueError, match="relativas"):
        project.validate()


def _human_recording(**changes) -> HumanRecording:
    values = {
        "original_filename": "toma.m4a",
        "original_relative_path": "audio/human/original/11111111-1111-4111-8111-111111111111.m4a",
        "normalized_relative_path": (
            "audio/human/normalized/11111111-1111-4111-8111-111111111111.wav"
        ),
        "media_type": "audio/mp4",
        "original_sha256": "a" * 64,
        "normalized_sha256": "b" * 64,
        "duration_seconds": 12.4,
        "original_sample_rate": 44_100,
        "original_channels": 2,
        "normalized_sample_rate": 48_000,
        "normalized_channels": 1,
        "imported_at": "2026-08-06T15:00:00+00:00",
        "original_size_bytes": 1234,
        "original_codec": "aac",
        "written_text_sha256": "c" * 64,
    }
    return HumanRecording(**{**values, **changes})


def test_human_recording_is_a_neutral_validated_audio_source() -> None:
    project = DialogueProject.new()
    utterance = project.utterances[0]
    recording = _human_recording()
    utterance.audio_source_kind = "human_recording"
    utterance.human_recording = recording
    utterance.audio_relative_path = recording.normalized_relative_path
    utterance.status = "ready"

    project.validate()
    loaded = DialogueProject.from_dict(project.to_dict())

    assert loaded.utterances[0].audio_source_kind == "human_recording"
    assert loaded.utterances[0].human_recording == recording


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("original_relative_path", "/home/user/toma.wav"),
        ("original_relative_path", "audio/human/original/../../toma.wav"),
        ("normalized_relative_path", "audio/normalized/toma.wav"),
        ("original_filename", "../toma.wav"),
    ),
)
def test_human_recording_rejects_nonportable_paths(field: str, value: str) -> None:
    with pytest.raises(ValueError):
        _human_recording(**{field: value}).validate()


def _ambient_track(**changes) -> AmbientTrack:
    values = {
        "enabled": True,
        "original_filename": "biblioteca.ogg",
        "original_relative_path": "audio/ambient/original/ambient-id.ogg",
        "normalized_relative_path": "audio/ambient/normalized/ambient-id.wav",
        "original_sha256": "d" * 64,
        "normalized_sha256": "e" * 64,
        "duration_seconds": 30.0,
        "loop_mode": "loop",
        "start_offset_seconds": 0.0,
        "gain_db": -24.0,
        "ducking_enabled": True,
        "ducking_reduction_db": 12.0,
        "attack_ms": 20.0,
        "release_ms": 400.0,
        "fade_in_seconds": 0.5,
        "fade_out_seconds": 0.5,
        "limiter_enabled": True,
        "crossfade_seconds": 0.1,
        "media_type": "audio/ogg",
        "original_size_bytes": 2048,
        "original_codec": "vorbis",
        "original_sample_rate": 44_100,
        "original_channels": 2,
        "imported_at": "2026-08-06T18:00:00+00:00",
    }
    return AmbientTrack(**{**values, **changes})


def test_ambient_track_is_project_level_portable_and_validated() -> None:
    project = DialogueProject.new()
    project.ambient_track = _ambient_track()

    project.validate()
    loaded = DialogueProject.from_dict(project.to_dict())

    assert loaded.ambient_track == project.ambient_track


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("original_relative_path", "/tmp/ambient.wav"),
        ("normalized_relative_path", "audio/ambient/../../ambient.wav"),
        ("loop_mode", "random"),
        ("gain_db", -40.0),
        ("gain_db", -6.0),
        ("start_offset_seconds", -1.0),
    ),
)
def test_ambient_track_rejects_unsafe_paths_and_mix_settings(field: str, value) -> None:
    with pytest.raises(ValueError):
        _ambient_track(**{field: value}).validate()


def test_text_speaker_and_voice_changes_mark_ready_audio_stale() -> None:
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.status = "ready"
    utterance.audio_relative_path = f"audio/normalized/{utterance.utterance_id}.wav"
    update_utterance(project, utterance.utterance_id, text="Nuevo texto")
    assert utterance.status == "stale"
    utterance.status = "ready"
    update_utterance(project, utterance.utterance_id, speaker_id=project.speakers[1].speaker_id)
    assert utterance.status == "stale"
    utterance.status = "ready"
    update_speaker_voice(
        project,
        project.speakers[1].speaker_id,
        "new_model",
        "Nueva voz",
    )
    assert utterance.status == "stale"


def test_add_move_duplicate_delete_preserves_consecutive_order() -> None:
    project = DialogueProject.new()
    first = project.utterances[0]
    first.text = "Uno"
    second = add_utterance(project, text="Dos")
    move_utterance(project, second.utterance_id, -1)
    assert [item.text for item in project.utterances] == ["Dos", "Uno"]
    duplicate = duplicate_utterance(project, first.utterance_id)
    assert duplicate.utterance_id != first.utterance_id
    assert duplicate.status == "draft"
    delete_utterance(project, second.utterance_id)
    assert [item.order for item in project.utterances] == [1, 2]


def test_multiple_speakers_and_in_use_delete_guard() -> None:
    project = DialogueProject.new()
    guest = add_speaker(project, "Invitada", "model", "Model")
    add_utterance(project, guest.speaker_id, "Hola")
    with pytest.raises(ValueError, match="en uso"):
        remove_speaker(project, guest.speaker_id)
    project.utterances = [
        item for item in project.utterances if item.speaker_id != guest.speaker_id
    ]
    project.normalize_order()
    remove_speaker(project, guest.speaker_id)
    assert guest not in project.speakers


def test_legacy_speakers_load_as_speechnote_without_losing_voice() -> None:
    data = DialogueProject.sample().to_dict()
    for speaker in data["speakers"]:
        speaker.pop("tts")
    loaded = DialogueProject.from_dict(data)
    assert all(speaker.tts_config.provider == "speechnote" for speaker in loaded.speakers)
    assert [speaker.tts_config.voice_id for speaker in loaded.speakers] == [
        "es_piper_mx_claude_high",
        "es_piper_es_sharvard_medium_1",
    ]


def test_qwen_character_and_utterance_override_resolve_and_mark_audio_stale() -> None:
    project = DialogueProject.new()
    speaker = project.speakers[0]
    utterance = project.utterances[0]
    utterance.status = "ready"
    utterance.audio_relative_path = f"audio/normalized/{utterance.utterance_id}.wav"
    qwen = SpeakerTTSConfig(
        provider="qwen",
        voice_id="serena",
        voice_label="Serena",
        language="spanish",
        generation_options={"temperature": 0.8, "seed": 10},
    )
    update_speaker_tts(project, speaker.speaker_id, qwen)
    assert utterance.status == "stale"
    assert speaker.model_id == "serena"

    utterance.status = "ready"
    override = UtteranceTTSOverride(
        voice_id="vivian",
        language="english",
        generation_options={"temperature": 0.7},
    )
    update_utterance_tts_override(project, utterance.utterance_id, override)
    effective = effective_tts_config(project, utterance)
    assert utterance.status == "stale"
    assert effective.provider == "qwen"
    assert effective.voice_id == "vivian"
    assert effective.language == "english"
    assert effective.generation_options == {"temperature": 0.7, "seed": 10}


def test_audio_fingerprint_covers_every_effective_generation_input() -> None:
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "Texto"
    baseline = audio_input_fingerprint(project, utterance)

    variants = []
    utterance.text = "Otro texto"
    variants.append(audio_input_fingerprint(project, utterance))
    utterance.text = "Texto"
    update_speaker_name(project, utterance.speaker_id, "Docente")
    variants.append(audio_input_fingerprint(project, utterance))
    update_speaker_tts(
        project,
        utterance.speaker_id,
        SpeakerTTSConfig(
            provider="qwen",
            voice_id="serena",
            voice_label="Serena",
            language="spanish",
            generation_options={"seed": 1},
        ),
    )
    variants.append(audio_input_fingerprint(project, utterance))
    update_utterance_tts_override(
        project,
        utterance.utterance_id,
        UtteranceTTSOverride(
            voice_id="ryan",
            language="english",
            generation_options={"top_k": 20},
        ),
    )
    variants.append(audio_input_fingerprint(project, utterance))
    assert baseline not in variants
    assert len(set(variants)) == len(variants)


def test_current_qwen_config_serializes_no_expression_or_instruction_fields() -> None:
    project = DialogueProject.new()
    update_speaker_tts(
        project,
        project.speakers[0].speaker_id,
        SpeakerTTSConfig(
            provider="qwen",
            voice_id="serena",
            voice_label="Serena",
            language="spanish",
            generation_options={"temperature": 0.9},
        ),
    )
    data = project.to_dict()
    serialized = deterministic_json(data)
    assert "instruction_text" not in serialized
    serialized_tts = deterministic_json(data["speakers"][0]["tts"])
    assert all(
        field not in serialized_tts
        for field in ("emotion", "style", "pace", "intensity", "pauses", "clarity")
    )
