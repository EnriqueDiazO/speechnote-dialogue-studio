from __future__ import annotations

import json
from pathlib import Path

import pytest

from dialogue_studio.ambient import (
    ambient_track_partials,
    cleanup_ambient_track_partials,
    import_ambient_track,
)
from dialogue_studio.audio import has_ffmpeg
from dialogue_studio.human_recordings import import_human_recording
from dialogue_studio.models import SCHEMA_VERSION, DialogueProject, SpeakerTTSConfig
from dialogue_studio.paths import AppPaths, safe_write_path, slugify
from dialogue_studio.storage import (
    ProjectStore,
    cleanup_human_recording_partials,
    deterministic_json,
    human_recording_partials,
)


def test_slug_is_safe_and_unicode_friendly() -> None:
    assert slugify("Álgebra y Redes") == "algebra-y-redes"
    assert slugify("***") == "dialogo"


def test_atomic_save_and_load_has_only_relative_audio_paths(tmp_path: Path) -> None:
    paths = AppPaths(tmp_path / "Música")
    store = ProjectStore(paths)
    project = DialogueProject.sample()
    utterance = project.utterances[0]
    utterance.audio_relative_path = f"audio/normalized/{utterance.utterance_id}.wav"
    directory = store.save(project)
    payload = (directory / "project.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in payload
    assert json.loads(payload)["utterances"][0]["audio_relative_path"].startswith("audio/")
    loaded = store.load(directory)
    assert loaded.to_dict() == project.to_dict()
    assert store.list_projects()[0].project_id == project.project_id


def test_save_refuses_unconfirmed_overwrite(tmp_path: Path) -> None:
    store = ProjectStore(AppPaths(tmp_path / "Music"))
    project = DialogueProject.new()
    directory = store.save(project)
    with pytest.raises(FileExistsError, match="confirma"):
        store.save(project, directory, allow_overwrite=False)


def test_generating_is_never_persisted_as_an_active_lock(tmp_path: Path) -> None:
    store = ProjectStore(AppPaths(tmp_path / "Music"))
    project = DialogueProject.new()
    project.utterances[0].status = "generating"

    directory = store.save(project)
    payload = json.loads((directory / "project.json").read_text(encoding="utf-8"))
    loaded = store.load(directory)

    assert project.utterances[0].status == "generating"
    assert payload["utterances"][0]["status"] == "stale"
    assert loaded.utterances[0].status == "stale"
    assert not any(key in payload for key in ("busy", "active_synthesis", "active_synthesis_id"))


def test_safe_write_path_rejects_escape_and_symlink(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(ValueError, match="segura"):
        safe_write_path(root, "../escape")
    real = root / "real"
    real.mkdir()
    link = root / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("El sistema no admite symlinks")
    with pytest.raises(ValueError, match="simbólicos"):
        safe_write_path(root, "link/file.json")


def test_loading_legacy_project_does_not_rewrite_until_explicit_save(tmp_path: Path) -> None:
    store = ProjectStore(AppPaths(tmp_path / "Music"))
    project = DialogueProject.new()
    data = project.to_dict()
    for speaker in data["speakers"]:
        speaker.pop("tts")
    directory = store.create_directory(project)
    project_file = directory / "project.json"
    original = deterministic_json(data)
    project_file.write_text(original, encoding="utf-8")

    loaded = store.load(directory)
    assert loaded.speakers[0].tts_config.provider == "speechnote"
    assert project_file.read_text(encoding="utf-8") == original

    store.save(loaded, directory)
    saved = json.loads(project_file.read_text(encoding="utf-8"))
    assert saved["speakers"][0]["tts"]["provider"] == "speechnote"


def test_provider_settings_persist_without_transient_backend_state(tmp_path: Path) -> None:
    store = ProjectStore(AppPaths(tmp_path / "Music"))
    project = DialogueProject.new()
    project.speakers[0].tts.provider = "qwen"
    project.speakers[0].tts.voice_id = "serena"
    project.speakers[0].tts.voice_label = "Serena"
    project.speakers[0].tts.language = "spanish"
    project.speakers[0].tts.generation_options = {"seed": 2, "temperature": 0.8}
    directory = store.save(project)
    payload = (directory / "project.json").read_text(encoding="utf-8")
    loaded = store.load(directory)
    assert loaded.speakers[0].tts_config.provider == "qwen"
    assert loaded.speakers[0].tts_config.voice_id == "serena"
    assert all(
        forbidden not in payload
        for forbidden in ("active_request", '"busy"', '"pid"', '"lock"', '"loading"')
    )


def test_schema_one_project_migrates_in_memory_with_effective_audio_source(
    tmp_path: Path,
) -> None:
    store = ProjectStore(AppPaths(tmp_path / "Music"))
    project = DialogueProject.new()
    project.speakers[0].tts = SpeakerTTSConfig(
        provider="qwen",
        voice_id="serena",
        language="spanish",
    )
    data = project.to_dict()
    data["schema_version"] = 1
    for utterance in data["utterances"]:
        utterance.pop("audio_source_kind", None)
        utterance.pop("human_recording", None)
    directory = store.create_directory(project)
    project_file = directory / "project.json"
    original = deterministic_json(data)
    project_file.write_text(original, encoding="utf-8")

    loaded = store.load(directory)

    assert loaded.schema_version == SCHEMA_VERSION == 3
    assert loaded.utterances[0].audio_source_kind == "qwen"
    assert project_file.read_text(encoding="utf-8") == original


def test_human_recording_persists_and_reopens_with_managed_files(
    make_wav, tmp_path: Path
) -> None:
    store = ProjectStore(AppPaths(tmp_path / "Music"))
    project = DialogueProject.new()
    directory = store.save(project)
    source = make_wav(tmp_path / "source.wav", rate=24_000, channels=2)
    recording = import_human_recording(
        project,
        directory,
        project.utterances[0].utterance_id,
        source,
        source.name,
    )
    store.save(project, directory)

    loaded = store.load(directory)
    loaded_recording = loaded.utterances[0].human_recording

    assert loaded_recording == recording
    assert (directory / loaded_recording.original_relative_path).is_file()
    assert (directory / loaded_recording.normalized_relative_path).is_file()
    assert str(tmp_path) not in (directory / "project.json").read_text(encoding="utf-8")


def test_interrupted_human_partials_are_never_loaded_and_can_be_cleaned(
    tmp_path: Path,
) -> None:
    store = ProjectStore(AppPaths(tmp_path / "Music"))
    project = DialogueProject.new()
    directory = store.save(project)
    original_partial = directory / "audio/human/original/orphan.wav.partial"
    normalized_partial = directory / "audio/human/normalized/orphan.wav.partial"
    original_partial.write_bytes(b"partial")
    normalized_partial.write_bytes(b"partial")

    loaded = store.load(directory)

    assert loaded.utterances[0].human_recording is None
    assert human_recording_partials(directory) == (
        normalized_partial,
        original_partial,
    )
    assert cleanup_human_recording_partials(directory) == 2
    assert human_recording_partials(directory) == ()


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
def test_ambient_track_persists_and_reopens_with_only_relative_paths(
    make_wav, tmp_path: Path
) -> None:
    store = ProjectStore(AppPaths(tmp_path / "Music"))
    project = DialogueProject.new()
    directory = store.save(project)
    source = make_wav(tmp_path / "rain.wav", rate=24_000, channels=2)
    ambient = import_ambient_track(project, directory, source, "lluvia.wav")
    store.save(project, directory)

    loaded = store.load(directory)
    payload = (directory / "project.json").read_text(encoding="utf-8")

    assert loaded.ambient_track == ambient
    assert not Path(ambient.original_relative_path).is_absolute()
    assert not Path(ambient.normalized_relative_path).is_absolute()
    assert (directory / ambient.original_relative_path).is_file()
    assert (directory / ambient.normalized_relative_path).is_file()
    assert str(tmp_path) not in payload
    assert not any(key in payload for key in ('"mixing"', '"previewing"', '"partial"'))


def test_schema_two_project_opens_without_an_ambient_track(tmp_path: Path) -> None:
    store = ProjectStore(AppPaths(tmp_path / "Music"))
    project = DialogueProject.new()
    data = project.to_dict()
    data["schema_version"] = 2
    data.pop("ambient_track", None)
    directory = store.create_directory(project)
    project_file = directory / "project.json"
    original = deterministic_json(data)
    project_file.write_text(original, encoding="utf-8")

    loaded = store.load(directory)

    assert loaded.schema_version == SCHEMA_VERSION == 3
    assert loaded.ambient_track is None
    assert project_file.read_text(encoding="utf-8") == original


def test_interrupted_ambient_partials_are_not_active_and_can_be_cleaned(
    tmp_path: Path,
) -> None:
    store = ProjectStore(AppPaths(tmp_path / "Music"))
    project = DialogueProject.new()
    directory = store.save(project)
    original_partial = directory / "audio/ambient/original/orphan.ogg.partial"
    normalized_partial = directory / "audio/ambient/normalized/orphan.wav.partial"
    original_partial.write_bytes(b"partial")
    normalized_partial.write_bytes(b"partial")

    loaded = store.load(directory)

    assert loaded.ambient_track is None
    assert ambient_track_partials(directory) == (
        normalized_partial,
        original_partial,
    )
    assert cleanup_ambient_track_partials(directory) == 2
    assert ambient_track_partials(directory) == ()
