from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from dialogue_studio.audio import sha256_file
from dialogue_studio.models import DialogueProject, HumanRecording
from dialogue_studio.paths import (
    AppPaths,
    canonical_project_dir_name,
    safe_write_path,
    slugify,
)
from dialogue_studio.service import add_utterance, build_master
from dialogue_studio.srt_export import build_srt
from dialogue_studio.storage import (
    ProjectDirectoryCollisionError,
    ProjectStore,
    deterministic_json,
)


@pytest.mark.parametrize(
    ("title", "expected"),
    (
        ("Capítulo dos: La teoría", "capitulo-dos-la-teoria"),
        ("Teoremas I–III: Redes sin ciclos", "teoremas-i-iii-redes-sin-ciclos"),
        ("¿Qué significa N_i(t)?", "que-significa-n-i-t"),
    ),
)
def test_project_title_slug_is_safe_and_deterministic(title: str, expected: str) -> None:
    assert slugify(title) == expected
    assert slugify(title) == slugify(title)
    assert "/" not in slugify(title)
    assert ".." not in slugify(title)


def test_canonical_project_directory_uses_untitled_fallback_and_stable_id() -> None:
    project = DialogueProject.new()
    assert canonical_project_dir_name("", project.project_id) == (
        f"dialogo-sin-titulo-{project.project_id[:8]}"
    )
    assert canonical_project_dir_name("***", project.project_id) == (
        f"dialogo-{project.project_id[:8]}"
    )


def _configure_mixed_audio(project: DialogueProject, directory: Path, make_wav) -> None:
    if len(project.utterances) == 1:
        add_utterance(
            project,
            project.speakers[1].speaker_id,
            "Respuesta humana",
        )
    tts, human = project.utterances
    tts_relative = f"audio/normalized/{tts.utterance_id}.wav"
    tts_path = make_wav(directory / tts_relative, duration=0.1)
    tts.audio_relative_path = tts_relative
    tts.duration_seconds = 0.1
    tts.sha256 = sha256_file(tts_path)
    tts.status = "ready"

    original_relative = f"audio/human/original/{human.utterance_id}.wav"
    normalized_relative = f"audio/human/normalized/{human.utterance_id}.wav"
    original = make_wav(directory / original_relative, duration=0.2, rate=24_000)
    normalized = make_wav(directory / normalized_relative, duration=0.2)
    human.audio_source_kind = "human_recording"
    human.audio_relative_path = normalized_relative
    human.duration_seconds = 0.2
    human.sha256 = sha256_file(normalized)
    human.status = "ready"
    human.human_recording = HumanRecording(
        original_filename="respuesta-humana.wav",
        original_relative_path=original_relative,
        normalized_relative_path=normalized_relative,
        media_type="audio/wav",
        original_sha256=sha256_file(original),
        normalized_sha256=sha256_file(normalized),
        duration_seconds=0.2,
        original_sample_rate=24_000,
        original_channels=1,
        normalized_sample_rate=48_000,
        normalized_channels=1,
        imported_at="2026-08-09T00:00:00+00:00",
        original_size_bytes=original.stat().st_size,
        original_codec="pcm_s16le",
        written_text_sha256=hashlib.sha256(human.text.encode("utf-8")).hexdigest(),
    )


def test_save_renames_once_and_preserves_assets_exports_reopen_and_listing(
    make_wav,
    tmp_path: Path,
) -> None:
    paths = AppPaths(tmp_path / "Música")
    store = ProjectStore(paths)
    project = DialogueProject.new()
    project_id = project.project_id
    old_directory = store.save(project)
    _configure_mixed_audio(project, old_directory, make_wav)
    store.save(project, old_directory)
    srt_before = build_srt(project, old_directory)
    master_before, _ = build_master(project, old_directory)
    note = old_directory / "exports" / "keep-me.txt"
    note.write_text("contenido preservado", encoding="utf-8")
    relative_master = master_before.relative_to(old_directory)

    project.title = "Capítulo dos: La teoría"
    new_directory = store.save(project, old_directory)

    assert project.project_id == project_id
    assert new_directory.name == f"capitulo-dos-la-teoria-{project_id[:8]}"
    assert not old_directory.exists()
    assert new_directory.is_dir()
    assert (new_directory / "exports/keep-me.txt").read_text(encoding="utf-8") == (
        "contenido preservado"
    )
    assert (new_directory / relative_master).is_file()
    for utterance in project.utterances:
        assert (new_directory / utterance.audio_relative_path).is_file()
    recording = project.utterances[1].human_recording
    assert recording is not None
    assert (new_directory / recording.original_relative_path).is_file()
    assert (new_directory / recording.normalized_relative_path).is_file()
    assert build_srt(project, new_directory) == srt_before
    master_after, _ = build_master(project, new_directory)
    assert master_after.parent == new_directory / "exports"

    inode = new_directory.stat().st_ino
    second_save = store.save(project, new_directory)
    reopened = store.load(second_save)
    records = store.list_projects()

    assert second_save == new_directory
    assert second_save.stat().st_ino == inode
    assert not old_directory.exists()
    assert reopened.project_id == project_id
    assert reopened.title == project.title
    assert reopened.utterances[1].human_recording == recording
    assert [(record.project_id, record.directory) for record in records] == [
        (project_id, new_directory)
    ]


def test_technical_save_persists_title_without_renaming_existing_directory(
    tmp_path: Path,
) -> None:
    paths = AppPaths(tmp_path / "Música")
    store = ProjectStore(paths)
    project = DialogueProject.new()
    old_directory = store.save(project)
    project.title = "Título aún no confirmado"

    returned = store.save(project, old_directory, sync_directory_name=False)

    canonical = paths.new_project_dir(project.title, project.project_id)
    assert returned == old_directory
    assert old_directory.is_dir()
    assert not canonical.exists()
    assert json.loads((old_directory / "project.json").read_text(encoding="utf-8"))[
        "title"
    ] == project.title


def test_repeated_title_changes_keep_one_directory_and_the_same_id(tmp_path: Path) -> None:
    paths = AppPaths(tmp_path / "Música")
    store = ProjectStore(paths)
    project = DialogueProject.new("A")
    project_id = project.project_id
    directory = store.save(project)

    for title in ("B", "Capítulo dos la teoría", "Expresiones temporales"):
        previous = directory
        project.title = title
        directory = store.save(project, directory)
        assert not previous.exists()
        assert directory.name.endswith(f"-{project_id[:8]}")
        assert project.project_id == project_id
        assert len([item for item in paths.projects.iterdir() if item.is_dir()]) == 1

    assert directory == paths.new_project_dir("Expresiones temporales", project_id)


def test_idempotent_save_does_not_call_filesystem_rename(
    monkeypatch,
    tmp_path: Path,
) -> None:
    store = ProjectStore(AppPaths(tmp_path / "Música"))
    project = DialogueProject.new("Nombre canónico")
    directory = store.save(project)
    rename_calls: list[tuple[Path, Path]] = []
    original_rename = Path.rename

    def tracked_rename(source: Path, target: Path) -> Path:
        rename_calls.append((source, target))
        return original_rename(source, target)

    monkeypatch.setattr(Path, "rename", tracked_rename)

    assert store.save(project, directory) == directory
    assert rename_calls == []


def test_collision_with_another_project_never_overwrites_target(tmp_path: Path) -> None:
    paths = AppPaths(tmp_path / "Música")
    store = ProjectStore(paths)
    project = DialogueProject.new("Original")
    old_directory = store.save(project)
    project.title = "Título en colisión"
    collision = paths.new_project_dir(project.title, project.project_id)
    collision.mkdir()
    other = DialogueProject.new("Otro proyecto")
    (collision / "project.json").write_text(
        deterministic_json(other.to_dict()),
        encoding="utf-8",
    )
    sentinel = collision / "sentinel.txt"
    sentinel.write_text("no sobrescribir", encoding="utf-8")

    with pytest.raises(ProjectDirectoryCollisionError, match="otro proyecto"):
        store.save(project, old_directory)
    with pytest.raises(ValueError, match="pertenece a otro proyecto"):
        store.save(project, collision, sync_directory_name=False)

    assert old_directory.is_dir()
    assert collision.is_dir()
    assert sentinel.read_text(encoding="utf-8") == "no sobrescribir"
    assert json.loads((collision / "project.json").read_text(encoding="utf-8"))[
        "project_id"
    ] == other.project_id


def test_legacy_mismatched_directory_is_reconciled_only_when_saved(tmp_path: Path) -> None:
    paths = AppPaths(tmp_path / "Música")
    store = ProjectStore(paths)
    project = DialogueProject.new("Redes neuronales de orden cero")
    legacy = safe_write_path(
        paths.projects,
        f"dialogo-sin-titulo-{project.project_id[:8]}",
    )
    legacy.mkdir()
    (legacy / "project.json").write_text(
        deterministic_json(project.to_dict()),
        encoding="utf-8",
    )

    loaded = store.load(legacy)
    assert legacy.is_dir()
    canonical = store.save(loaded, legacy)

    assert canonical == paths.new_project_dir(project.title, project.project_id)
    assert canonical.is_dir()
    assert not legacy.exists()
    assert store.load(canonical).project_id == project.project_id


def test_stale_old_path_adopts_existing_canonical_directory_for_same_id(
    tmp_path: Path,
) -> None:
    paths = AppPaths(tmp_path / "Música")
    store = ProjectStore(paths)
    project = DialogueProject.new()
    old_directory = store.save(project)
    project.title = "Nombre nuevo"
    canonical = paths.new_project_dir(project.title, project.project_id)
    old_directory.rename(canonical)

    adopted = store.save(project, old_directory, sync_directory_name=False)
    second = store.save(project, adopted)

    assert adopted == second == canonical
    assert not old_directory.exists()
    assert json.loads((canonical / "project.json").read_text(encoding="utf-8"))[
        "title"
    ] == project.title
