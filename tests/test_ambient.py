from __future__ import annotations

from pathlib import Path

import pytest

from dialogue_studio.ambient import AmbientTrackError, import_ambient_track
from dialogue_studio.audio import has_ffmpeg, probe_audio
from dialogue_studio.models import DialogueProject

pytestmark = pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")


def test_import_ambient_preserves_original_and_normalizes_atomically(
    make_wav, tmp_path: Path
) -> None:
    project = DialogueProject.new()
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "library.wav", duration=0.2, rate=24_000, channels=2)
    original_bytes = source.read_bytes()

    track = import_ambient_track(project, project_dir, source, "biblioteca.wav")

    managed_original = project_dir / track.original_relative_path
    managed_normalized = project_dir / track.normalized_relative_path
    assert managed_original.read_bytes() == source.read_bytes() == original_bytes
    assert probe_audio(managed_normalized).is_master_format
    assert project.ambient_track == track
    assert track.loop_mode == "loop"
    assert track.gain_db == -24
    assert track.ducking_enabled
    assert not list(project_dir.rglob("*.partial"))


def test_invalid_ambient_does_not_replace_active_track(make_wav, tmp_path: Path) -> None:
    project = DialogueProject.new()
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "valid.wav", duration=0.1)
    active = import_ambient_track(project, project_dir, source, source.name)
    invalid = tmp_path / "invalid.mp3"
    invalid.write_bytes(b"not audio")

    with pytest.raises(AmbientTrackError):
        import_ambient_track(project, project_dir, invalid, invalid.name)

    assert project.ambient_track == active
    assert (project_dir / active.original_relative_path).is_file()
    assert (project_dir / active.normalized_relative_path).is_file()
