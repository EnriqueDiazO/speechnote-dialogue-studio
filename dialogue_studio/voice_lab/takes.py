"""Select a processed WAV without modifying a dry artifact or its TTS identity."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from ..audio import probe_wave, sha256_file
from ..models import DialogueProject, LabTake, Utterance
from ..paths import safe_write_path


def select_take(
    project: DialogueProject,
    directory: Path,
    line: Utterance,
    output: Path,
    expected_dry: str,
    recipe: dict,
) -> None:
    if line.status != "ready" or not line.audio_relative_path:
        raise ValueError("Se necesita una toma original vigente")
    dry = safe_write_path(directory, line.audio_relative_path)
    if (line.sha256 and line.sha256 != expected_dry) or sha256_file(dry) != expected_dry:
        raise ValueError("La toma original cambió. Vuelve a comparar.")
    info = probe_wave(output)
    if output.is_symlink() or not info.is_master_format or not info.frame_count:
        raise ValueError("La variante no es un WAV maestro")
    digest = sha256_file(output)
    if digest == expected_dry:
        raise ValueError("La variante es idéntica al original")
    take = LabTake(expected_dry, digest, info.frame_count, recipe)
    destination = safe_write_path(directory, take.relative_path)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            staged = Path(tmp) / "take.wav"
            shutil.copyfile(output, staged)
            if sha256_file(staged) != digest:
                raise ValueError("La variante cambió durante la copia")
            os.link(staged, destination)
    if sha256_file(destination) != digest:
        raise ValueError("La copia de la variante está dañada")
    line.lab_take = take
    invalidate_video(project, line)


def invalidate_video(project, line):
    line.video = line.video_webm = None
    line.approved_audio_sha256 = None
    project.touch()


def restore(project: DialogueProject, line: Utterance) -> None:
    line.lab_take = None
    invalidate_video(project, line)
