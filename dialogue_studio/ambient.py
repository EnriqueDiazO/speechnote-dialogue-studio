"""Managed project ambience import, mixing and export helpers."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

from .audio import AudioInfo, normalize_audio, probe_wave, sha256_file
from .human_recordings import (
    SUPPORTED_HUMAN_AUDIO_TYPES,
    HumanRecordingError,
    HumanRecordingLimits,
    validate_human_recording_source,
)
from .models import (
    DEFAULT_AMBIENT_CROSSFADE_SECONDS,
    DEFAULT_AMBIENT_FADE_SECONDS,
    DEFAULT_AMBIENT_GAIN_DB,
    DEFAULT_DUCKING_ATTACK_MS,
    DEFAULT_DUCKING_REDUCTION_DB,
    DEFAULT_DUCKING_RELEASE_MS,
    AmbientTrack,
    DialogueProject,
    utc_now,
)
from .paths import safe_write_path

SUPPORTED_AMBIENT_AUDIO_TYPES = dict(SUPPORTED_HUMAN_AUDIO_TYPES)


class AmbientTrackError(RuntimeError):
    """An ambient-track operation failed without replacing a valid active track."""


@dataclass(frozen=True)
class AmbientTrackLimits:
    """Editable local import limits, not universal audio-format constraints."""

    max_size_bytes: int = 200 * 1024 * 1024
    max_duration_seconds: float = 2 * 60 * 60
    validation_timeout_seconds: float = 180

    def __post_init__(self) -> None:
        if self.max_size_bytes <= 0:
            raise ValueError("max_size_bytes debe ser positivo")
        if self.max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds debe ser positivo")
        if self.validation_timeout_seconds <= 0:
            raise ValueError("validation_timeout_seconds debe ser positivo")


DEFAULT_AMBIENT_TRACK_LIMITS = AmbientTrackLimits()
Runner = Callable[..., subprocess.CompletedProcess[str]]
Normalizer = Callable[..., AudioInfo]


def _managed_copy(source: Path, partial: Path) -> None:
    if partial.exists() or partial.is_symlink():
        raise AmbientTrackError("La ruta temporal ambiental ya existe")
    partial.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with source.open("rb") as input_file, partial.open("xb") as output_file:
            shutil.copyfileobj(input_file, output_file, length=1024 * 1024)
            output_file.flush()
            os.fsync(output_file.fileno())
    except OSError as exc:
        raise AmbientTrackError(f"No se pudo conservar la pista original: {exc}") from exc


def _delete_track_files(project_dir: Path, track: AmbientTrack) -> None:
    for relative in (track.original_relative_path, track.normalized_relative_path):
        candidate = safe_write_path(project_dir, relative)
        if candidate.is_symlink():
            raise AmbientTrackError("No se elimina un enlace simbólico ambiental")
        candidate.unlink(missing_ok=True)


def import_ambient_track(
    project: DialogueProject,
    project_dir: Path,
    source: Path,
    original_filename: str,
    *,
    limits: AmbientTrackLimits = DEFAULT_AMBIENT_TRACK_LIMITS,
    runner: Runner = subprocess.run,
    normalizer: Normalizer = normalize_audio,
) -> AmbientTrack:
    """Validate, preserve and atomically associate one project ambient track."""

    validation_limits = HumanRecordingLimits(
        max_size_bytes=limits.max_size_bytes,
        max_duration_seconds=limits.max_duration_seconds,
        validation_timeout_seconds=limits.validation_timeout_seconds,
    )
    try:
        validated = validate_human_recording_source(
            source,
            original_filename,
            limits=validation_limits,
            runner=runner,
        )
    except HumanRecordingError as exc:
        raise AmbientTrackError(str(exc).replace("grabación", "pista ambiental")) from exc
    original_digest = sha256_file(source)
    previous = project.ambient_track
    if previous is not None and previous.original_sha256 == original_digest:
        return previous

    token = str(uuid4())
    original_relative = f"audio/ambient/original/{token}{validated.extension}"
    normalized_relative = f"audio/ambient/normalized/{token}.wav"
    original_final = safe_write_path(project_dir, original_relative)
    normalized_final = safe_write_path(project_dir, normalized_relative)
    original_partial = original_final.with_name(f"{original_final.name}.partial")
    normalized_partial = normalized_final.with_name(f"{normalized_final.name}.partial")
    created: list[Path] = []
    try:
        _managed_copy(source, original_partial)
        if sha256_file(original_partial) != original_digest:
            raise AmbientTrackError("La copia ambiental no coincide con el archivo subido")
        try:
            normalized_info = normalizer(
                original_partial,
                normalized_partial,
                runner=runner,
                timeout=limits.validation_timeout_seconds,
            )
        except RuntimeError as exc:
            raise AmbientTrackError(f"No se pudo normalizar la pista ambiental: {exc}") from exc
        try:
            wave_info = probe_wave(normalized_partial)
        except RuntimeError as exc:
            raise AmbientTrackError(f"El WAV ambiental no es válido: {exc}") from exc
        if not normalized_info.is_master_format or not wave_info.is_master_format:
            raise AmbientTrackError("La pista ambiental no quedó en PCM mono a 48000 Hz")
        normalized_digest = sha256_file(normalized_partial)
        track = AmbientTrack(
            enabled=True,
            original_filename=original_filename.strip(),
            original_relative_path=original_relative,
            normalized_relative_path=normalized_relative,
            original_sha256=original_digest,
            normalized_sha256=normalized_digest,
            duration_seconds=wave_info.duration_seconds,
            loop_mode=previous.loop_mode if previous else "loop",
            start_offset_seconds=previous.start_offset_seconds if previous else 0.0,
            gain_db=previous.gain_db if previous else DEFAULT_AMBIENT_GAIN_DB,
            ducking_enabled=previous.ducking_enabled if previous else True,
            ducking_reduction_db=(
                previous.ducking_reduction_db
                if previous
                else DEFAULT_DUCKING_REDUCTION_DB
            ),
            attack_ms=previous.attack_ms if previous else DEFAULT_DUCKING_ATTACK_MS,
            release_ms=previous.release_ms if previous else DEFAULT_DUCKING_RELEASE_MS,
            fade_in_seconds=(
                previous.fade_in_seconds if previous else DEFAULT_AMBIENT_FADE_SECONDS
            ),
            fade_out_seconds=(
                previous.fade_out_seconds if previous else DEFAULT_AMBIENT_FADE_SECONDS
            ),
            limiter_enabled=previous.limiter_enabled if previous else True,
            crossfade_seconds=(
                previous.crossfade_seconds
                if previous
                else DEFAULT_AMBIENT_CROSSFADE_SECONDS
            ),
            media_type=validated.media_type,
            original_size_bytes=validated.size_bytes,
            original_codec=validated.info.codec,
            original_sample_rate=validated.info.sample_rate,
            original_channels=validated.info.channels,
            imported_at=utc_now(),
        )
        track.validate()
        if original_final.exists() or normalized_final.exists():
            raise AmbientTrackError("Se detectó una colisión de archivos ambientales")
        os.replace(original_partial, original_final)
        created.append(original_final)
        os.replace(normalized_partial, normalized_final)
        created.append(normalized_final)
        project.ambient_track = track
        project.touch()
        if previous is not None:
            with suppress(OSError, ValueError, AmbientTrackError):
                _delete_track_files(project_dir, previous)
        return track
    except Exception:
        for candidate in (*created, original_partial, normalized_partial):
            candidate.unlink(missing_ok=True)
        raise


def import_ambient_track_bytes(
    project: DialogueProject,
    project_dir: Path,
    payload: bytes,
    original_filename: str,
    temporary_root: Path,
    *,
    limits: AmbientTrackLimits = DEFAULT_AMBIENT_TRACK_LIMITS,
) -> AmbientTrack:
    """Stage an uploaded ambient payload without persisting the temporary path."""

    if not payload:
        raise AmbientTrackError("El archivo ambiental está vacío")
    if len(payload) > limits.max_size_bytes:
        maximum_mib = limits.max_size_bytes / (1024 * 1024)
        raise AmbientTrackError(f"La pista excede el límite local de {maximum_mib:g} MiB")
    staging = safe_write_path(
        temporary_root,
        Path("ambient-imports") / f"{uuid4()}.upload",
    )
    staging.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with staging.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        return import_ambient_track(
            project,
            project_dir,
            staging,
            original_filename,
            limits=limits,
        )
    finally:
        staging.unlink(missing_ok=True)


def update_ambient_track(project: DialogueProject, **changes: object) -> AmbientTrack:
    if project.ambient_track is None:
        raise AmbientTrackError("El proyecto todavía no tiene pista ambiental")
    try:
        updated = replace(project.ambient_track, **changes)
    except TypeError as exc:
        raise AmbientTrackError(f"Configuración ambiental desconocida: {exc}") from exc
    updated.validate()
    project.ambient_track = updated
    project.touch()
    return updated


def delete_ambient_track(project: DialogueProject, project_dir: Path) -> None:
    track = project.ambient_track
    if track is None:
        return
    _delete_track_files(project_dir, track)
    project.ambient_track = None
    project.touch()


def ambient_track_partials(project_dir: Path) -> tuple[Path, ...]:
    candidates: list[Path] = []
    for relative in ("audio/ambient/original", "audio/ambient/normalized"):
        directory = safe_write_path(project_dir, relative)
        if not directory.is_dir() or directory.is_symlink():
            continue
        candidates.extend(
            candidate
            for candidate in directory.glob("*.partial")
            if candidate.is_file() and not candidate.is_symlink()
        )
    return tuple(sorted(candidates))


def cleanup_ambient_track_partials(project_dir: Path) -> int:
    partials = ambient_track_partials(project_dir)
    for candidate in partials:
        candidate.unlink(missing_ok=True)
    return len(partials)
