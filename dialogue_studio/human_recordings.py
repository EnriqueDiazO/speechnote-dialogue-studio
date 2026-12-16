"""Validation and managed import of externally recorded human audio."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
from array import array
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .audio import AudioInfo, normalize_audio, probe_audio, probe_wave, sha256_file
from .models import (
    DialogueProject,
    HumanRecording,
    SpeakerTTSConfig,
    Utterance,
    UtteranceTTSOverride,
    is_valid_audio_source_kind,
    utc_now,
)
from .paths import safe_write_path

SUPPORTED_HUMAN_AUDIO_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
}


class HumanRecordingError(RuntimeError):
    """A human recording could not be accepted without changing the project."""


@dataclass(frozen=True)
class HumanRecordingLimits:
    """Local policy defaults, not universal limits for recorded speech."""

    max_size_bytes: int = 200 * 1024 * 1024
    max_duration_seconds: float = 30 * 60
    validation_timeout_seconds: float = 180

    def __post_init__(self) -> None:
        if self.max_size_bytes <= 0:
            raise ValueError("max_size_bytes debe ser positivo")
        if self.max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds debe ser positivo")
        if self.validation_timeout_seconds <= 0:
            raise ValueError("validation_timeout_seconds debe ser positivo")


DEFAULT_HUMAN_RECORDING_LIMITS = HumanRecordingLimits()


@dataclass(frozen=True)
class ValidatedHumanAudio:
    info: AudioInfo
    size_bytes: int
    extension: str
    media_type: str


Runner = Callable[..., subprocess.CompletedProcess[str]]
Normalizer = Callable[..., AudioInfo]


def _safe_original_name(original_filename: str) -> tuple[str, str]:
    name = original_filename.strip()
    if (
        not name
        or name in {".", ".."}
        or Path(name).name != name
        or "/" in name
        or "\\" in name
        or "\x00" in name
    ):
        raise HumanRecordingError("El nombre del archivo de audio no es válido")
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED_HUMAN_AUDIO_TYPES:
        supported = ", ".join(SUPPORTED_HUMAN_AUDIO_TYPES)
        raise HumanRecordingError(f"Formato no admitido. Usa uno de: {supported}")
    return name, extension


def _finite_decoding_check(
    source: Path,
    *,
    runner: Runner,
    timeout: float,
) -> None:
    descriptor, temporary_name = tempfile.mkstemp(suffix=".f32")
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        try:
            result = runner(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-y",
                    "-i",
                    str(source),
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-sn",
                    "-dn",
                    "-ac",
                    "1",
                    "-ar",
                    "48000",
                    "-c:a",
                    "pcm_f32le",
                    "-f",
                    "f32le",
                    str(temporary),
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise HumanRecordingError("FFmpeg no está disponible") from exc
        except subprocess.TimeoutExpired as exc:
            raise HumanRecordingError("FFmpeg agotó el tiempo al validar la grabación") from exc
        if result.returncode != 0:
            detail = " ".join((result.stderr or "").strip().split())[-800:]
            raise HumanRecordingError(
                "FFmpeg no pudo decodificar la grabación"
                + (f": {detail}" if detail else "")
            )

        samples_seen = 0
        with temporary.open("rb") as decoded:
            while chunk := decoded.read(64 * 1024):
                if len(chunk) % 4:
                    raise HumanRecordingError("FFmpeg produjo muestras incompletas")
                samples = array("f")
                samples.frombytes(chunk)
                if sys.byteorder != "little":
                    samples.byteswap()
                samples_seen += len(samples)
                if any(not math.isfinite(sample) for sample in samples):
                    raise HumanRecordingError("La grabación contiene muestras NaN o infinitas")
        if samples_seen == 0:
            raise HumanRecordingError("La grabación no contiene muestras de audio")
    except OSError as exc:
        raise HumanRecordingError(f"No se pudo validar la grabación: {exc}") from exc
    finally:
        temporary.unlink(missing_ok=True)


def validate_human_recording_source(
    source: Path,
    original_filename: str,
    *,
    limits: HumanRecordingLimits = DEFAULT_HUMAN_RECORDING_LIMITS,
    runner: Runner = subprocess.run,
) -> ValidatedHumanAudio:
    """Validate container, limits, decodability and finite decoded samples."""

    _, extension = _safe_original_name(original_filename)
    if source.is_symlink() or not source.is_file():
        raise HumanRecordingError("No se encontró un archivo de audio regular")
    try:
        size = source.stat().st_size
    except OSError as exc:
        raise HumanRecordingError("No se pudo leer el tamaño de la grabación") from exc
    if size <= 0:
        raise HumanRecordingError("El archivo de audio está vacío")
    if size > limits.max_size_bytes:
        maximum_mib = limits.max_size_bytes / (1024 * 1024)
        raise HumanRecordingError(
            f"La grabación excede el límite local de {maximum_mib:g} MiB"
        )
    try:
        info = probe_audio(source, runner=runner)
    except RuntimeError as exc:
        raise HumanRecordingError(f"No se pudo leer la grabación: {exc}") from exc
    if (
        not math.isfinite(info.duration_seconds)
        or info.duration_seconds <= 0
        or info.sample_rate <= 0
        or info.channels <= 0
    ):
        raise HumanRecordingError("La grabación tiene metadatos de audio no válidos")
    if info.duration_seconds > limits.max_duration_seconds:
        maximum_minutes = limits.max_duration_seconds / 60
        raise HumanRecordingError(
            f"La grabación excede el límite local de {maximum_minutes:g} minutos"
        )
    _finite_decoding_check(
        source,
        runner=runner,
        timeout=limits.validation_timeout_seconds,
    )
    return ValidatedHumanAudio(
        info=info,
        size_bytes=size,
        extension=extension,
        media_type=SUPPORTED_HUMAN_AUDIO_TYPES[extension],
    )


def _managed_copy(source: Path, partial: Path) -> None:
    if partial.exists() or partial.is_symlink():
        raise HumanRecordingError("La ruta temporal de importación ya existe")
    partial.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with source.open("rb") as input_file, partial.open("xb") as output_file:
            shutil.copyfileobj(input_file, output_file, length=1024 * 1024)
            output_file.flush()
            os.fsync(output_file.fileno())
    except OSError as exc:
        raise HumanRecordingError(f"No se pudo conservar la grabación original: {exc}") from exc


def _utterance(project: DialogueProject, utterance_id: str) -> Utterance:
    selected = next(
        (item for item in project.utterances if item.utterance_id == utterance_id),
        None,
    )
    if selected is None:
        raise HumanRecordingError("La intervención seleccionada ya no existe")
    return selected


def _recording_is_referenced(
    project: DialogueProject,
    recording: HumanRecording,
    *,
    excluding_utterance_id: str,
) -> bool:
    return any(
        item.utterance_id != excluding_utterance_id
        and item.human_recording is not None
        and (
            item.human_recording.original_relative_path == recording.original_relative_path
            or item.human_recording.normalized_relative_path
            == recording.normalized_relative_path
        )
        for item in project.utterances
    )


def _delete_recording_files(
    project: DialogueProject,
    project_dir: Path,
    recording: HumanRecording,
    *,
    excluding_utterance_id: str,
) -> None:
    if _recording_is_referenced(
        project,
        recording,
        excluding_utterance_id=excluding_utterance_id,
    ):
        return
    for relative in (
        recording.original_relative_path,
        recording.normalized_relative_path,
    ):
        candidate = safe_write_path(project_dir, relative)
        if candidate.is_symlink():
            raise HumanRecordingError("No se elimina un enlace simbólico administrado")
        candidate.unlink(missing_ok=True)


def import_human_recording(
    project: DialogueProject,
    project_dir: Path,
    utterance_id: str,
    source: Path,
    original_filename: str,
    *,
    limits: HumanRecordingLimits = DEFAULT_HUMAN_RECORDING_LIMITS,
    runner: Runner = subprocess.run,
    normalizer: Normalizer = normalize_audio,
) -> HumanRecording:
    """Validate and atomically associate one managed original and normalized WAV."""

    utterance = _utterance(project, utterance_id)
    validated = validate_human_recording_source(
        source,
        original_filename,
        limits=limits,
        runner=runner,
    )
    original_digest = sha256_file(source)
    if (
        utterance.human_recording is not None
        and utterance.human_recording.original_sha256 == original_digest
    ):
        return utterance.human_recording
    previous_recording = utterance.human_recording

    token = str(uuid4())
    original_relative = f"audio/human/original/{token}{validated.extension}"
    normalized_relative = f"audio/human/normalized/{token}.wav"
    original_final = safe_write_path(project_dir, original_relative)
    normalized_final = safe_write_path(project_dir, normalized_relative)
    original_partial = original_final.with_name(f"{original_final.name}.partial")
    normalized_partial = normalized_final.with_name(f"{normalized_final.name}.partial")
    created: list[Path] = []
    try:
        _managed_copy(source, original_partial)
        if sha256_file(original_partial) != original_digest:
            raise HumanRecordingError("La copia administrada no coincide con el archivo subido")
        try:
            normalized_info = normalizer(
                original_partial,
                normalized_partial,
                runner=runner,
                timeout=limits.validation_timeout_seconds,
            )
        except RuntimeError as exc:
            raise HumanRecordingError(f"No se pudo normalizar la grabación: {exc}") from exc
        try:
            wave_info = probe_wave(normalized_partial)
        except RuntimeError as exc:
            raise HumanRecordingError(f"El WAV normalizado no es válido: {exc}") from exc
        if not normalized_info.is_master_format or not wave_info.is_master_format:
            raise HumanRecordingError("La normalización no produjo WAV PCM mono a 48000 Hz")
        if normalized_info.duration_seconds <= 0 or wave_info.duration_seconds <= 0:
            raise HumanRecordingError("La grabación normalizada quedó vacía")

        normalized_digest = sha256_file(normalized_partial)
        recording = HumanRecording(
            original_filename=original_filename.strip(),
            original_relative_path=original_relative,
            normalized_relative_path=normalized_relative,
            media_type=validated.media_type,
            original_sha256=original_digest,
            normalized_sha256=normalized_digest,
            duration_seconds=wave_info.duration_seconds,
            original_sample_rate=validated.info.sample_rate,
            original_channels=validated.info.channels,
            normalized_sample_rate=wave_info.sample_rate,
            normalized_channels=wave_info.channels,
            imported_at=utc_now(),
            original_size_bytes=validated.size_bytes,
            original_codec=validated.info.codec,
            written_text_sha256=hashlib.sha256(utterance.text.encode("utf-8")).hexdigest(),
        )
        recording.validate()
        if original_final.exists() or normalized_final.exists():
            raise HumanRecordingError("Se detectó una colisión de archivos administrados")
        os.replace(original_partial, original_final)
        created.append(original_final)
        os.replace(normalized_partial, normalized_final)
        created.append(normalized_final)

        utterance.audio_source_kind = "human_recording"
        utterance.human_recording = recording
        utterance.lab_take = None
        utterance.audio_relative_path = normalized_relative
        utterance.duration_seconds = recording.duration_seconds
        utterance.sha256 = recording.normalized_sha256
        utterance.audio_fingerprint = recording.normalized_sha256
        utterance.status = "ready"
        utterance.error_message = None
        utterance.updated_at = utc_now()
        project.touch()
        if previous_recording is not None and previous_recording != recording:
            # The new association is valid; an orphan is safer than rolling it back.
            with suppress(OSError, ValueError, HumanRecordingError):
                _delete_recording_files(
                    project,
                    project_dir,
                    previous_recording,
                    excluding_utterance_id=utterance_id,
                )
        return recording
    except Exception:
        for path in (*created, original_partial, normalized_partial):
            path.unlink(missing_ok=True)
        raise


def import_human_recording_bytes(
    project: DialogueProject,
    project_dir: Path,
    utterance_id: str,
    payload: bytes,
    original_filename: str,
    temporary_root: Path,
    *,
    limits: HumanRecordingLimits = DEFAULT_HUMAN_RECORDING_LIMITS,
) -> HumanRecording:
    """Stage an uploaded payload without ever persisting its temporary path."""

    if not payload:
        raise HumanRecordingError("El archivo de audio está vacío")
    if len(payload) > limits.max_size_bytes:
        maximum_mib = limits.max_size_bytes / (1024 * 1024)
        raise HumanRecordingError(
            f"La grabación excede el límite local de {maximum_mib:g} MiB"
        )
    staging = safe_write_path(
        temporary_root,
        Path("human-imports") / f"{uuid4()}.upload",
    )
    staging.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with staging.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        return import_human_recording(
            project,
            project_dir,
            utterance_id,
            staging,
            original_filename,
            limits=limits,
        )
    finally:
        staging.unlink(missing_ok=True)


def set_utterance_audio_source(
    project: DialogueProject,
    project_dir: Path,
    utterance_id: str,
    source_kind: str,
    *,
    delete_preserved_recording: bool = False,
    tts_defaults: SpeakerTTSConfig | None = None,
) -> Utterance:
    """Switch source explicitly while preserving a human recording by default."""

    if not is_valid_audio_source_kind(source_kind):
        raise HumanRecordingError(f"Origen de audio desconocido: {source_kind}")
    if tts_defaults is not None and tts_defaults.provider != source_kind:
        raise HumanRecordingError("La configuración TTS no corresponde al origen seleccionado")
    utterance = _utterance(project, utterance_id)
    previous_kind = utterance.audio_source_kind
    recording = utterance.human_recording
    if source_kind == previous_kind and not delete_preserved_recording:
        return utterance

    utterance.lab_take = None
    if source_kind == "human_recording":
        utterance.audio_source_kind = "human_recording"
        if recording is None:
            utterance.audio_relative_path = None
            utterance.duration_seconds = None
            utterance.sha256 = None
            utterance.audio_fingerprint = None
            utterance.status = "draft"
            utterance.error_message = None
        else:
            normalized = safe_write_path(project_dir, recording.normalized_relative_path)
            if normalized.is_file() and not normalized.is_symlink():
                try:
                    valid = probe_wave(normalized).is_master_format
                except RuntimeError:
                    valid = False
            else:
                valid = False
            utterance.audio_relative_path = recording.normalized_relative_path if valid else None
            utterance.duration_seconds = recording.duration_seconds if valid else None
            utterance.sha256 = recording.normalized_sha256 if valid else None
            utterance.audio_fingerprint = recording.normalized_sha256 if valid else None
            utterance.status = "ready" if valid else "error"
            utterance.error_message = (
                None
                if valid
                else f"Falta la grabación humana normalizada de la intervención {utterance.order}"
            )
    else:
        if delete_preserved_recording and recording is not None:
            _delete_recording_files(
                project,
                project_dir,
                recording,
                excluding_utterance_id=utterance_id,
            )
            utterance.human_recording = None
        if previous_kind == "human_recording":
            utterance.audio_relative_path = None
            utterance.duration_seconds = None
            utterance.sha256 = None
            utterance.audio_fingerprint = None
            utterance.status = "draft"
            utterance.error_message = None
        else:
            utterance.mark_stale()
        override = UtteranceTTSOverride(provider=source_kind)
        if tts_defaults is not None:
            override.model_id = tts_defaults.model_id
            override.voice_id = tts_defaults.voice_id or None
            override.language = tts_defaults.language
            override.speed = tts_defaults.speed
            override.generation_options = dict(tts_defaults.generation_options)
            override.instruction_text = tts_defaults.instruction_text
        utterance.tts_override = override
        utterance.audio_source_kind = source_kind
    utterance.updated_at = utc_now()
    project.touch()
    return utterance


def delete_human_recording(
    project: DialogueProject,
    project_dir: Path,
    utterance_id: str,
) -> None:
    """Remove only managed recording files and keep script and speaker data."""

    utterance = _utterance(project, utterance_id)
    recording = utterance.human_recording
    if recording is None:
        return
    _delete_recording_files(
        project,
        project_dir,
        recording,
        excluding_utterance_id=utterance_id,
    )
    was_active = utterance.audio_source_kind == "human_recording"
    utterance.human_recording = None
    if was_active:
        base_provider = project.speaker(utterance.speaker_id).tts_config.provider
        utterance.audio_source_kind = base_provider
        utterance.lab_take = None
        utterance.audio_relative_path = None
        utterance.duration_seconds = None
        utterance.sha256 = None
        utterance.audio_fingerprint = None
        utterance.status = "draft"
        utterance.error_message = None
    utterance.updated_at = utc_now()
    project.touch()


def human_recording_text_changed(utterance: Utterance) -> bool:
    recording = utterance.human_recording
    if recording is None:
        return False
    current = hashlib.sha256(utterance.text.encode("utf-8")).hexdigest()
    return current != recording.written_text_sha256


def reuse_human_recording(
    project: DialogueProject,
    project_dir: Path,
    utterance_id: str,
) -> Utterance:
    """Verify and reuse a managed human segment without invoking any TTS backend."""

    utterance = _utterance(project, utterance_id)
    if utterance.audio_source_kind != "human_recording":
        raise HumanRecordingError("La intervención no usa una grabación humana")
    recording = utterance.human_recording
    message = f"Falta la grabación humana normalizada de la intervención {utterance.order}"
    valid = False
    if recording is not None:
        try:
            normalized = safe_write_path(project_dir, recording.normalized_relative_path)
            valid = (
                normalized.is_file()
                and not normalized.is_symlink()
                and probe_wave(normalized).is_master_format
                and sha256_file(normalized) == recording.normalized_sha256
            )
        except (OSError, RuntimeError, ValueError):
            valid = False
    if not valid or recording is None:
        utterance.status = "error"
        utterance.error_message = message
        utterance.updated_at = utc_now()
        project.touch()
        raise HumanRecordingError(message)
    utterance.lab_take = None
    utterance.audio_relative_path = recording.normalized_relative_path
    utterance.duration_seconds = recording.duration_seconds
    utterance.sha256 = recording.normalized_sha256
    utterance.audio_fingerprint = recording.normalized_sha256
    utterance.status = "ready"
    utterance.error_message = None
    utterance.updated_at = utc_now()
    return utterance
