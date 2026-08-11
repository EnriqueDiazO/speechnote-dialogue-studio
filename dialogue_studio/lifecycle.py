"""Derived utterance audio lifecycle with no persisted READY source of truth."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from .audio import probe_wave
from .models import Utterance
from .paths import safe_write_path


class UtteranceLifecycle(str, Enum):
    DRAFT = "DRAFT"
    DIRTY = "DIRTY"
    READY = "READY"
    ERROR = "ERROR"
    HUMAN = "HUMAN"
    MISSING = "MISSING"


def usable_audio_path(utterance: Utterance, project_dir: Path | None) -> Path | None:
    """Cheaply validate the selected normalized project artifact without hashing it."""

    if project_dir is None or not utterance.audio_relative_path:
        return None
    try:
        candidate = safe_write_path(project_dir, utterance.audio_relative_path)
        if not candidate.is_file() or candidate.is_symlink() or candidate.stat().st_size <= 0:
            return None
        info = probe_wave(candidate)
    except (OSError, RuntimeError, ValueError):
        return None
    if not info.is_master_format or info.duration_seconds <= 0:
        return None
    return candidate


def derive_utterance_lifecycle(
    utterance: Utterance,
    project_dir: Path | None,
    current_synthesis_key: str | None = None,
) -> UtteranceLifecycle:
    """Derive current artifact state separately from the last synthesis attempt."""

    audio = usable_audio_path(utterance, project_dir)
    if utterance.audio_source_kind == "human_recording":
        recording = utterance.human_recording
        if (
            recording is not None
            and audio is not None
            and utterance.audio_relative_path == recording.normalized_relative_path
        ):
            return UtteranceLifecycle.HUMAN
        return UtteranceLifecycle.MISSING if recording is not None else UtteranceLifecycle.DRAFT
    if audio is None:
        if utterance.audio_relative_path or utterance.synthesis_provenance is not None:
            return UtteranceLifecycle.MISSING
        if (
            utterance.last_synthesis_attempt is not None
            and utterance.last_synthesis_attempt.status == "error"
        ):
            return UtteranceLifecycle.ERROR
        if utterance.status == "error" and utterance.error_message:
            # Compatibility for v1/v2 errors created before structured attempts.
            return UtteranceLifecycle.ERROR
        return UtteranceLifecycle.DRAFT
    provenance = utterance.synthesis_provenance
    if provenance is None or current_synthesis_key is None:
        return UtteranceLifecycle.DIRTY
    if provenance.synthesis_key != current_synthesis_key:
        return UtteranceLifecycle.DIRTY
    if utterance.sha256 != provenance.audio_sha256:
        return UtteranceLifecycle.DIRTY
    return UtteranceLifecycle.READY
