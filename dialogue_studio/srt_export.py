"""Deterministic SubRip export synchronized to the selected final dialogue audio."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .models import DialogueProject
from .paths import slugify
from .service import (
    DialogueAudioIssue,
    DialogueAudioUnavailableError,
    ResolvedDialogueAudio,
    resolve_dialogue_audio,
)


class SRTExportUnavailableError(ValueError):
    """The synchronized SRT cannot be built because final audio is missing."""

    def __init__(self, issues: tuple[DialogueAudioIssue, ...]) -> None:
        self.issues = issues
        details = "\n".join(
            f"- Intervención {item.intervention_number} — {item.reason}" for item in issues
        )
        super().__init__(
            "No se puede exportar el SRT todavía.\n\n"
            f"Falta audio en:\n{details}"
        )


@dataclass(frozen=True)
class SRTCue:
    cue_number: int
    intervention_number: int
    intervention_name: str | None
    speaker: str
    text: str
    start_ms: int
    end_ms: int


def format_srt_timestamp(milliseconds: int) -> str:
    """Format a non-negative integer millisecond offset as a SubRip timestamp."""

    if isinstance(milliseconds, bool) or not isinstance(milliseconds, int):
        raise TypeError("El timestamp SRT debe expresarse en milisegundos enteros")
    if milliseconds < 0:
        raise ValueError("El timestamp SRT no puede ser negativo")
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _frames_to_milliseconds(frames: int, sample_rate: int) -> int:
    if frames < 0 or sample_rate <= 0:
        raise ValueError("La posición de audio no es válida")
    # Round the absolute frame boundary once, using integer half-up arithmetic.
    return (frames * 1_000 + sample_rate // 2) // sample_rate


def _normalize_cue_text(text: str) -> str:
    """Keep textual content while removing blank separators that terminate SRT cues."""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    return "\n".join(line for line in lines if line.strip()).strip()


def build_srt_timeline(
    project: DialogueProject,
    segments: tuple[ResolvedDialogueAudio, ...],
) -> tuple[SRTCue, ...]:
    """Build cue boundaries from exact WAV frame counts and the master pause policy."""

    if len(segments) != len(project.utterances):
        raise ValueError("La línea temporal necesita audio para cada intervención")
    sample_rates = {segment.sample_rate for segment in segments}
    if len(sample_rates) != 1:
        raise ValueError("Todos los segmentos del diálogo deben usar la misma frecuencia")
    sample_rate = next(iter(sample_rates))
    pause_frames = round(sample_rate * project.pause_ms / 1_000)
    cursor_frames = 0
    cues: list[SRTCue] = []
    for cue_number, segment in enumerate(segments, start=1):
        utterance = segment.utterance
        start_frames = cursor_frames
        end_frames = start_frames + segment.frame_count
        cues.append(
            SRTCue(
                cue_number=cue_number,
                intervention_number=utterance.order,
                intervention_name=None,
                speaker=project.speaker(utterance.speaker_id).name,
                text=_normalize_cue_text(utterance.text),
                start_ms=_frames_to_milliseconds(start_frames, sample_rate),
                end_ms=_frames_to_milliseconds(end_frames, sample_rate),
            )
        )
        cursor_frames = end_frames
        if cue_number < len(segments):
            cursor_frames += pause_frames
    return tuple(cues)


def serialize_srt(cues: tuple[SRTCue, ...]) -> str:
    """Serialize a complete deterministic UTF-8-compatible SubRip document."""

    blocks: list[str] = []
    for cue in cues:
        heading = f"[Intervención {cue.intervention_number}]"
        if cue.intervention_name and cue.intervention_name.strip():
            heading += f" {cue.intervention_name.strip()}"
        blocks.append(
            "\n".join(
                (
                    str(cue.cue_number),
                    f"{format_srt_timestamp(cue.start_ms)} --> "
                    f"{format_srt_timestamp(cue.end_ms)}",
                    heading,
                    cue.speaker,
                    cue.text,
                )
            )
        )
    return "\n\n".join(blocks) + "\n"


def build_srt(project: DialogueProject, project_dir: Path | None) -> str:
    """Build one cue per intervention from the audio selected for the final dialogue."""

    try:
        segments = resolve_dialogue_audio(project, project_dir)
    except DialogueAudioUnavailableError as exc:
        raise SRTExportUnavailableError(exc.issues) from exc
    return serialize_srt(build_srt_timeline(project, segments))


def srt_export_filename(project_title: str) -> str:
    """Return a sanitized SRT download name, with a stable untitled fallback."""

    clean = project_title.strip()
    if not clean or clean == "Diálogo sin título":
        return "dialogue.srt"
    return f"{slugify(clean)}.srt"
