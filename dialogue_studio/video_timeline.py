"""Convert the existing sample-accurate dialogue timeline to CFR video boundaries."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .models import DialogueProject, Utterance
from .service import (
    DialogueAudioIssue,
    ResolvedDialogueAudio,
    inspect_utterance_audio,
    resolve_dialogue_audio,
    time_dialogue_audio,
)
from .video_assets import resolve_video_path
from .video_models import WaveOptions


@dataclass(frozen=True)
class VideoSpan:
    kind: str
    start_sample: int
    end_sample: int
    start_frame: int
    end_frame: int
    audio: Path | None = None
    background: Path | None = None
    speaker_name: str = ""
    subtitle: str = ""
    color: str = "#FFFFFF"
    wave: WaveOptions | None = None
    background_color: str = "#000000"
    show_name: bool = True
    show_subtitle: bool = False

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame


def _video_frame(samples: int, sample_rate: int, fps: int) -> int:
    return (samples * fps + sample_rate // 2) // sample_rate


def _background_reference(project: DialogueProject, utterance: Utterance) -> str | None:
    if (
        project.video_settings.effective_background_type != "custom"
        or utterance.video_mode == "none"
    ):
        return None
    return (
        utterance.video_relative_path
        if utterance.video_mode == "custom"
        else project.speaker(utterance.speaker_id).default_video_relative_path
    )


def resolve_wave(project: DialogueProject, utterance: Utterance) -> WaveOptions:
    speaker = project.speaker(utterance.speaker_id)
    color = (
        speaker.visual_color
        if project.video_settings.use_speaker_colors
        else project.video_settings.wave_color
    )
    options = WaveOptions.from_settings(project.video_settings, color)
    if speaker.wave_override is not None:
        options = speaker.wave_override.apply(options)
    if utterance.wave_override is not None:
        options = utterance.wave_override.apply(options)
    options.validate()
    return options


def utterance_background_color(project: DialogueProject, utterance: Utterance) -> str:
    speaker = project.speaker(utterance.speaker_id)
    return (
        utterance.video_background_color
        or speaker.video_background_color
        or project.video_settings.background_color
    )


def _text_visibility(project: DialogueProject, utterance: Utterance) -> tuple[bool, bool]:
    settings = project.video_settings
    return (
        settings.show_names if utterance.video_show_name is None else utterance.video_show_name,
        settings.show_subtitles
        if utterance.video_show_subtitle is None
        else utterance.video_show_subtitle,
    )


def visual_version(
    project: DialogueProject, utterance: Utterance, *, transparent: bool = False
) -> str:
    """Identify the effective render configuration without consulting the TTS provider."""
    settings = project.video_settings
    show_name, show_subtitle = _text_visibility(project, utterance)
    reference = None if transparent else _background_reference(project, utterance)
    wave = resolve_wave(project, utterance)
    data = {
        "canvas": (settings.width, settings.height, settings.fps),
        "wave": asdict(wave),
        "show_wave": settings.show_wave,
        "color": None if transparent else utterance_background_color(project, utterance),
        "background": (reference, settings.video_fit, settings.short_video) if reference else None,
        "speaker_name": project.speaker(utterance.speaker_id).name if show_name else None,
        "subtitle": utterance.text if show_subtitle else None,
        "name_layout": asdict(settings.name_layout) if show_name else None,
        "subtitle_layout": asdict(settings.subtitle_layout) if show_subtitle else None,
        "subtitle_color": wave.color if show_subtitle else None,
        "text_boxes": not transparent or settings.transparent_text_boxes,
        "include_audio": not transparent or settings.include_webm_audio,
    }
    encoded = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _utterance_span(
    project: DialogueProject,
    project_dir: Path,
    segment: ResolvedDialogueAudio,
    start: int,
    end: int,
    *,
    transparent: bool,
) -> VideoSpan:
    settings = project.video_settings
    speaker = project.speaker(segment.utterance.speaker_id)
    wave = resolve_wave(project, segment.utterance)
    show_name, show_subtitle = _text_visibility(project, segment.utterance)
    return VideoSpan(
        kind="utterance",
        start_sample=start,
        end_sample=end,
        start_frame=_video_frame(start, segment.sample_rate, settings.fps),
        end_frame=_video_frame(end, segment.sample_rate, settings.fps),
        audio=segment.path,
        background=resolve_video_path(
            project_dir, None if transparent else _background_reference(project, segment.utterance)
        ),
        speaker_name=speaker.name,
        subtitle=segment.utterance.text,
        color=wave.color,
        wave=wave,
        background_color=utterance_background_color(project, segment.utterance),
        show_name=show_name,
        show_subtitle=show_subtitle,
    )


def build_utterance_span(
    project: DialogueProject,
    project_dir: Path,
    utterance_id: str,
    *,
    transparent: bool = False,
) -> VideoSpan:
    project.validate()
    utterance = next(
        (item for item in project.utterances if item.utterance_id == utterance_id), None
    )
    if utterance is None:
        raise ValueError("La intervención no existe")
    audio = inspect_utterance_audio(utterance, project_dir)
    if isinstance(audio, DialogueAudioIssue):
        raise ValueError(f"Intervención {audio.intervention_number}: {audio.reason}")
    span = _utterance_span(
        project, project_dir, audio, 0, audio.frame_count, transparent=transparent
    )
    if not span.frames:
        raise ValueError("La intervención es demasiado breve para el FPS elegido")
    return span


def build_video_timeline(
    project: DialogueProject, project_dir: Path, *, transparent: bool = False
) -> tuple[VideoSpan, ...]:
    settings = project.video_settings
    timeline = time_dialogue_audio(resolve_dialogue_audio(project, project_dir), project.pause_ms)
    result: list[VideoSpan] = []
    for span in timeline:
        visual = _utterance_span(
            project,
            project_dir,
            span.segment,
            span.start_sample,
            span.end_sample,
            transparent=transparent,
        )
        if result and visual.start_frame > result[-1].end_frame:
            result.append(
                VideoSpan(
                    "pause",
                    result[-1].end_sample,
                    visual.start_sample,
                    result[-1].end_frame,
                    visual.start_frame,
                    background_color=settings.background_color,
                )
            )
        result.append(visual)
    if any(item.frames <= 0 for item in result):
        raise ValueError("Una intervención es demasiado breve para el FPS elegido")
    return tuple(result)
