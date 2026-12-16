"""Local FFmpeg composition of dialogue visuals and the existing master WAV."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import textwrap
import wave
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from .audio import MASTER_SAMPLE_RATE, probe_wave
from .models import DialogueProject
from .paths import safe_write_path
from .video_assets import is_still_background, local_video_input, probe_video
from .video_models import TextOverlaySettings, VideoSettings
from .video_timeline import VideoSpan, build_utterance_span, build_video_timeline
from .wave_visualization import render_custom_wave_clip

Progress = Callable[[int, int, str], None]


class VideoRenderError(RuntimeError):
    """An MP4 render failed; no incomplete output is published."""


def _run(args: list[str], *, cwd: Path | None = None, timeout: int = 600) -> None:
    try:
        result = subprocess.run(
            args,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VideoRenderError(f"No se pudo ejecutar FFmpeg: {exc}") from exc
    if result.returncode:
        detail = " ".join(result.stderr.split())[-1200:]
        raise VideoRenderError(f"FFmpeg falló: {detail}")


def _check_tools(*, transparent: bool = False, include_audio: bool = True) -> None:
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        filters = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VideoRenderError("FFmpeg no está disponible") from exc
    encoders = ["libvpx-vp9"] if transparent else ["libx264"]
    if include_audio:
        encoders.append("libopus" if transparent else " aac ")
    if (
        result.returncode
        or filters.returncode
        or any(item not in result.stdout for item in encoders)
    ):
        raise VideoRenderError(f"FFmpeg necesita los codificadores {', '.join(encoders).strip()}")
    if any(
        name not in filters.stdout
        for name in ("showwaves", "overlay", "drawtext", "scale", "pad", "crop", "trim")
    ):
        raise VideoRenderError("FFmpeg no incluye todos los filtros de video necesarios")


def _even(value: int) -> int:
    return max(2, value // 2 * 2)


def _drawtext(
    label: str,
    *,
    size: int,
    accent: str,
    layout: TextOverlaySettings,
    box: bool,
    bottom_anchor: bool = False,
) -> str:
    size = round(size * layout.size_percent / 100)
    border = max(1, size // 12)
    padding = 12 if box else border + 2
    opacity = layout.opacity_percent / 100
    anchor = f"h*{layout.y_percent}/100" + ("-text_h" if bottom_anchor else "")
    x = f"max({padding},min(w-text_w-{padding},w*{layout.x_percent}/100-text_w/2))"
    y = f"max({padding},min(h-text_h-{padding},{anchor}))"
    return (
        f"drawtext=textfile={label}:font=Sans:fontcolor={accent}@{opacity}:fontsize={size}:"
        f"x='{x}':y='{y}':borderw={border}:bordercolor=black@{opacity}:"
        f"box={int(box)}:boxcolor=black@{opacity * 0.7:.3f}:boxborderw=12:expansion=none"
    )


def _render_span(
    span: VideoSpan,
    index: int,
    settings: VideoSettings,
    work: Path,
    *,
    transparent: bool = False,
) -> Path:
    width, height, fps = settings.width, settings.height, settings.fps
    background = span.background_color[1:]
    color = "black@0.0" if transparent else f"0x{background}"
    duration = span.frames / fps
    pixel_format = "yuva420p" if transparent else "yuv420p"
    extension = "webm" if transparent else "mp4"
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s={width}x{height}:r={fps}:d={duration:.9f},format=rgba",
    ]
    background_index: int | None = None
    if span.background is not None:
        probe_video(span.background)
        if is_still_background(span.background):
            command.extend(["-loop", "1", "-framerate", str(fps), "-f", "image2"])
        else:
            if settings.short_video == "loop":
                command.extend(["-stream_loop", "-1"])
            command.extend(local_video_input(span.background))
        command.extend(["-i", str(span.background)])
        background_index = 1
    wave_index = 1 if background_index is None else 2
    options = span.wave
    wave_width = wave_height = 0
    if span.audio is not None and settings.show_wave:
        assert options is not None
        wave_width = _even(width * options.width_percent // 100)
        wave_height = _even(height * options.height_percent // 100)
        if options.style in {"line", "cline"}:
            command.extend(["-i", str(span.audio)])
        else:
            clip = work / f"wave-{index:04d}.mov"
            render_custom_wave_clip(
                span.audio,
                span.frames,
                fps,
                options,
                wave_width,
                wave_height,
                clip,
            )
            command.extend(["-i", str(clip)])

    filters: list[str] = []
    if background_index is not None:
        if settings.video_fit == "contain":
            fit = (
                f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x{background}"
            )
        else:
            fit = (
                f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
            )
        if settings.short_video == "hold":
            fit += f",tpad=stop_mode=clone:stop_duration={duration:.9f}"
        filters.append(
            f"[{background_index}:V:0]{fit},fps={fps},"
            f"trim=duration={duration:.9f},setpts=PTS-STARTPTS[base]"
        )
    else:
        filters.append("[0:v]format=rgba[base]")

    current = "base"
    if span.audio is not None and settings.show_wave:
        assert options is not None
        x = max(0, min(width - wave_width, width * options.x_percent // 100 - wave_width // 2))
        y = max(0, min(height - wave_height, height * options.y_percent // 100))
        if options.style in {"line", "cline"}:
            signal_height = _even(wave_height * options.amplitude_percent // 100)
            y += (wave_height - signal_height) // 2
            thickness = options.line_width
            dilation = (
                "," + ",".join("dilation" for _ in range(thickness - 1)) if thickness > 1 else ""
            )
            filters.append(
                f"[{wave_index}:a:0]apad=pad_dur=1,showwaves=s={wave_width}x{signal_height}:"
                f"mode={options.style}:colors=0x{options.color[1:]}:"
                f"r={fps}:scale={options.amplitude_scale}:draw=full,format=rgba{dilation},"
                f"colorchannelmixer=aa={options.opacity / 100:.2f}[wave]"
            )
        else:
            filters.append(f"[{wave_index}:v:0]format=rgba[wave]")
        overlay_format = ":format=auto" if transparent else ""
        filters.append(
            f"[{current}][wave]overlay=x={x}:y={y}:shortest=0:eof_action=pass"
            f"{overlay_format}[with_wave]"
        )
        current = "with_wave"

    text_filters: list[str] = []
    accent = f"0x{span.color[1:]}"
    text_box = not transparent or settings.transparent_text_boxes
    if span.kind == "utterance" and span.show_name and settings.name_layout.opacity_percent:
        (work / "speaker.txt").write_text(span.speaker_name, encoding="utf-8")
        text_filters.append(
            _drawtext(
                "speaker.txt",
                size=max(18, height // 22),
                accent=accent,
                layout=settings.name_layout,
                box=text_box,
            )
        )
    if (
        span.kind == "utterance"
        and span.show_subtitle
        and span.subtitle.strip()
        and settings.subtitle_layout.opacity_percent
    ):
        wrap_width = max(12, max(25, width // 25) * 100 // settings.subtitle_layout.size_percent)
        caption = textwrap.fill(" ".join(span.subtitle.split()), width=wrap_width)
        if len(caption.splitlines()) > 6:
            raise VideoRenderError(
                "El subtítulo ocupa más de seis líneas; acorta la intervención "
                "o exporta el SRT sin incrustarlo"
            )
        (work / "caption.txt").write_text(caption, encoding="utf-8")
        text_filters.append(
            _drawtext(
                "caption.txt",
                size=max(16, height // 30),
                accent=accent,
                layout=settings.subtitle_layout,
                box=text_box,
                bottom_anchor=True,
            )
        )
    text_filters.append(f"format={pixel_format}")
    filters.append(f"[{current}]{','.join(text_filters)}[out]")
    destination = work / f"segment-{index:04d}.{extension}"
    encoder = (
        ["libvpx-vp9", "-b:v", "0", "-crf", "20", "-cpu-used", "4", "-auto-alt-ref", "0"]
        if transparent
        else ["libx264", "-preset", "veryfast", "-crf", "21", "-movflags", "+faststart"]
    )
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-an",
            "-r",
            str(fps),
            "-frames:v",
            str(span.frames),
            "-c:v",
            *encoder,
            "-pix_fmt",
            pixel_format,
            str(destination),
        ]
    )
    _run(command, cwd=work)
    return destination


def _probe_rendered_video(
    path: Path, *, transparent: bool, include_audio: bool | None
) -> dict[str, object]:
    label = "WebM" if transparent else "MP4"
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            *(["-count_packets"] if transparent else []),
            "-show_entries",
            "stream=codec_type,codec_name,pix_fmt,width,height,nb_frames,"
            "nb_read_packets,duration,r_frame_rate,sample_rate,channels:"
            "stream_tags=alpha_mode,DURATION:format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode:
        raise VideoRenderError(f"FFprobe no pudo validar el {label}")
    try:
        data = json.loads(result.stdout)
        streams = data["streams"]
        video = [item for item in streams if item["codec_type"] == "video"]
        audio = [item for item in streams if item["codec_type"] == "audio"]
        if len(video) != 1 or len(audio) > 1:
            raise ValueError("El número de pistas no coincide con el video exportado")
        if include_audio is not None and bool(audio) != include_audio:
            raise ValueError("La pista de audio no coincide con la opción de exportación")
        if transparent:
            tags = {key.lower(): value for key, value in video[0].get("tags", {}).items()}
            if (
                video[0]["codec_name"] != "vp9"
                or (audio and audio[0]["codec_name"] != "opus")
                or tags.get("alpha_mode") != "1"
            ):
                raise ValueError("Se necesita VP9 con alfa y Opus si se incluye audio")
        elif (
            video[0]["codec_name"] != "h264"
            or video[0]["pix_fmt"] != "yuv420p"
            or audio[0]["codec_name"] != "aac"
        ):
            raise ValueError("El MP4 no usa H.264, yuv420p y AAC")
        duration = float(data["format"]["duration"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("El video no tiene duración válida")
        return data
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise VideoRenderError(f"{label} inválido: {exc}") from exc


def probe_rendered_mp4(path: Path) -> dict[str, object]:
    return _probe_rendered_video(path, transparent=False, include_audio=True)


def probe_rendered_webm(path: Path, *, include_audio: bool | None = None) -> dict[str, object]:
    metadata = _probe_rendered_video(path, transparent=True, include_audio=include_audio)
    frame = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-c:v", "libvpx-vp9", "-i", str(path),
            "-map", "0:v:0", "-vf", "alphaextract", "-frames:v", "1", "-f", "rawvideo", "-",
        ],
        capture_output=True,
        timeout=30,
        check=False,
    )
    video = next(item for item in metadata["streams"] if item["codec_type"] == "video")
    if frame.returncode or len(frame.stdout) != video["width"] * video["height"]:
        raise VideoRenderError("No se pudo decodificar el plano alfa del WebM")
    if 0 not in frame.stdout:
        raise VideoRenderError("No se encontraron píxeles completamente transparentes")
    return metadata


def _webm_stream_duration(stream: dict[str, object]) -> float:
    try:
        if duration := stream.get("duration"):
            return float(duration)
        tags = {key.lower(): value for key, value in stream.get("tags", {}).items()}
        hour, minute, second = tags["duration"].split(":")
        return int(hour) * 3600 + int(minute) * 60 + float(second)
    except (KeyError, TypeError, ValueError) as exc:
        raise VideoRenderError("No se pudo validar la duración de una pista WebM") from exc


def _verify_master_samples(master: Path, spans: tuple[VideoSpan, ...]) -> None:
    """Reject a stale master even when its duration happens to be unchanged."""
    with wave.open(str(master), "rb") as output:
        cursor = 0
        for span in spans:
            if span.start_sample > cursor:
                gap = span.start_sample - cursor
                if output.readframes(gap) != b"\x00\x00" * gap:
                    raise VideoRenderError("El WAV maestro no coincide con las pausas actuales")
            count = span.end_sample - span.start_sample
            if span.kind == "pause":
                if output.readframes(count) != b"\x00\x00" * count:
                    raise VideoRenderError("El WAV maestro no coincide con las pausas actuales")
            else:
                assert span.audio is not None
                with wave.open(str(span.audio), "rb") as source:
                    remaining = count
                    while remaining:
                        chunk = min(remaining, 48_000)
                        if output.readframes(chunk) != source.readframes(chunk):
                            raise VideoRenderError(
                                "El WAV maestro no coincide con el audio vigente"
                            )
                        remaining -= chunk
            cursor = span.end_sample


def _mux_export(
    visual: Path,
    audio: Path | None,
    destination: Path,
    settings: VideoSettings,
    frames: int,
    audio_samples: int,
    *,
    transparent: bool,
) -> Path:
    temporary = visual
    if audio is not None:
        temporary = visual.parent / f"final{destination.suffix}"
        audio_encoder = ["libopus", "-b:a", "128k"] if transparent else ["aac", "-b:a", "192k"]
        _run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                "-i", str(visual), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", *audio_encoder, "-ar", str(MASTER_SAMPLE_RATE), "-ac", "1",
                *([] if transparent else ["-movflags", "+faststart"]), str(temporary),
            ]
        )
    metadata = (
        probe_rendered_webm(temporary, include_audio=audio is not None)
        if transparent
        else probe_rendered_mp4(temporary)
    )
    video = next(item for item in metadata["streams"] if item["codec_type"] == "video")
    if transparent:
        actual_frames = int(video["nb_read_packets"])
        video_duration = _webm_stream_duration(video)
        video_tolerance = 0.012  # WebM milliseconds and Opus pre-skip.
    else:
        actual_frames = int(video["nb_frames"])
        video_duration = float(video["duration"])
        video_tolerance = 0.001
    if (
        (video["width"], video["height"]) != (settings.width, settings.height)
        or video["r_frame_rate"] != f"{settings.fps}/1"
        or actual_frames != frames
        or abs(video_duration - frames / settings.fps) > video_tolerance
    ):
        raise VideoRenderError("Los fotogramas del video no coinciden con la línea temporal")
    if audio is not None:
        sound = next(item for item in metadata["streams"] if item["codec_type"] == "audio")
        audio_duration = _webm_stream_duration(sound) if transparent else float(sound["duration"])
        if (
            sound["sample_rate"] != str(MASTER_SAMPLE_RATE)
            or sound["channels"] != 1
            or abs(audio_duration - audio_samples / MASTER_SAMPLE_RATE) > 0.025
        ):
            raise VideoRenderError("La pista de audio no coincide con el WAV seleccionado")
    # Publish exclusively after validation. Old exports survive a collision or failed render.
    os.link(temporary, destination)
    return destination


def _join_visuals(paths: list[Path], spans: tuple[VideoSpan, ...], fps: int) -> Path:
    if len(paths) == 1:
        return paths[0]
    work = paths[0].parent
    concat_list = work / "segments.txt"
    lines = []
    for path, span in zip(paths, spans, strict=True):
        # Quantize absolute boundaries once, then subtract them to avoid drift.
        start = round(span.start_frame * 1_000_000 / fps)
        end = round(span.end_frame * 1_000_000 / fps)
        lines.extend((f"file '{path.name}'", f"duration {(end - start) / 1_000_000:.6f}"))
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    visual = work / f"visual{paths[0].suffix}"
    _run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-n",
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            str(concat_list),
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            str(visual),
        ]
    )
    return visual


def build_dialogue_video(
    project: DialogueProject,
    project_dir: Path,
    master_wav: Path | None,
    *,
    progress: Progress | None = None,
    transparent: bool = False,
    include_audio: bool = True,
) -> Path:
    """Compose the whole dialogue with the selected WAV master as its only audio."""
    if not transparent and not include_audio:
        raise ValueError("La opción sin pista de audio solo se aplica al WebM transparente")
    _check_tools(transparent=transparent, include_audio=include_audio)
    spans = build_video_timeline(project, project_dir, transparent=transparent)
    expected_samples = spans[-1].end_sample
    master = None
    if include_audio:
        if master_wav is None:
            raise VideoRenderError("Construye el WAV maestro para exportar con audio")
        master = safe_write_path(project_dir, master_wav.relative_to(project_dir))
        info = probe_wave(master)
        if not info.is_master_format or not info.frame_count:
            raise VideoRenderError("El WAV maestro no tiene el formato esperado")
        if info.frame_count != expected_samples:
            raise VideoRenderError("El WAV maestro ya no coincide con las intervenciones y pausas")
        _verify_master_samples(master, spans)
    extension = "webm" if transparent else "mp4"
    destination = safe_write_path(project_dir, f"exports/dialogue-{uuid4().hex}.{extension}")
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    settings = project.video_settings
    with tempfile.TemporaryDirectory(prefix="video-", dir=destination.parent) as temp:
        work = Path(temp)
        paths = []
        for index, span in enumerate(spans, start=1):
            if progress:
                progress(index - 1, len(spans) + 1, f"Segmento {index} de {len(spans)}")
            paths.append(_render_span(span, index, settings, work, transparent=transparent))
        visual = _join_visuals(paths, spans, settings.fps)
        if progress:
            message = "Incorporando WAV maestro" if include_audio else "Verificando transparencia"
            progress(len(spans), len(spans) + 1, message)
        _mux_export(
            visual, master, destination, settings, spans[-1].end_frame, expected_samples,
            transparent=transparent,
        )
    if progress:
        progress(len(spans) + 1, len(spans) + 1, f"{extension.upper()} validado")
    return destination


def build_utterance_video(
    project: DialogueProject,
    project_dir: Path,
    utterance_id: str,
    *,
    relative_output: Path | None = None,
    transparent: bool = False,
    include_audio: bool = True,
) -> Path:
    """Export one selected WAV with its own animated visuals and no inter-turn pause."""
    if not transparent and not include_audio:
        raise ValueError("La opción sin pista de audio solo se aplica al WebM transparente")
    _check_tools(transparent=transparent, include_audio=include_audio)
    span = build_utterance_span(project, project_dir, utterance_id, transparent=transparent)
    assert span.audio is not None
    extension = ".webm" if transparent else ".mp4"
    relative = relative_output or Path(f"exports/intervencion-{uuid4().hex}{extension}")
    if len(relative.parts) < 2 or relative.parts[0] != "exports" or relative.suffix != extension:
        raise ValueError(f"El video individual {extension} debe guardarse en exports/")
    destination = safe_write_path(project_dir, relative)
    if destination.exists():
        raise FileExistsError("Ya existe un video con ese nombre")
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="video-", dir=destination.parent) as temp:
        visual = _render_span(span, 1, project.video_settings, Path(temp), transparent=transparent)
        return _mux_export(
            visual,
            span.audio if include_audio else None,
            destination,
            project.video_settings,
            span.frames,
            span.end_sample,
            transparent=transparent,
        )


def render_utterance_preview(
    project: DialogueProject,
    project_dir: Path,
    utterance_id: str,
    *,
    transparent: bool = False,
) -> bytes:
    """Render a short silent visual excerpt from the same WAV and effective settings."""
    _check_tools(transparent=transparent, include_audio=False)
    span = build_utterance_span(project, project_dir, utterance_id, transparent=transparent)
    settings = project.video_settings
    width, height = (640, 360) if settings.aspect == "16:9" else (360, 640)
    preview = replace(settings, width=width, height=height)
    span = replace(span, end_frame=min(span.end_frame, 3 * settings.fps))
    with tempfile.TemporaryDirectory(prefix="preview-") as temp:
        return _render_span(span, 1, preview, Path(temp), transparent=transparent).read_bytes()
