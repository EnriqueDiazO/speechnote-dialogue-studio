"""Validate and import local background videos into a controlled project directory."""

from __future__ import annotations

import io
import json
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageOps

from .paths import safe_write_path

MAX_VIDEO_BYTES = 200 * 1024 * 1024
CONTAINERS = {".mp4": "mov", ".mov": "mov", ".mkv": "matroska", ".webm": "matroska"}
STILL_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}


@dataclass(frozen=True)
class VideoInfo:
    codec: str
    width: int
    height: int
    duration_seconds: float
    has_audio: bool


def is_still_background(path: Path) -> bool:
    return path.suffix.lower() in STILL_FORMATS


def _still_preview(path: Path) -> tuple[VideoInfo, bytes]:
    with Image.open(path) as image:
        if (
            image.format != STILL_FORMATS[path.suffix.lower()]
            or image.width * image.height > 20_000_000
        ):
            raise ValueError("La imagen de fondo debe ser PNG o JPEG de hasta 20 megapíxeles")
        info = VideoInfo(image.format.lower(), image.width, image.height, 0.0, False)
        poster = ImageOps.exif_transpose(image).convert("RGB")
        poster.thumbnail((480, 270))
        output = io.BytesIO()
        poster.save(output, "PNG")
        return info, output.getvalue()


def local_video_input(path: Path) -> list[str]:
    demuxer = CONTAINERS.get(path.suffix.lower())
    if demuxer is None:
        raise ValueError("Formato de video no admitido")
    return ["-protocol_whitelist", "file", "-f", demuxer]


def probe_video(path: Path) -> VideoInfo:
    if not path.is_file() or path.is_symlink():
        raise ValueError("El video no existe o es un enlace simbólico")
    if is_still_background(path):
        return _still_preview(path)[0]
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                *local_video_input(path),
                "-show_entries",
                "stream=codec_type,codec_name,width,height,duration:"
                "stream_disposition=attached_pic:format=duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("FFprobe no pudo inspeccionar el video") from exc
    if result.returncode:
        raise ValueError("FFprobe no pudo leer el video")
    try:
        data = json.loads(result.stdout)
        streams = data["streams"]
        video = next(
            item
            for item in streams
            if item["codec_type"] == "video" and not item.get("disposition", {}).get("attached_pic")
        )
        duration = float(video.get("duration") or data["format"]["duration"])
        info = VideoInfo(
            str(video["codec_name"]),
            int(video["width"]),
            int(video["height"]),
            duration,
            any(item["codec_type"] == "audio" for item in streams),
        )
    except (KeyError, StopIteration, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("El archivo no contiene un flujo de video válido") from exc
    if (
        info.width < 16
        or info.height < 16
        or not math.isfinite(info.duration_seconds)
        or info.duration_seconds <= 0
    ):
        raise ValueError("Dimensiones o duración de video no válidas")
    video_poster(path)
    return info


def video_poster(path: Path) -> bytes:
    """Decode a still preview without playing the audio of a background asset."""
    if is_still_background(path):
        return _still_preview(path)[1]
    try:
        decoded = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                *local_video_input(path),
                "-i",
                str(path),
                "-map",
                "0:V:0",
                "-frames:v",
                "1",
                "-vf",
                "scale=480:270:force_original_aspect_ratio=decrease",
                "-threads",
                "1",
                "-f",
                "image2pipe",
                "-c:v",
                "png",
                "pipe:1",
            ],
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("FFmpeg no pudo decodificar el video") from exc
    if decoded.returncode or not decoded.stdout:
        raise ValueError("No se pudo decodificar el primer fotograma del video")
    return decoded.stdout


def import_video_bytes(project_dir: Path, data: bytes, filename: str) -> tuple[str, VideoInfo]:
    if not data or len(data) > MAX_VIDEO_BYTES:
        raise ValueError("El video debe tener entre 1 byte y 200 MiB")
    suffix = Path(filename).suffix.lower()
    if suffix not in CONTAINERS and suffix not in STILL_FORMATS:
        raise ValueError("Formato de fondo no admitido")
    relative = f"video/assets/{uuid4().hex}{suffix}"
    destination = safe_write_path(project_dir, relative)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".import-", dir=destination.parent) as temp:
        candidate = Path(temp) / destination.name
        candidate.write_bytes(data)
        info = probe_video(candidate)
        os.link(candidate, destination)
    return relative, info


def resolve_video_path(project_dir: Path, relative: str | None) -> Path | None:
    if relative is None:
        return None
    path = safe_write_path(project_dir, relative)
    if not relative.startswith("video/assets/") or not path.is_file():
        raise ValueError(f"Falta el recurso visual del proyecto: {relative}")
    return path
