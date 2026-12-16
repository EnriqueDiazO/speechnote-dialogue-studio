"""Amplitude-only drawing for custom video styles and lightweight local previews."""

from __future__ import annotations

import io
import math
import subprocess
import sys
import tempfile
import wave
from array import array
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw

from .video_models import WaveOptions

ENVELOPE_HOP = 240  # 5 ms at the normalized 48 kHz sample rate.
HISTORY_SECONDS = 0.8
# Ignore tiny resampling residues for drawing during silence. The WAV stays unchanged.
VISUAL_SILENCE_PEAK = 16 / 32768


def _hop_length(sample_rate: int) -> int:
    return max(1, round(sample_rate * ENVELOPE_HOP / 48_000))


def load_amplitude_envelope(path: Path) -> tuple[list[float], list[float], int]:
    """Read absolute peaks and signed representatives from the real WAV, once."""
    with wave.open(str(path), "rb") as source:
        if (source.getnchannels(), source.getsampwidth()) != (1, 2):
            raise ValueError("La visualización necesita WAV PCM mono de 16 bits")
        sample_rate = source.getframerate()
        hop = _hop_length(sample_rate)
        envelope: list[float] = []
        signed: list[float] = []
        while True:
            raw = source.readframes(hop)
            if not raw:
                break
            samples = array("h")
            samples.frombytes(raw)
            if sys.byteorder != "little":
                samples.byteswap()
            representative = max(samples, key=abs) if samples else 0
            envelope.append(abs(representative) / 32768)
            signed.append(representative / 32768)
    return envelope, signed, sample_rate


def amplitudes_at(
    envelope: list[float],
    sample_rate: int,
    seconds: float,
    count: int,
) -> list[float]:
    """A moving history window; silence always maps to zero amplitude."""
    hop_seconds = _hop_length(sample_rate) / sample_rate
    start = seconds - HISTORY_SECONDS
    result = []
    for index in range(count):
        position = start + HISTORY_SECONDS * (index + 0.5) / count
        bucket = math.floor(position / hop_seconds)
        result.append(envelope[bucket] if 0 <= bucket < len(envelope) else 0.0)
    return result


def _scaled(value: float, options: WaveOptions) -> float:
    value = max(0.0, min(1.0, value))
    if options.amplitude_scale == "sqrt":
        value = math.sqrt(value)
    elif options.amplitude_scale == "cbrt":
        value = value ** (1 / 3)
    elif options.amplitude_scale == "log":
        value = math.log1p(9 * value) / math.log(10)
    return value * options.amplitude_percent / 100


def render_wave_frame(
    amplitudes: list[float],
    options: WaveOptions,
    width: int,
    height: int,
) -> Image.Image:
    """Draw one transparent frame from measured amplitudes, without spectral analysis."""
    options.validate()
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    rgb = tuple(int(options.color[index : index + 2], 16) for index in (1, 3, 5))
    color = (*rgb, round(255 * options.opacity / 100))
    if not any(amplitudes):
        return image
    if options.style in {"bars", "bars_symmetric"}:
        step = options.bar_width + options.bar_gap
        count = min(len(amplitudes), max(1, width // step))
        for index in range(count):
            value = _scaled(amplitudes[index * len(amplitudes) // count], options)
            if value <= 0:
                continue
            left = index * step
            right = min(width - 1, left + options.bar_width - 1)
            if options.style == "bars":
                top = max(0, round((height - 1) * (1 - value)))
                draw.rectangle((left, top, right, height - 1), fill=color)
            else:
                center = (height - 1) / 2
                extent = round((height / 2) * value)
                draw.rectangle(
                    (left, round(center - extent), right, round(center + extent)), fill=color
                )
        return image

    count = len(amplitudes)
    points = []
    upper = []
    lower = []
    for index, raw in enumerate(amplitudes):
        x = round(index * (width - 1) / max(1, count - 1))
        extent = round((height - 2) / 2 * _scaled(abs(raw), options))
        center = height // 2
        upper.append((x, center - extent))
        lower.append((x, center + extent))
        points.append((x, center - extent if raw >= 0 else center + extent))

    if options.style == "continuous":
        draw.polygon(upper + list(reversed(lower)), fill=color)
        draw.line(upper, fill=color, width=options.line_width)
        draw.line(lower, fill=color, width=options.line_width)
    elif options.style == "point":
        radius = options.point_size
        for x, y in points:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    elif options.style == "p2p":
        draw.line(points, fill=color, width=options.line_width)
    elif options.style == "cline":
        for x, y in points:
            draw.line((x, height // 2, x, y), fill=color, width=options.line_width)
    elif options.style == "line":
        for (x, top), (_, bottom) in zip(upper, lower, strict=True):
            draw.line((x, top, x, bottom), fill=color, width=options.line_width)
    return image


def render_custom_wave_clip(
    wav: Path,
    frames: int,
    fps: int,
    options: WaveOptions,
    width: int,
    height: int,
    destination: Path,
) -> Path:
    """Stream RGBA frames into FFmpeg's alpha-capable temporary QuickTime codec."""
    envelope, signed, sample_rate = load_amplitude_envelope(wav)
    if not envelope:
        raise ValueError("El WAV está vacío")
    values = signed if options.style in {"point", "p2p"} else envelope
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "qtrle",
        "-pix_fmt",
        "argb",
        str(destination),
    ]
    count = (
        max(2, width // (options.bar_width + options.bar_gap))
        if options.style.startswith("bars")
        else min(width, 160)
    )
    hops_per_second = sample_rate / _hop_length(sample_rate)
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        try:
            assert process.stdin is not None
            for frame in range(frames):
                first = int(frame * hops_per_second / fps)
                last = math.ceil((frame + 1) * hops_per_second / fps)
                amplitudes = (
                    amplitudes_at(values, sample_rate, (frame + 1) / fps, count)
                    if max(envelope[first:last], default=0.0) > VISUAL_SILENCE_PEAK
                    else [0.0] * count
                )
                image = render_wave_frame(amplitudes, options, width, height)
                process.stdin.write(image.tobytes())
            process.stdin.close()
            if process.wait(timeout=600):
                raise RuntimeError("No se pudo codificar la onda")
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            log.seek(0)
            detail = log.read().decode(errors="replace")[-600:]
            raise RuntimeError(f"FFmpeg no pudo codificar la onda: {detail or exc}") from exc
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
    return destination


def synthetic_preview_gif(options: WaveOptions, background: str) -> bytes:
    """Small animated comparison generated entirely from a known synthetic envelope."""
    preview = replace(
        options,
        width_percent=100,
        height_percent=50,
        x_percent=50,
        y_percent=0,
    )
    width, height = 480, 120
    bg = tuple(int(background[index : index + 2], 16) for index in (1, 3, 5))
    envelope = [
        0.0 if index < 20 else min(0.95, (index - 20) / 50) * (0.6 + 0.4 * math.sin(index / 9) ** 2)
        for index in range(200)
    ]
    frames = []
    for index in range(12):
        count = (
            max(2, width // (preview.bar_width + preview.bar_gap))
            if preview.style.startswith("bars")
            else 120
        )
        amplitudes = amplitudes_at(envelope, 48_000, (index + 1) / 12, count)
        if preview.style in {"point", "p2p", "cline"}:
            amplitudes = [
                value if position % 3 else -value for position, value in enumerate(amplitudes)
            ]
        image = Image.new("RGBA", (width, height), (*bg, 255))
        image.alpha_composite(render_wave_frame(amplitudes, preview, width, height))
        frames.append(image.convert("RGB"))
    output = io.BytesIO()
    frames[0].save(
        output,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=83,
        loop=0,
        optimize=True,
    )
    return output.getvalue()
