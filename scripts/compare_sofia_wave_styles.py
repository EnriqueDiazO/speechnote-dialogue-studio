"""Compare seven real renders from the same reviewed KittenTTS WAV."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
import wave
from array import array
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from dialogue_studio.audio import sha256_file
from dialogue_studio.models import DialogueProject
from dialogue_studio.service import resolve_dialogue_audio
from dialogue_studio.video_models import WAVE_STYLE_LABELS, WaveOverride
from dialogue_studio.video_render import build_utterance_video, probe_rendered_mp4

STYLES = (
    ("point", "puntos_animados"),
    ("line", "lineas_verticales"),
    ("p2p", "puntos_conectados"),
    ("cline", "lineas_centradas"),
    ("bars", "barras_gruesas"),
    ("bars_symmetric", "barras_simetricas"),
    ("continuous", "onda_continua"),
)
FRAMES = {"inicio": 2, "medio": 47, "final": 87}
CROP = (168, 562, 1752, 875)
PHRASE = "¿Qué significa la exposición al riesgo?"


def _run_ffmpeg(*args: str) -> bytes:
    return subprocess.check_output(["ffmpeg", "-hide_banner", "-v", "error", "-xerror", *args])


def _samples(raw: bytes) -> array:
    values = array("h")
    values.frombytes(raw)
    return values


def _measure_video(video: Path, wav: array, folder: Path) -> dict:
    probe = probe_rendered_mp4(video)
    picture, sound = probe["streams"]
    assert (picture["width"], picture["height"], picture["r_frame_rate"]) == (1920, 1080, "30/1")
    assert (sound["sample_rate"], sound["channels"]) == ("48000", 1)
    assert abs(float(probe["format"]["duration"]) - len(wav) / 48_000) <= 1 / 30
    _run_ffmpeg("-i", str(video), "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-")
    audio = _samples(_run_ffmpeg("-i", str(video), "-map", "0:a:0", "-f", "s16le", "pipe:1"))
    assert len(audio) >= len(wav)
    audio = audio[: len(wav)]
    similarity = sum(a * b for a, b in zip(wav, audio, strict=True)) / math.sqrt(
        sum(a * a for a in wav) * sum(b * b for b in audio)
    )
    assert similarity > 0.995

    folder.mkdir()
    extents = {}
    fingerprint = ""
    for phase, frame in FRAMES.items():
        image_path = folder / f"{phase}.png"
        _run_ffmpeg(
            "-n",
            "-i",
            str(video),
            "-vf",
            f"select=eq(n\\,{frame})",
            "-frames:v",
            "1",
            "-threads",
            "1",
            str(image_path),
        )
        with Image.open(image_path) as image:
            crop = image.convert("RGB").crop(CROP)
        pixels = crop.tobytes()
        ys = [
            index // crop.width
            for index, (r, g, b) in enumerate(
                zip(pixels[::3], pixels[1::3], pixels[2::3], strict=True)
            )
            if r > 140 and g > 65 and r > g * 1.25 and g > b * 1.5
        ]
        extents[phase] = max(ys) - min(ys) + 1 if ys else 0
        if phase == "medio":
            fingerprint = hashlib.sha256(crop.tobytes()).hexdigest()
    assert extents["medio"] > max(extents["inicio"], extents["final"]) + 10, extents
    return {
        "ffprobe": probe,
        "correlacion_pcm_aac": similarity,
        "altura_onda_px": extents,
        "hash_fotograma_medio": fingerprint,
    }


def _montage(directory: Path) -> None:
    canvas = Image.new("RGB", (1620, 1100), "#0B111B")
    draw = ImageDraw.Draw(canvas)
    typeface = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
    heading = ImageFont.truetype(f"{typeface}-Bold.ttf", 48)
    caption = ImageFont.truetype(f"{typeface}.ttf", 24)
    labels = ImageFont.truetype(f"{typeface}-Bold.ttf", 26)
    draw.text((55, 40), "Siete formas de ver la misma voz", fill="#F4F6FA", font=heading)
    draw.text(
        (57, 110),
        "Sofia · KittenTTS nano · mismo WAV · fotograma a 1,567 s",
        fill="#B9C7D8",
        font=caption,
    )
    for index, (style, name) in enumerate(STYLES):
        x = 426 if index == 6 else 55 + (index % 2) * 775
        y = 165 + (index // 2) * 225
        draw.rounded_rectangle((x, y, x + 735, y + 204), radius=15, fill="#131D2C")
        draw.text((x + 20, y + 17), WAVE_STYLE_LABELS[style], fill="#F4F6FA", font=labels)
        frame = directory / "fotogramas" / f"{index + 1:02d}_{name}" / "medio.png"
        with Image.open(frame) as image:
            crop = image.convert("RGB").crop(CROP)
        crop.thumbnail((700, 140), Image.Resampling.LANCZOS)
        canvas.paste(crop, (x + 18, y + 55))
    canvas.save(directory / "comparativa_sofia.png")


def compare(project_dir: Path) -> Path:
    project = DialogueProject.from_dict(json.loads((project_dir / "project.json").read_text()))
    (segment,) = resolve_dialogue_audio(project, project_dir)
    utterance = segment.utterance
    provenance = utterance.synthesis_provenance
    if not provenance or (
        provenance.model_id,
        provenance.voice_id,
        provenance.provider_id,
        utterance.text,
    ) != ("KittenML/kitten-tts-2-nano", "Sofia", "kitten", PHRASE):
        raise ValueError("Selecciona el proyecto de la pregunta grabada con KittenTTS nano y Sofia")
    digest = sha256_file(segment.path)
    modified_ns = segment.path.stat().st_mtime_ns
    assert digest == provenance.audio_sha256
    with wave.open(str(segment.path), "rb") as source:
        wav = _samples(source.readframes(source.getnframes()))
    settings = project.video_settings
    settings.width, settings.height, settings.fps = 1920, 1080, 30
    settings.aspect = "16:9"
    settings.show_subtitles = True
    settings.show_background_video = False
    settings.wave_height_percent = 28
    settings.wave_y_percent = 53
    settings.background_color = "#0B111B"
    speaker = project.speaker(utterance.speaker_id)
    speaker.visual_color = "#FFA24A"
    root = project_dir / "exports" / "visualizaciones"
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="sofia-", dir=root))
    (directory / "fotogramas").mkdir()
    results = []
    for index, (style, name) in enumerate(STYLES, start=1):
        utterance.wave_override = WaveOverride(
            style=style,
            bar_width=18,
            bar_gap=9,
            line_width=2,
            point_size=2,
        )
        target = directory / f"{index:02d}_{name}_sofia.mp4"
        video = build_utterance_video(
            project,
            project_dir,
            utterance.utterance_id,
            relative_output=target.relative_to(project_dir),
        )
        assert (
            sha256_file(segment.path) == digest and segment.path.stat().st_mtime_ns == modified_ns
        )
        report = _measure_video(video, wav, directory / "fotogramas" / f"{index:02d}_{name}")
        results.append({"estilo": style, "archivo": video.name, **report})
        print(
            f"{video.name} · {report['altura_onda_px']} · r={report['correlacion_pcm_aac']:.6f}",
            flush=True,
        )
    assert len({result["hash_fotograma_medio"] for result in results}) == len(STYLES)
    _montage(directory)
    (directory / "verificacion.json").write_text(
        json.dumps(
            {
                "sha256_wav": digest,
                "muestras_wav": len(wav),
                "fps": 30,
                "fotogramas": FRAMES,
                "texto": PHRASE,
                "voz": "Sofia",
                "resultados": results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Carpeta del proyecto local con el WAV de Sofia")
    args = parser.parse_args()
    print(compare(args.project.expanduser().resolve()))
