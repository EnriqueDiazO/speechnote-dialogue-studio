"""Create a local, clearly synthetic three-utterance dialogue video demo."""

from __future__ import annotations

import argparse
import math
import struct
import wave
from pathlib import Path

from dialogue_studio.audio import concatenate_waves
from dialogue_studio.models import DialogueProject, SpeakerProfile, Utterance
from dialogue_studio.srt_export import build_srt
from dialogue_studio.storage import atomic_write_text, deterministic_json
from dialogue_studio.video_models import WaveOverride
from dialogue_studio.video_render import build_dialogue_video


def _write_tone(
    path: Path,
    seconds: float,
    frequency: float,
    *,
    silent_start: float = 0,
    stepped_amplitude: bool = False,
) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    samples = round(seconds * 48_000)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(48_000)
        for start in range(0, samples, 48_000):
            block = min(48_000, samples - start)
            data = bytearray()
            for index in range(start, start + block):
                elapsed = index / 48_000
                if stepped_amplitude:
                    amplitude = (
                        0
                        if elapsed < 0.35
                        else 5_000
                        if elapsed < 0.9
                        else 15_000
                        if elapsed < 1.55
                        else 0
                    )
                else:
                    amplitude = 0 if elapsed < silent_start else 15_000
                data.extend(
                    struct.pack(
                        "<h",
                        int(amplitude * math.sin(2 * math.pi * frequency * elapsed)),
                    )
                )
            output.writeframes(data)


def _finish_demo(project: DialogueProject, directory: Path, wavs: list[Path]) -> Path:
    atomic_write_text(directory / "project.json", deterministic_json(project.to_dict()))
    master = directory / "exports" / "dialogue-master.wav"
    concatenate_waves(wavs, master, project.pause_ms)
    srt = build_srt(project, directory)
    atomic_write_text(directory / "exports" / "dialogue.srt", srt)
    video = build_dialogue_video(project, directory, master)
    atomic_write_text(
        directory / "README.txt",
        "Demostración local: el audio son tonos sintéticos. No contiene narración.\n"
        "El video muestra color, amplitud, nombres, subtítulos y pausas.\n",
    )
    return video


def build_demo(directory: Path) -> Path:
    if directory.exists():
        raise FileExistsError("La carpeta de demostración ya existe; elige una nueva")
    directory.mkdir(mode=0o700, parents=True)
    project = DialogueProject.new("Demostración visual sintética")
    project.description = (
        "Las tres pistas son tonos sintéticos, no voces ni narración humana. "
        "Los textos sólo prueban el subtitulado."
    )
    project.pause_ms = 300
    first, second = project.speakers
    first.name, first.visual_color = "Narrador", "#2196F3"
    second.name, second.visual_color = "Investigador", "#4CAF50"
    texts = [
        (first, "Bienvenidos a nuestro laboratorio", 330.0),
        (second, "En esta sesión exploraremos las ondas de sonido", 440.0),
        (first, "Cada participante tendrá un color diferente", 550.0),
    ]
    project.utterances = []
    wavs: list[Path] = []
    for index, (speaker, text, frequency) in enumerate(texts, start=1):
        utterance = Utterance.create(index, speaker.speaker_id, text)
        utterance.audio_source_kind = "synthetic_demo"
        utterance.status = "ready"
        utterance.audio_relative_path = f"audio/normalized/synthetic-{index:02d}.wav"
        wav = directory / utterance.audio_relative_path
        _write_tone(wav, 2.0, frequency, silent_start=0.55 if index == 1 else 0)
        utterance.duration_seconds = 2.0
        project.utterances.append(utterance)
        wavs.append(wav)
    project.video_settings.enabled = True
    project.video_settings.width = 1280
    project.video_settings.height = 720
    project.video_settings.show_names = True
    project.video_settings.show_subtitles = True
    return _finish_demo(project, directory, wavs)


def build_style_demo(directory: Path) -> Path:
    """Three speakers: blue points, green bars, orange native line."""
    if directory.exists():
        raise FileExistsError("La carpeta de demostración ya existe; elige una nueva")
    directory.mkdir(mode=0o700, parents=True)
    project = DialogueProject.new("Tres estilos de amplitud sintética")
    project.description = (
        "Tonos de amplitud escalonada, sin voz. La imagen prueba puntos, barras y líneas."
    )
    project.pause_ms = 300
    first, second = project.speakers
    third = SpeakerProfile.create("Estudiante", color_key="clay")
    project.speakers.append(third)
    first.name, first.visual_color = "Narrador", "#2196F3"
    second.name, second.visual_color = "Investigador", "#4CAF50"
    third.visual_color = "#FF9800"
    first.wave_override = WaveOverride(style="point")
    second.wave_override = WaveOverride(style="bars")
    third.wave_override = WaveOverride(style="line")
    project.video_settings.enabled = True
    project.video_settings.width = 1280
    project.video_settings.height = 720
    project.video_settings.show_subtitles = True
    project.utterances = []
    wavs: list[Path] = []
    for index, (speaker, text, frequency) in enumerate(
        [
            (first, "Puntos azules: tono sintético", 330.0),
            (second, "Barras verdes: tono sintético", 440.0),
            (third, "Línea naranja: tono sintético", 550.0),
        ],
        start=1,
    ):
        utterance = Utterance.create(index, speaker.speaker_id, text)
        utterance.audio_source_kind = "synthetic_demo"
        utterance.status = "ready"
        utterance.audio_relative_path = f"audio/normalized/synthetic-{index:02d}.wav"
        wav = directory / utterance.audio_relative_path
        _write_tone(wav, 2.0, frequency, stepped_amplitude=True)
        utterance.duration_seconds = 2.0
        project.utterances.append(utterance)
        wavs.append(wav)
    return _finish_demo(project, directory, wavs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Carpeta nueva para el ejemplo")
    parser.add_argument(
        "--styles", action="store_true", help="Tres hablantes con estilos diferentes"
    )
    args = parser.parse_args()
    builder = build_style_demo if args.styles else build_demo
    print(builder(args.output.expanduser().absolute()))
