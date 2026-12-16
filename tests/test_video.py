from __future__ import annotations

import json
import math
import struct
import subprocess
import wave
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from dialogue_studio.audio import concatenate_waves, has_ffmpeg
from dialogue_studio.export import export_project_zip
from dialogue_studio.models import DialogueProject, Utterance
from dialogue_studio.service import resolve_dialogue_audio
from dialogue_studio.srt_export import build_srt_timeline
from dialogue_studio.video_assets import import_video_bytes, probe_video
from dialogue_studio.video_models import WAVE_STYLES, WaveOverride
from dialogue_studio.video_render import (
    VideoRenderError,
    build_dialogue_video,
    build_utterance_video,
    probe_rendered_mp4,
    probe_rendered_webm,
)
from dialogue_studio.video_timeline import build_video_timeline


def _wav(path: Path, seconds: float, *, first_silence: float = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = round(seconds * 48_000)
    samples = (
        0
        if index < round(first_silence * 48_000)
        else int(16_000 * math.sin(2 * math.pi * 330 * index / 48_000))
        for index in range(count)
    )
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(48_000)
        output.writeframes(b"".join(struct.pack("<h", value) for value in samples))
    return path


def _project(root: Path, *, three: bool = True) -> tuple[DialogueProject, Path]:
    project = DialogueProject.new("Prueba visual local")
    project.pause_ms = 200 if three else 0
    project.video_settings.width = 640
    project.video_settings.height = 360
    project.video_settings.show_subtitles = True
    project.speakers[0].name = "Azul"
    project.speakers[0].visual_color = "#2196F3"
    project.speakers[1].name = "Verde"
    project.speakers[1].visual_color = "#4CAF50"
    if three:
        project.utterances = [
            Utterance.create(1, project.speakers[0].speaker_id, "Primera intervención"),
            Utterance.create(2, project.speakers[1].speaker_id, "Segunda intervención"),
            Utterance.create(3, project.speakers[0].speaker_id, "Tercera intervención"),
        ]
    paths = []
    for index, item in enumerate(project.utterances, start=1):
        item.status = "ready"
        item.audio_relative_path = f"audio/normalized/{index}.wav"
        paths.append(
            _wav(
                root / item.audio_relative_path,
                0.8 if index == 1 else 0.6,
                first_silence=0.4 if index == 1 else 0,
            )
        )
    master = root / "exports" / "master.wav"
    concatenate_waves(paths, master, project.pause_ms)
    return project, master


def _background(path: Path, *, duration: float, with_audio: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=red:s=240x120:r=15:d={duration}",
    ]
    if with_audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=400:duration={duration}"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if with_audio:
        command += ["-c:a", "aac"]
    command += [str(path)]
    subprocess.run(command, check=True, capture_output=True)
    return path


def _frame(video: Path, seconds: float, target: Path) -> Image.Image:
    transparent = video.suffix == ".webm"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            str(seconds),
            *(["-c:v", "libvpx-vp9"] if transparent else []),
            "-i",
            str(video),
            "-frames:v",
            "1",
            str(target),
        ],
        check=True,
        capture_output=True,
    )
    return Image.open(target).convert("RGBA" if transparent else "RGB")


def _colored_pixels(
    frame: Image.Image, color: str, *, top: int = 150, bottom: int = 300
) -> list[int]:
    ys = []
    for y in range(top, bottom):
        for x in range(40, 600):
            red, green, blue, *alpha = frame.getpixel((x, y))
            if alpha and alpha[0] < 120:
                continue
            if color == "blue" and blue > 120 and blue > red * 1.3 and blue > green * 1.15:
                ys.append(y)
            if color == "green" and green > 90 and green > red * 1.35 and green > blue * 1.1:
                ys.append(y)
            if color == "orange" and red > 150 and green > 65 and green > blue * 1.5:
                ys.append(y)
    return ys


def test_visual_model_roundtrip_and_legacy_defaults() -> None:
    project = DialogueProject.new()
    project.speakers[0].visual_color = "#123ABC"
    project.speakers[0].default_video_relative_path = "video/assets/default.mp4"
    project.utterances[0].video_mode = "custom"
    project.utterances[0].video_relative_path = "video/assets/special.mp4"
    project.video_settings.wave_style = "p2p"
    loaded = DialogueProject.from_dict(project.to_dict())
    assert loaded.speakers[0].visual_color == "#123ABC"
    assert loaded.utterances[0].video_relative_path == "video/assets/special.mp4"
    assert loaded.video_settings.wave_style == "p2p"

    old = project.to_dict()
    old.pop("video_settings")
    for speaker in old["speakers"]:
        speaker.pop("visual_color", None)
        speaker.pop("default_video_relative_path", None)
    for utterance in old["utterances"]:
        utterance.pop("video_mode", None)
        utterance.pop("video_relative_path", None)
    migrated = DialogueProject.from_dict(old)
    assert migrated.video_settings.width == 1920
    assert migrated.utterances[0].video_mode == "speaker"
    assert migrated.speakers[0].visual_color == "#2196F3"


def test_video_model_rejects_unsafe_paths_and_colors() -> None:
    project = DialogueProject.new()
    project.speakers[0].default_video_relative_path = "../private.mp4"
    with pytest.raises(ValueError):
        project.validate()
    project.speakers[0].default_video_relative_path = None
    project.speakers[0].visual_color = "red"
    with pytest.raises(ValueError, match="color"):
        project.validate()


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
def test_timeline_tracks_audio_samples_pause_and_video_priority(tmp_path: Path) -> None:
    project, _ = _project(tmp_path)
    default = _background(tmp_path / "video/assets/default.mp4", duration=0.4)
    special = _background(tmp_path / "video/assets/special.mp4", duration=1.2)
    project.speakers[0].default_video_relative_path = "video/assets/default.mp4"
    project.utterances[0].video_mode = "custom"
    project.utterances[0].video_relative_path = "video/assets/special.mp4"
    project.utterances[2].video_mode = "none"
    spans = build_video_timeline(project, tmp_path)
    cues = build_srt_timeline(project, resolve_dialogue_audio(project, tmp_path))
    assert [span.kind for span in spans] == [
        "utterance",
        "pause",
        "utterance",
        "pause",
        "utterance",
    ]
    assert spans[0].background == special
    assert spans[2].background is None
    assert spans[4].background is None
    assert spans[0].end_sample == 38_400
    assert spans[1].end_sample == 48_000
    assert spans[2].start_sample == 48_000
    assert spans[0].end_frame == spans[1].start_frame
    assert spans[1].end_frame == spans[2].start_frame
    assert abs(cues[1].start_ms - spans[2].start_sample / 48) <= 1
    assert default.is_file()


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
def test_import_probe_and_missing_asset(tmp_path: Path) -> None:
    source = _background(tmp_path / "source with spaces.mp4", duration=0.2, with_audio=True)
    relative, info = import_video_bytes(tmp_path, source.read_bytes(), source.name)
    assert relative.startswith("video/assets/")
    assert info.has_audio is True
    assert probe_video(tmp_path / relative).width == 240
    with pytest.raises(ValueError):
        import_video_bytes(tmp_path, b"not a video", "false.mp4")
    project, _ = _project(tmp_path, three=False)
    project.utterances[0].video_mode = "custom"
    project.utterances[0].video_relative_path = "video/assets/missing.mp4"
    with pytest.raises(ValueError, match="Falta"):
        build_video_timeline(project, tmp_path)


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
def test_real_mp4_color_amplitude_audio_and_pause(tmp_path: Path) -> None:
    project, master = _project(tmp_path)
    project.utterances[2].wave_override = WaveOverride(color="#FF9800")
    project.utterances[2].video_background_color = "#F8F8F8"
    video = build_dialogue_video(project, tmp_path, master)
    data = probe_rendered_mp4(video)
    streams = data["streams"]
    assert [item["codec_name"] for item in streams] == ["h264", "aac"]
    assert streams[0]["pix_fmt"] == "yuv420p"
    assert len(streams) == 2
    assert abs(float(data["format"]["duration"]) - 2.4) < 0.05
    silent = _frame(video, 0.15, tmp_path / "silent.png")
    speaking = _frame(video, 0.65, tmp_path / "speaking.png")
    pause = _frame(video, 0.9, tmp_path / "pause.png")
    green = _frame(video, 1.2, tmp_path / "green.png")
    orange = _frame(video, 2.1, tmp_path / "orange.png")
    blue_silent = _colored_pixels(silent, "blue")
    blue_speaking = _colored_pixels(speaking, "blue")
    assert len(blue_speaking) > len(blue_silent) * 2 + 100
    assert not _colored_pixels(pause, "blue")
    assert not _colored_pixels(pause, "green")
    assert len(_colored_pixels(green, "green")) > 100
    assert len(_colored_pixels(green, "blue")) < 20
    for frame, color in ((speaking, "blue"), (green, "green"), (orange, "orange")):
        assert len(_colored_pixels(frame, color, top=25, bottom=80)) > 20
        assert len(_colored_pixels(frame, color)) > 100
        assert len(_colored_pixels(frame, color, top=302, bottom=350)) > 35


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
@pytest.mark.parametrize("style", WAVE_STYLES)
def test_individual_webm_wave_keeps_alpha_and_silence(tmp_path: Path, style: str) -> None:
    project, _ = _project(tmp_path, three=False)
    settings = project.video_settings
    settings.background_type = "transparent"
    settings.show_names = settings.show_subtitles = False
    settings.wave_style = style
    video = build_utterance_video(
        project, tmp_path, project.utterances[0].utterance_id, transparent=True
    )
    streams = probe_rendered_webm(video)["streams"]
    assert [item["codec_name"] for item in streams] == ["vp9", "opus"]
    assert streams[0]["nb_read_packets"] == "24"
    silent = _frame(video, 0.12, tmp_path / "silent.png")
    active = _frame(video, 0.70, tmp_path / "active.png")
    assert silent.getchannel("A").getextrema() == (0, 0)
    bounds = active.getchannel("A").getbbox()
    assert bounds is not None
    assert 190 <= bounds[1] < bounds[3] <= 300
    assert len(_colored_pixels(active, "blue")) > 100


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
def test_dialogue_webm_colored_text_and_transparent_pauses(tmp_path: Path) -> None:
    project, master = _project(tmp_path)
    # Exporting the overlay bypasses the conventional background input entirely.
    project.speakers[0].default_video_relative_path = "video/assets/missing.mp4"
    project.utterances[2].wave_override = WaveOverride(color="#FF9800")
    video = build_dialogue_video(project, tmp_path, master, transparent=True)
    streams = probe_rendered_webm(video)["streams"]
    assert streams[0]["nb_read_packets"] == "72"
    for seconds, color in ((0.65, "blue"), (1.2, "green"), (2.1, "orange")):
        frame = _frame(video, seconds, tmp_path / f"{color}.png")
        assert frame.getpixel((20, 20))[3] == 0
        assert frame.getpixel((75, 325))[3] == 0
        assert len(_colored_pixels(frame, color, top=25, bottom=80)) > 20
        assert len(_colored_pixels(frame, color, top=302, bottom=350)) > 35
    pause = _frame(video, 0.9, tmp_path / "pause.png")
    assert pause.getchannel("A").getextrema() == (0, 0)


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
def test_webm_without_audio_still_uses_wav_timeline(tmp_path: Path) -> None:
    project, master = _project(tmp_path)
    master.unlink()
    dialogue = build_dialogue_video(project, tmp_path, None, transparent=True, include_audio=False)
    utterance = build_utterance_video(
        project, tmp_path, project.utterances[0].utterance_id, transparent=True, include_audio=False
    )
    for path, frame_count in ((dialogue, "72"), (utterance, "24")):
        streams = probe_rendered_webm(path, include_audio=False)["streams"]
        assert [item["codec_name"] for item in streams] == ["vp9"]
        assert streams[0]["nb_read_packets"] == frame_count
        active = _frame(path, 0.65, tmp_path / f"{path.stem}.png")
        assert len(_colored_pixels(active, "blue")) > 100


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
@pytest.mark.parametrize("policy", ["loop", "hold"])
@pytest.mark.parametrize("fit", ["contain", "cover"])
def test_background_policies_and_video_audio_excluded(
    tmp_path: Path, policy: str, fit: str
) -> None:
    project, master = _project(tmp_path, three=False)
    source = _background(tmp_path / "video/assets/background.mp4", duration=0.2, with_audio=True)
    project.speakers[0].default_video_relative_path = "video/assets/background.mp4"
    project.video_settings.short_video = policy
    project.video_settings.video_fit = fit
    video = build_dialogue_video(project, tmp_path, master)
    streams = probe_rendered_mp4(video)["streams"]
    assert [item["codec_type"] for item in streams] == ["video", "audio"]
    assert source.is_file()


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
def test_stale_master_is_rejected_even_with_equal_duration(tmp_path: Path) -> None:
    project, master = _project(tmp_path, three=False)
    with wave.open(str(master), "rb") as source:
        params = source.getparams()
        frames = source.readframes(source.getnframes())
    with wave.open(str(master), "wb") as output:
        output.setparams(params)
        output.writeframes(b"\x00\x00" * (len(frames) // 2))
    with pytest.raises(VideoRenderError, match="no coincide"):
        build_dialogue_video(project, tmp_path, master)
    assert not list((tmp_path / "exports").glob("*.mp4"))


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
def test_individual_video_needs_only_its_wav(tmp_path: Path) -> None:
    project, master = _project(tmp_path)
    master.unlink()
    project.utterances[1].status = "stale"
    selected = project.utterances[0]
    video = build_utterance_video(project, tmp_path, selected.utterance_id)
    metadata = probe_rendered_mp4(video)
    assert [item["codec_name"] for item in metadata["streams"]] == ["h264", "aac"]
    assert metadata["streams"][0]["nb_frames"] == "24"
    assert float(metadata["streams"][1]["duration"]) == pytest.approx(0.8, abs=0.002)
    assert not master.exists()
    with pytest.raises(ValueError, match="desactualizado"):
        build_utterance_video(project, tmp_path, project.utterances[1].utterance_id)


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
def test_zip_visual_resources_are_opt_in(tmp_path: Path) -> None:
    project, master = _project(tmp_path, three=False)
    source = _background(tmp_path / "video/assets/default.mp4", duration=0.2)
    project.speakers[0].default_video_relative_path = "video/assets/default.mp4"
    excluded = tmp_path / "exports/excluded.zip"
    included = tmp_path / "exports/included.zip"
    export_project_zip(project, tmp_path, excluded, master_wav=master)
    export_project_zip(project, tmp_path, included, master_wav=master, include_video_assets=True)
    with zipfile.ZipFile(excluded) as archive:
        assert not any(name.endswith("default.mp4") for name in archive.namelist())
        manifest = json.loads(archive.read("speech-dialogue-project/manifest.json"))
        assert manifest["video_assets_included"] is False
    with zipfile.ZipFile(included) as archive:
        assert "speech-dialogue-project/video/assets/default.mp4" in archive.namelist()
        assert (
            archive.read("speech-dialogue-project/video/assets/default.mp4") == source.read_bytes()
        )
