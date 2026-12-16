from __future__ import annotations

import hashlib
import io
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from dialogue_studio.audio import has_ffmpeg
from dialogue_studio.models import DialogueProject
from dialogue_studio.video_models import WAVE_STYLES, WaveOptions, WaveOverride
from dialogue_studio.video_render import build_dialogue_video, probe_rendered_mp4
from dialogue_studio.video_timeline import build_video_timeline
from dialogue_studio.wave_visualization import synthetic_preview_gif
from tests.test_video import _frame, _project


def test_style_model_and_priority_roundtrip(tmp_path: Path) -> None:
    project, _ = _project(tmp_path)
    project.video_settings.wave_style = "cline"
    project.speakers[0].wave_override = WaveOverride(
        style="bars",
        width_percent=60,
        x_percent=90,
    )
    project.utterances[0].wave_override = WaveOverride(style="point")
    loaded = DialogueProject.from_dict(project.to_dict())
    spans = build_video_timeline(loaded, tmp_path)
    assert spans[0].wave is not None and spans[0].wave.style == "point"
    assert spans[0].wave.width_percent == 60
    assert spans[0].wave.x_percent == 90
    assert spans[4].wave is not None and spans[4].wave.style == "bars"
    assert spans[2].wave is not None and spans[2].wave.style == "cline"


def test_preview_uses_local_synthetic_amplitude() -> None:
    options = WaveOptions.from_settings(DialogueProject.new().video_settings, "#2196F3")
    results = {}
    for style in WAVE_STYLES:
        preview = synthetic_preview_gif(WaveOverride(style=style).apply(options), "#000000")
        assert preview.startswith(b"GIF")
        image = Image.open(io.BytesIO(preview))
        assert image.n_frames > 1
        results[style] = hashlib.sha256(preview).hexdigest()
    assert len(set(results.values())) == len(WAVE_STYLES)


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
def test_local_ffmpeg_native_modes_are_real() -> None:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-h", "filter=showwaves"],
        capture_output=True,
        text=True,
        check=True,
    )
    for mode in ("point", "line", "p2p", "cline"):
        assert f"     {mode} " in result.stdout


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
def test_seven_styles_export_distinct_real_amplitudes(tmp_path: Path) -> None:
    project, master = _project(tmp_path, three=False)
    project.video_settings.show_names = False
    project.video_settings.show_subtitles = False
    styles = {}
    for style in WAVE_STYLES:
        project.video_settings.wave_style = style
        video = build_dialogue_video(project, tmp_path, master)
        assert [item["codec_name"] for item in probe_rendered_mp4(video)["streams"]] == [
            "h264",
            "aac",
        ]
        silent = _frame(video, 0.12, tmp_path / f"{style}-silent.png")
        active = _frame(video, 0.65, tmp_path / f"{style}-active.png")

        def colored_y(image: Image.Image) -> list[int]:
            return [
                y
                for y in range(180, 290)
                for x in range(60, 580)
                if (lambda r, g, b: b > 100 and b > r * 1.3 and b > g * 1.15)(
                    *image.getpixel((x, y))
                )
            ]

        quiet_y, loud_y = colored_y(silent), colored_y(active)
        assert loud_y, style
        quiet_height = max(quiet_y) - min(quiet_y) if quiet_y else 0
        loud_height = max(loud_y) - min(loud_y)
        assert loud_height > quiet_height + 15, (style, quiet_height, loud_height)
        crop = active.crop((60, 180, 580, 290))
        styles[style] = hashlib.sha256(crop.tobytes()).hexdigest()
    assert len(set(styles.values())) == len(WAVE_STYLES)


@pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")
def test_vertical_custom_wave_stays_inside_canvas(tmp_path: Path) -> None:
    project, master = _project(tmp_path, three=False)
    settings = project.video_settings
    settings.aspect = "9:16"
    settings.width, settings.height = 360, 640
    settings.wave_style = "bars_symmetric"
    settings.wave_width_percent = 100
    settings.wave_height_percent = 50
    settings.wave_x_percent = 100
    settings.wave_y_percent = 100
    video = build_dialogue_video(project, tmp_path, master)
    data = probe_rendered_mp4(video)
    assert (data["streams"][0]["width"], data["streams"][0]["height"]) == (360, 640)
