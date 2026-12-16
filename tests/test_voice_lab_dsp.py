import io

import pytest

pytest.importorskip("parselmouth")
pytest.importorskip("pedalboard")
pytest.importorskip("pyloudnorm")

import numpy as np
import soundfile as sf

from dialogue_studio.voice_lab.acoustics import FS, analyze, loudness, match, peak, read_audio, wav
from dialogue_studio.voice_lab.dsp import process, render
from dialogue_studio.voice_lab.settings import Effects


def tone(freq=180):
    return 0.25 * np.sin(np.arange(FS) * 2 * np.pi * freq / FS)


def test_calibrated_pitch_and_duration():
    x = tone()
    assert analyze(x).metrics["f0_p50_hz"] == pytest.approx(180, abs=1)
    y = process(x, Effects(pitch=2.0, tempo=1.2, formants=0.98))
    assert len(y) == pytest.approx(len(x) / 1.2, abs=4)
    assert analyze(y).metrics["f0_p50_hz"] == pytest.approx(180 * 2 ** (2 / 12), abs=2)
    rising = analyze(process(x, Effects(ending=3.0)))
    assert rising.pitch[-6] > rising.pitch[10] * 1.12
    assert rising.formants.shape == (3, len(rising.seconds))
    assert rising.spectrum.shape[1] == len(rising.seconds)


def test_gain_matching_short_silent_and_clipping():
    a = tone()[:6000]
    b = a * 0.03
    b[3000] = 0.95
    x, y = match(a, b)
    assert len(x) == len(y) == 6000
    assert abs(loudness(x) - loudness(y)) < 0.02
    assert max(peak(x), peak(y)) <= 0.881
    zero = np.zeros(FS)
    assert analyze(zero).metrics["f0_p50_hz"] is None
    with pytest.raises(ValueError, match="silencio"):
        match(zero, a)
    with pytest.raises(ValueError, match="F₀"):
        process(zero, Effects(pitch=1))


def test_chain_cache_and_repair(tmp_path):
    x = tone()
    original = x.copy()
    fx = Effects(
        room=0.24,
        high=2,
        presence=1,
        low=-1,
        deess=0.6,
        ratio=2,
        copy_gain=0.2,
        copy_pitch=-2,
        normalize=True,
        emphasis=2,
    )
    p = render(tmp_path, x, fx, breath=x[:6000])
    output = read_audio(p)
    assert np.array_equal(x, original)
    assert len(output) > len(x) + 6000
    assert loudness(output) == pytest.approx(-19, abs=0.02)
    assert peak(output) <= 0.891
    t = p.stat().st_mtime_ns
    assert render(tmp_path, x, fx, breath=x[:6000]).stat().st_mtime_ns == t
    assert render(tmp_path, x, fx) != p
    p.write_bytes(b"broken")
    assert read_audio(render(tmp_path, x, fx, breath=x[:6000])).size == len(output)
    with pytest.raises(ValueError):
        Effects(tempo=float("nan"))
    with pytest.raises(ValueError):
        Effects(formants=-1)


def test_downmix_transfer_and_input_limits():
    buf = io.BytesIO()
    x = tone()
    sf.write(buf, np.column_stack((x, x))[::2], FS // 2, format="WAV")
    assert len(read_audio(buf.getvalue())) == len(x)
    t = np.arange(FS) / FS
    guide = np.sin(2 * np.pi * (180 * t + 50 * t * t))
    moved = analyze(process(x, Effects(), reference=guide))
    assert moved.pitch[90] > moved.pitch[10] + 20
    with pytest.raises(ValueError):
        process(x, Effects(), breath=x[:100])
    assert np.max(abs(read_audio(wav(x)) - x)) < 0.00004


def test_processed_video_decoded_audio_and_subtitles(tmp_path):
    import subprocess

    from dialogue_studio.audio import has_ffmpeg, sha256_file
    from dialogue_studio.service import build_master
    from dialogue_studio.srt_export import build_srt
    from dialogue_studio.video_render import build_dialogue_video
    from dialogue_studio.voice_lab.takes import select_take
    from tests.test_video import _project

    if not has_ffmpeg():
        pytest.skip("FFmpeg no disponible")
    project, _ = _project(tmp_path)
    u = project.utterances[0]
    dry = tmp_path / u.audio_relative_path
    output = render(tmp_path / "cache", read_audio(dry), Effects(tempo=0.8, pitch=1))
    select_take(project, tmp_path, u, output, sha256_file(dry), {"tempo": 0.8})
    u.pause_after_ms = 350
    wav, info = build_master(project, tmp_path)
    assert info.duration_seconds == pytest.approx(2.75, abs=0.001)
    assert "00:00:01,350" in build_srt(project, tmp_path)
    video = build_dialogue_video(project, tmp_path, wav)
    data = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            "48000",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
        timeout=30,
    )
    decoded = np.frombuffer(data.stdout, "<f4")
    expected = read_audio(wav)
    assert abs(len(decoded) - len(expected)) <= 1024
    n = min(len(decoded), len(expected))
    assert np.corrcoef(decoded[:n], expected[:n])[0, 1] > 0.98
