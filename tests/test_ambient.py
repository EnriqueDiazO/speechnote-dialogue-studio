from __future__ import annotations

import math
import subprocess
import wave
from array import array
from dataclasses import replace
from pathlib import Path

import pytest

from dialogue_studio.ambient import (
    AmbientTrackError,
    import_ambient_track,
    mix_ambient_with_voice,
)
from dialogue_studio.audio import has_ffmpeg, probe_audio, sha256_file
from dialogue_studio.models import DialogueProject

pytestmark = pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")


def _write_signal(
    path: Path,
    duration: float,
    signal,
    *,
    rate: int = 48_000,
) -> Path:
    samples = array(
        "h",
        (
            round(max(-1.0, min(1.0, signal(index / rate))) * 32767)
            for index in range(round(duration * rate))
        ),
    )
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(samples.tobytes())
    return path


def _tone(frequency: float, amplitude: float = 0.5):
    return lambda second: amplitude * math.sin(2 * math.pi * frequency * second)


def _read_samples(path: Path) -> array:
    with wave.open(str(path), "rb") as source:
        samples = array("h")
        samples.frombytes(source.readframes(source.getnframes()))
        return samples


def _rms(samples) -> float:
    values = list(samples)
    return math.sqrt(sum(value * value for value in values) / len(values))


def _import_signal(
    tmp_path: Path,
    *,
    voice_duration: float = 0.6,
    ambient_duration: float = 0.15,
    voice_signal=None,
    ambient_signal=None,
):
    project = DialogueProject.new()
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    voice = _write_signal(
        tmp_path / "voice.wav",
        voice_duration,
        voice_signal or (lambda _second: 0.0),
    )
    ambient = _write_signal(
        tmp_path / "ambient.wav",
        ambient_duration,
        ambient_signal or _tone(173, 0.7),
    )
    track = import_ambient_track(project, project_dir, ambient, ambient.name)
    return project_dir, voice, track


def test_import_ambient_preserves_original_and_normalizes_atomically(
    make_wav, tmp_path: Path
) -> None:
    project = DialogueProject.new()
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "library.wav", duration=0.2, rate=24_000, channels=2)
    original_bytes = source.read_bytes()

    track = import_ambient_track(project, project_dir, source, "biblioteca.wav")

    managed_original = project_dir / track.original_relative_path
    managed_normalized = project_dir / track.normalized_relative_path
    assert managed_original.read_bytes() == source.read_bytes() == original_bytes
    assert probe_audio(managed_normalized).is_master_format
    assert project.ambient_track == track
    assert track.loop_mode == "loop"
    assert track.gain_db == -24
    assert track.ducking_enabled
    assert not list(project_dir.rglob("*.partial"))


def test_invalid_ambient_does_not_replace_active_track(make_wav, tmp_path: Path) -> None:
    project = DialogueProject.new()
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "valid.wav", duration=0.1)
    active = import_ambient_track(project, project_dir, source, source.name)
    invalid = tmp_path / "invalid.mp3"
    invalid.write_bytes(b"not audio")

    with pytest.raises(AmbientTrackError):
        import_ambient_track(project, project_dir, invalid, invalid.name)

    assert project.ambient_track == active
    assert (project_dir / active.original_relative_path).is_file()
    assert (project_dir / active.normalized_relative_path).is_file()


def test_failed_normalization_rolls_back_partial_import(make_wav, tmp_path: Path) -> None:
    project = DialogueProject.new()
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "source.wav")

    def fail_normalization(*_args, **_kwargs):
        raise RuntimeError("fallo controlado")

    with pytest.raises(AmbientTrackError, match="normalizar"):
        import_ambient_track(
            project,
            project_dir,
            source,
            source.name,
            normalizer=fail_normalization,
        )

    assert project.ambient_track is None
    assert not list(project_dir.rglob("*.partial"))
    assert not [path for path in project_dir.rglob("*") if path.is_file()]


@pytest.mark.parametrize("mode", ["once", "trim"])
def test_single_pass_modes_leave_silence_after_short_background(
    mode: str, tmp_path: Path
) -> None:
    project_dir, voice, imported = _import_signal(tmp_path)
    track = replace(
        imported,
        loop_mode=mode,
        ducking_enabled=False,
        limiter_enabled=False,
        fade_in_seconds=0,
        fade_out_seconds=0,
    )

    output = tmp_path / f"{mode}.wav"
    info = mix_ambient_with_voice(voice, project_dir, track, output)
    samples = _read_samples(output)

    assert info.duration_seconds == pytest.approx(0.6, abs=1 / 48_000)
    assert _rms(samples[: 48_000 // 10]) > 100
    assert max(map(abs, samples[48_000 // 4 :])) == 0


@pytest.mark.parametrize("mode", ["once", "trim"])
def test_single_pass_modes_cut_long_background_at_voice_end(
    mode: str, tmp_path: Path
) -> None:
    project_dir, voice, imported = _import_signal(
        tmp_path,
        voice_duration=0.25,
        ambient_duration=0.8,
    )
    track = replace(
        imported,
        loop_mode=mode,
        ducking_enabled=False,
        fade_in_seconds=0,
        fade_out_seconds=0,
    )

    output = tmp_path / f"long-{mode}.wav"
    info = mix_ambient_with_voice(voice, project_dir, track, output)

    assert info.duration_seconds == pytest.approx(0.25, abs=1 / 48_000)
    assert len(_read_samples(output)) == round(0.25 * 48_000)


def test_loop_crossfades_short_background_and_preserves_voice_master(
    tmp_path: Path,
) -> None:
    duration = 0.08

    def ramp(second: float) -> float:
        return -0.8 + 1.6 * second / duration

    project_dir, voice, imported = _import_signal(
        tmp_path,
        voice_duration=0.5,
        ambient_duration=duration,
        ambient_signal=ramp,
    )
    track = replace(
        imported,
        loop_mode="loop",
        crossfade_seconds=0.01,
        ducking_enabled=False,
        limiter_enabled=False,
        fade_in_seconds=0,
        fade_out_seconds=0,
    )
    original_voice_hash = sha256_file(voice)

    output = tmp_path / "loop.wav"
    info = mix_ambient_with_voice(voice, project_dir, track, output)
    samples = _read_samples(output)
    boundary = round((duration - 0.01) * 48_000)

    assert info.duration_seconds == pytest.approx(0.5, abs=1 / 48_000)
    assert _rms(samples[-4800:]) > 100
    assert abs(samples[boundary] - samples[boundary - 1]) < 1500
    assert sha256_file(voice) == original_voice_hash


def test_loop_without_crossfade_is_finite_exact_and_uses_no_gpu(
    tmp_path: Path,
) -> None:
    project_dir, voice, imported = _import_signal(
        tmp_path,
        voice_duration=0.35,
        ambient_duration=0.08,
    )
    track = replace(
        imported,
        loop_mode="loop",
        crossfade_seconds=0,
        ducking_enabled=False,
        limiter_enabled=False,
        fade_in_seconds=0,
        fade_out_seconds=0,
    )
    commands: list[list[str]] = []

    def recording_runner(command, **kwargs):
        commands.append(command)
        return subprocess.run(command, **kwargs)

    output = tmp_path / "hard-loop.wav"
    info = mix_ambient_with_voice(
        voice,
        project_dir,
        track,
        output,
        runner=recording_runner,
    )

    assert info.duration_seconds == pytest.approx(0.35, abs=1 / 48_000)
    command_text = " ".join(commands[0]).lower()
    assert "concat=" in command_text
    assert not any(token in command_text for token in ("cuda", "gpu", "hwaccel"))


def test_gain_offset_and_fades_are_applied_to_background(tmp_path: Path) -> None:
    project_dir, voice, imported = _import_signal(
        tmp_path,
        voice_duration=0.8,
        ambient_duration=1.0,
        ambient_signal=_tone(191, 0.7),
    )
    common = {
        "loop_mode": "trim",
        "start_offset_seconds": 0.1,
        "ducking_enabled": False,
        "limiter_enabled": False,
        "fade_in_seconds": 0.1,
        "fade_out_seconds": 0.1,
    }
    quiet = replace(imported, gain_db=-24, **common)
    louder = replace(imported, gain_db=-18, **common)

    quiet_output = tmp_path / "quiet.wav"
    louder_output = tmp_path / "louder.wav"
    mix_ambient_with_voice(voice, project_dir, quiet, quiet_output)
    mix_ambient_with_voice(voice, project_dir, louder, louder_output)
    quiet_samples = _read_samples(quiet_output)
    louder_samples = _read_samples(louder_output)

    assert max(map(abs, quiet_samples[: round(0.1 * 48_000)])) == 0
    quiet_middle = _rms(quiet_samples[round(0.3 * 48_000) : round(0.5 * 48_000)])
    louder_middle = _rms(louder_samples[round(0.3 * 48_000) : round(0.5 * 48_000)])
    assert louder_middle / quiet_middle == pytest.approx(10 ** (6 / 20), rel=0.03)
    assert _rms(quiet_samples[4800:6000]) < quiet_middle
    assert _rms(quiet_samples[-1200:]) < quiet_middle


def test_ducking_reduces_background_only_while_voice_is_present(
    tmp_path: Path,
) -> None:
    def voice_signal(second: float) -> float:
        if second >= 0.5:
            return 0.0
        return 0.55 * math.sin(2 * math.pi * 440 * second)

    project_dir, voice, imported = _import_signal(
        tmp_path,
        voice_duration=1.0,
        ambient_duration=1.2,
        voice_signal=voice_signal,
        ambient_signal=_tone(113, 0.5),
    )
    common = {
        "loop_mode": "trim",
        "gain_db": -18,
        "limiter_enabled": False,
        "fade_in_seconds": 0,
        "fade_out_seconds": 0,
        "attack_ms": 1,
        "release_ms": 20,
    }
    ducked = replace(imported, ducking_enabled=True, **common)
    fixed = replace(imported, ducking_enabled=False, **common)
    ducked_output = tmp_path / "ducked.wav"
    fixed_output = tmp_path / "fixed.wav"

    mix_ambient_with_voice(voice, project_dir, ducked, ducked_output)
    mix_ambient_with_voice(voice, project_dir, fixed, fixed_output)
    voice_samples = _read_samples(voice)
    ducked_samples = _read_samples(ducked_output)
    fixed_samples = _read_samples(fixed_output)
    voiced_slice = slice(round(0.15 * 48_000), round(0.4 * 48_000))
    silent_slice = slice(round(0.65 * 48_000), round(0.9 * 48_000))
    ducked_residual = array(
        "h",
        (
            ducked_samples[index] - voice_samples[index]
            for index in range(voiced_slice.start, voiced_slice.stop)
        ),
    )
    fixed_residual = array(
        "h",
        (
            fixed_samples[index] - voice_samples[index]
            for index in range(voiced_slice.start, voiced_slice.stop)
        ),
    )

    assert _rms(ducked_residual) < _rms(fixed_residual) * 0.55
    assert _rms(ducked_samples[silent_slice]) == pytest.approx(
        _rms(fixed_samples[silent_slice]), rel=0.08
    )
    assert _rms(ducked_samples[voiced_slice]) > 5000


def test_limiter_prevents_clipping_and_preview_uses_requested_duration(
    tmp_path: Path,
) -> None:
    project_dir, voice, imported = _import_signal(
        tmp_path,
        voice_duration=0.7,
        ambient_duration=0.8,
        voice_signal=_tone(220, 0.95),
        ambient_signal=_tone(220, 0.95),
    )
    track = replace(
        imported,
        loop_mode="trim",
        gain_db=-12,
        ducking_enabled=False,
        limiter_enabled=True,
        fade_in_seconds=0,
        fade_out_seconds=0,
    )

    output = tmp_path / "preview.wav"
    info = mix_ambient_with_voice(
        voice,
        project_dir,
        track,
        output,
        preview_seconds=0.2,
    )

    assert info.duration_seconds == pytest.approx(0.2, abs=1 / 48_000)
    assert max(map(abs, _read_samples(output))) <= round(0.951 * 32767)
