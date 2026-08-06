from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from dialogue_studio.audio import has_ffmpeg
from dialogue_studio.human_recordings import (
    HumanRecordingError,
    HumanRecordingLimits,
    validate_human_recording_source,
)

pytestmark = pytest.mark.skipif(not has_ffmpeg(), reason="FFmpeg no disponible")


def _convert(source: Path, destination: Path) -> Path:
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(source), str(destination)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        pytest.skip(f"FFmpeg no admite {destination.suffix}: {result.stderr}")
    return destination


@pytest.mark.parametrize("extension", (".wav", ".mp3", ".m4a"))
def test_validates_real_supported_audio_containers(
    extension: str, make_wav, tmp_path: Path
) -> None:
    wav = make_wav(tmp_path / "source.wav", duration=0.1, rate=24_000, channels=2)
    source = wav if extension == ".wav" else _convert(wav, tmp_path / f"source{extension}")

    validated = validate_human_recording_source(source, f"Mi toma{extension}")

    assert validated.size_bytes == source.stat().st_size
    assert validated.extension == extension
    assert validated.info.duration_seconds > 0
    assert validated.info.sample_rate > 0
    assert validated.info.channels > 0


def test_rejects_empty_and_undecodable_files(tmp_path: Path) -> None:
    empty = tmp_path / "empty.wav"
    empty.touch()
    with pytest.raises(HumanRecordingError, match="vacío"):
        validate_human_recording_source(empty, empty.name)

    invalid = tmp_path / "invalid.mp3"
    invalid.write_bytes(b"esto no es audio")
    with pytest.raises(HumanRecordingError, match="No se pudo leer"):
        validate_human_recording_source(invalid, invalid.name)


def test_rejects_local_size_and_duration_limits(make_wav, tmp_path: Path) -> None:
    source = make_wav(tmp_path / "source.wav", duration=0.2)
    with pytest.raises(HumanRecordingError, match="MiB"):
        validate_human_recording_source(
            source,
            source.name,
            limits=HumanRecordingLimits(max_size_bytes=10, max_duration_seconds=10),
        )
    with pytest.raises(HumanRecordingError, match="minutos"):
        validate_human_recording_source(
            source,
            source.name,
            limits=HumanRecordingLimits(
                max_size_bytes=1024 * 1024,
                max_duration_seconds=0.1,
            ),
        )


@pytest.mark.parametrize("name", ("voice.txt", "../voice.wav", "/tmp/voice.wav"))
def test_rejects_unsupported_or_unsafe_uploaded_names(
    name: str, make_wav, tmp_path: Path
) -> None:
    source = make_wav(tmp_path / "source.wav")
    with pytest.raises(HumanRecordingError):
        validate_human_recording_source(source, name)
