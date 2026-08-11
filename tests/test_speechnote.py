from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import dialogue_studio.speechnote as sn

MODEL_OUTPUT = """Available STT models: 13
    es_piper_es_sharvard_medium_1 "Español (Piper Sharvard Medium Female) / es"
    es_piper_mx_claude_high "Español mexicano (Piper Claude High) / es"
"""


def completed(stdout: str = "", stderr: str = "", returncode: int = 0):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def test_model_parser_ignores_incorrect_header_and_finds_mexican_voice() -> None:
    models = sn.parse_tts_models(MODEL_OUTPUT)
    assert [model.model_id for model in models] == [
        "es_piper_es_sharvard_medium_1",
        "es_piper_mx_claude_high",
    ]
    assert "mexicano" in models[1].label


def test_list_and_active_models_use_argument_lists_without_shell() -> None:
    calls = []

    def runner(args, **kwargs):
        calls.append((args, kwargs))
        return completed(MODEL_OUTPUT)

    assert len(sn.list_tts_models(runner=runner)) == 2
    assert sn.get_active_tts_model(runner=runner).model_id == "es_piper_es_sharvard_medium_1"
    assert calls[0][0] == [
        "flatpak",
        "run",
        sn.APP_ID,
        "--print-available-models",
        "tts",
    ]
    assert all("shell" not in kwargs for _, kwargs in calls)


def test_synthesis_builds_exact_safe_command(monkeypatch, make_wav, tmp_path: Path) -> None:
    calls = []
    waited = []

    def runner(args, **kwargs):
        calls.append((args, kwargs))
        return completed()

    def wait(path, **_kwargs):
        waited.append(path)
        make_wav(path)

    monkeypatch.setattr(sn, "wait_for_wave", wait)
    output = tmp_path / "root" / "audio" / "result.wav"
    result = sn.synthesize_text(
        "voice_id", "Texto seguro", output, tmp_path / "root", runner=runner
    )
    assert calls[0][0] == [
        "flatpak",
        "run",
        sn.APP_ID,
        "--action",
        "start-reading-text",
        "--id",
        "voice_id",
        "--text",
        "Texto seguro",
        "--output-file",
        str(output),
    ]
    assert "shell" not in calls[0][1]
    assert waited == [output]
    assert result.ok is True
    assert result.output_path == output
    assert not sn.synthesis_lock_active()


def test_availability_reports_installed_version_running_and_available() -> None:
    calls = []

    def runner(args, **kwargs):
        calls.append((args, kwargs))
        if args == ["flatpak", "--version"]:
            return completed("Flatpak 1.16.1\n")
        if args == ["flatpak", "info", sn.APP_ID]:
            return completed("installed\n")
        if args == ["flatpak", "list", "--app", "--columns=application,version"]:
            return completed(f"{sn.APP_ID}\t4.8.4\n")
        if args == ["flatpak", "ps", "--columns=application"]:
            return completed(f"{sn.APP_ID}\n")
        raise AssertionError(args)

    availability = sn.get_availability(runner=runner)

    assert availability.status is sn.SpeechNoteAvailabilityStatus.AVAILABLE
    assert availability.available is True
    assert availability.installed is True
    assert availability.running is True
    assert availability.version == "4.8.4"
    assert all("shell" not in kwargs for _, kwargs in calls)


def test_availability_distinguishes_not_installed_command_failure_and_closed() -> None:
    def not_installed(args, **_kwargs):
        if args == ["flatpak", "--version"]:
            return completed("Flatpak\n")
        return completed(stderr=f"{sn.APP_ID} is not installed", returncode=1)

    def command_failed(args, **_kwargs):
        return completed(stderr="flatpak database unavailable", returncode=2)

    def closed(args, **_kwargs):
        if args == ["flatpak", "--version"]:
            return completed("Flatpak\n")
        if args == ["flatpak", "info", sn.APP_ID]:
            return completed("installed\n")
        if args == ["flatpak", "list", "--app", "--columns=application,version"]:
            return completed(f"{sn.APP_ID}\t4.8.4\n")
        if args == ["flatpak", "ps", "--columns=application"]:
            return completed("")
        raise AssertionError(args)

    missing = sn.get_availability(runner=not_installed)
    failed = sn.get_availability(runner=command_failed)
    stopped = sn.get_availability(runner=closed)

    assert missing.status is sn.SpeechNoteAvailabilityStatus.NOT_INSTALLED
    assert missing.installed is False
    assert failed.status is sn.SpeechNoteAvailabilityStatus.COMMAND_FAILED
    assert failed.exit_code == 2
    assert stopped.status is sn.SpeechNoteAvailabilityStatus.TEMPORARILY_UNAVAILABLE
    assert stopped.installed is True
    assert stopped.running is False


def test_get_version_uses_nonlocalized_flatpak_columns() -> None:
    calls = []

    def runner(args, **kwargs):
        calls.append((args, kwargs))
        return completed(f"other.App\t1.0\n{sn.APP_ID}\t4.8.4\n")

    assert sn.get_version(runner=runner) == "4.8.4"
    assert calls[0][0] == [
        "flatpak",
        "list",
        "--app",
        "--columns=application,version",
    ]
    assert "shell" not in calls[0][1]


def test_structured_synthesis_supports_spaces_and_special_characters(
    monkeypatch, make_wav, tmp_path: Path
) -> None:
    text = 'Comillas " y \' más $ ` ; & | ( )'
    calls = []

    def runner(args, **kwargs):
        calls.append((args, kwargs))
        output = Path(args[args.index("--output-file") + 1])
        make_wav(output)
        return completed(stdout="request accepted")

    monkeypatch.setattr(sn, "wait_for_wave", lambda *_args, **_kwargs: None)
    root = tmp_path / "controlled root with spaces"
    output = root / "audio with spaces" / "result file.wav"
    result = sn.synthesize(
        text,
        output,
        root,
        model_id="voice_id",
        runner=runner,
    )

    command, kwargs = calls[0]
    assert result.ok is True
    assert result.output_path == output
    assert command[command.index("--text") + 1] == text
    assert command[command.index("--output-file") + 1] == str(output)
    assert "shell" not in kwargs


@pytest.mark.parametrize(
    ("mode", "expected_code", "expected_exit", "timed_out"),
    [
        ("not-installed", sn.SpeechNoteErrorCode.NOT_INSTALLED, 1, False),
        ("failed", sn.SpeechNoteErrorCode.COMMAND_FAILED, 9, False),
        ("timeout", sn.SpeechNoteErrorCode.TIMEOUT, None, True),
    ],
)
def test_structured_synthesis_reports_command_failures_and_cleans_partial(
    mode: str,
    expected_code: sn.SpeechNoteErrorCode,
    expected_exit: int | None,
    timed_out: bool,
    tmp_path: Path,
) -> None:
    output = tmp_path / "audio" / "result.wav"

    def runner(args, **_kwargs):
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"partial")
        if mode == "timeout":
            raise subprocess.TimeoutExpired(args, 1, output="started", stderr="too slow")
        if mode == "not-installed":
            return completed(stderr=f"{sn.APP_ID} is not installed", returncode=1)
        return completed(stderr="backend failed", returncode=9)

    result = sn.synthesize(
        "Hola",
        output,
        tmp_path,
        model_id="voice",
        runner=runner,
    )

    assert result.ok is False
    assert result.output_path is None
    assert result.error_code is expected_code
    assert result.exit_code == expected_exit
    assert result.timed_out is timed_out
    assert not output.exists()


@pytest.mark.parametrize(
    ("mode", "expected_code"),
    [
        ("missing", sn.SpeechNoteErrorCode.OUTPUT_NOT_CREATED),
        ("empty", sn.SpeechNoteErrorCode.EMPTY_OUTPUT),
        ("invalid", sn.SpeechNoteErrorCode.INVALID_OUTPUT),
    ],
)
def test_structured_synthesis_rejects_missing_empty_and_invalid_output(
    mode: str,
    expected_code: sn.SpeechNoteErrorCode,
    tmp_path: Path,
) -> None:
    output = tmp_path / "audio" / "result.wav"

    def runner(_args, **_kwargs):
        if mode == "empty":
            output.touch()
        elif mode == "invalid":
            output.write_bytes(b"not a wave" * 10)
        return completed()

    result = sn.synthesize(
        "Hola",
        output,
        tmp_path,
        model_id="voice",
        runner=runner,
        output_timeout=0.001,
    )

    assert result.ok is False
    assert result.error_code is expected_code
    assert result.exit_code == 0
    assert not output.exists()


def test_external_invocation_disabled_has_instructions(tmp_path: Path) -> None:
    def runner(args, **kwargs):
        return completed(stderr="Action invocation is not enabled in settings", returncode=1)

    with pytest.raises(sn.SpeechNoteError, match="Ajustes"):
        sn.synthesize_text("voice", "Hola", tmp_path / "out.wav", tmp_path, runner=runner)
    assert not sn.synthesis_lock_active()


def test_wait_for_wave_valid_invalid_and_timeout(make_wav, tmp_path: Path) -> None:
    valid = make_wav(tmp_path / "valid.wav")
    probes = []
    sn.wait_for_wave(
        valid,
        timeout=0.1,
        stable_seconds=0,
        poll_interval=0.001,
        probe=lambda path: probes.append(path),
    )
    assert probes == [valid]
    invalid = tmp_path / "invalid.wav"
    invalid.write_bytes(b"not-wave" * 10)
    with pytest.raises(sn.SpeechNoteError, match="WAV inválido"):
        sn.wait_for_wave(invalid, timeout=0.1, stable_seconds=0, poll_interval=0.001)
    with pytest.raises(sn.SpeechNoteError, match="no creó"):
        sn.wait_for_wave(
            tmp_path / "missing.wav",
            timeout=0.005,
            stable_seconds=0,
            poll_interval=0.001,
        )


def test_synthesis_rejects_empty_text_bad_model_and_outside_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="vacío"):
        sn.synthesize_text("voice", " ", tmp_path / "out.wav", tmp_path)
    with pytest.raises(ValueError, match="voz válida"):
        sn.synthesize_text("bad model", "Hola", tmp_path / "out.wav", tmp_path)
    with pytest.raises(ValueError, match="controlada"):
        sn.synthesize_text("voice", "Hola", tmp_path / "out.wav", tmp_path / "other")


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.TimeoutExpired(["flatpak"], 1),
        RuntimeError("unexpected"),
    ],
    ids=["timeout", "unexpected"],
)
def test_command_failures_release_module_lock(failure: Exception, tmp_path: Path) -> None:
    def runner(args, **kwargs):
        raise failure

    with pytest.raises((sn.SpeechNoteError, RuntimeError)):
        sn.synthesize_text(
            "voice",
            "Hola",
            tmp_path / "output.wav",
            tmp_path,
            runner=runner,
        )
    assert not sn.synthesis_lock_active()


@pytest.mark.parametrize(
    "failure",
    [
        sn.SpeechNoteError("WAV inválido"),
        RuntimeError("ffprobe falló"),
    ],
    ids=["invalid-wav", "ffprobe"],
)
def test_output_validation_failures_release_module_lock(
    monkeypatch, failure: Exception, tmp_path: Path
) -> None:
    def fail_wait(*args, **kwargs):
        raise failure

    monkeypatch.setattr(sn, "wait_for_wave", fail_wait)

    with pytest.raises(type(failure)):
        sn.synthesize_text(
            "voice",
            "Hola",
            tmp_path / "output.wav",
            tmp_path,
            runner=lambda *args, **kwargs: completed(),
        )
    assert not sn.synthesis_lock_active()
