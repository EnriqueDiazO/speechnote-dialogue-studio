"""Safe adapter for Speech Note's Flatpak command-line interface."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from .synthesis import SynthesisBusyError

APP_ID = "net.mkiol.SpeechNote"
MODEL_PATTERN = re.compile(r'^\s*([\w.-]+)\s+"([^"]+)"\s*$')
DEFAULT_COMMAND_TIMEOUT = 30.0
DEFAULT_OUTPUT_TIMEOUT = 300.0
_LOG = logging.getLogger(__name__)


class SpeechNoteAvailabilityStatus(str, Enum):
    AVAILABLE = "available"
    NOT_INSTALLED = "not_installed"
    COMMAND_FAILED = "command_failed"
    BUSY = "busy"
    TEMPORARILY_UNAVAILABLE = "temporarily_unavailable"


class SpeechNoteErrorCode(str, Enum):
    NOT_INSTALLED = "speech_note_not_installed"
    COMMAND_FAILED = "speech_note_failed"
    EXTERNAL_ACTIONS_DISABLED = "external_actions_disabled"
    TEMPORARILY_UNAVAILABLE = "temporarily_unavailable"
    MODEL_UNAVAILABLE = "model_unavailable"
    PERMISSION_DENIED = "permission_denied"
    TIMEOUT = "timeout"
    BUSY = "busy"
    OUTPUT_NOT_CREATED = "output_not_created"
    EMPTY_OUTPUT = "empty_output"
    INVALID_OUTPUT = "invalid_output"


class SpeechNoteError(RuntimeError):
    """A user-actionable Speech Note error."""

    def __init__(
        self,
        message: str,
        *,
        code: SpeechNoteErrorCode = SpeechNoteErrorCode.COMMAND_FAILED,
        exit_code: int | None = None,
        stdout: str = "",
        stderr: str = "",
        timed_out: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr
        self.timed_out = timed_out


@dataclass(frozen=True)
class TTSModel:
    model_id: str
    label: str


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class SpeechNoteAvailability:
    status: SpeechNoteAvailabilityStatus
    flatpak_available: bool
    installed: bool
    running: bool
    version: str | None = None
    message: str | None = None
    exit_code: int | None = None

    @property
    def available(self) -> bool:
        return self.status is SpeechNoteAvailabilityStatus.AVAILABLE


@dataclass(frozen=True)
class SpeechNoteSynthesisResult:
    ok: bool
    output_path: Path | None
    error_code: SpeechNoteErrorCode | None = None
    message: str | None = None
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


class SpeechNoteSynthesisError(SpeechNoteError):
    """Raised by the compatibility adapter for a structured synthesis failure."""

    def __init__(self, result: SpeechNoteSynthesisResult) -> None:
        if result.ok or result.error_code is None:
            raise ValueError("El resultado no representa un fallo de Speech Note")
        self.result = result
        super().__init__(
            result.message or "Speech Note no pudo sintetizar el audio",
            code=result.error_code,
            exit_code=result.exit_code,
            stdout=result.stdout,
            stderr=result.stderr,
            timed_out=result.timed_out,
        )


Runner = Callable[..., subprocess.CompletedProcess[str]]
_SYNTHESIS_LOCK = threading.Lock()


def synthesis_lock_active() -> bool:
    return _SYNTHESIS_LOCK.locked()


def _run(
    arguments: Sequence[str],
    *,
    timeout: float = DEFAULT_COMMAND_TIMEOUT,
    runner: Runner = subprocess.run,
) -> CommandResult:
    try:
        result = runner(
            list(arguments),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SpeechNoteError(
            "Flatpak no está instalado",
            code=SpeechNoteErrorCode.NOT_INSTALLED,
        ) from exc
    except subprocess.TimeoutExpired as exc:
        stdout = _captured_text(exc.stdout)
        stderr = _captured_text(exc.stderr)
        raise SpeechNoteError(
            "Speech Note no respondió antes del timeout",
            code=SpeechNoteErrorCode.TIMEOUT,
            stdout=stdout,
            stderr=stderr,
            timed_out=True,
        ) from exc
    except OSError as exc:
        raise SpeechNoteError(
            f"No se pudo ejecutar Speech Note: {exc}",
            code=SpeechNoteErrorCode.COMMAND_FAILED,
        ) from exc
    return CommandResult(result.returncode, result.stdout or "", result.stderr or "")


def _captured_text(value: str | bytes | None) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def _flatpak_command(*arguments: str) -> list[str]:
    return ["flatpak", "run", APP_ID, *arguments]


def check_flatpak(*, runner: Runner = subprocess.run) -> bool:
    if runner is subprocess.run and shutil.which("flatpak") is None:
        return False
    try:
        return _run(["flatpak", "--version"], timeout=5, runner=runner).returncode == 0
    except SpeechNoteError:
        return False


def check_speechnote_installed(*, runner: Runner = subprocess.run) -> bool:
    if not check_flatpak(runner=runner):
        return False
    return _run(["flatpak", "info", APP_ID], timeout=10, runner=runner).returncode == 0


def check_speechnote_open(*, runner: Runner = subprocess.run) -> bool:
    result = _run(["flatpak", "ps", "--columns=application"], timeout=5, runner=runner)
    return result.returncode == 0 and APP_ID in result.stdout.split()


def get_version(*, runner: Runner = subprocess.run) -> str | None:
    """Return the installed app version without parsing localized ``flatpak info`` labels."""

    result = _run(
        ["flatpak", "list", "--app", "--columns=application,version"],
        timeout=10,
        runner=runner,
    )
    if result.returncode != 0:
        raise _friendly_error(result.stderr or result.stdout, exit_code=result.returncode)
    for line in result.stdout.splitlines():
        application, separator, version = line.partition("\t")
        if application.strip() == APP_ID:
            return version.strip() if separator and version.strip() else None
    return None


def get_availability(*, runner: Runner = subprocess.run) -> SpeechNoteAvailability:
    """Inspect installation/runtime health without making project editing depend on it."""

    if runner is subprocess.run and shutil.which("flatpak") is None:
        return SpeechNoteAvailability(
            SpeechNoteAvailabilityStatus.NOT_INSTALLED,
            flatpak_available=False,
            installed=False,
            running=False,
            message="Flatpak no está instalado",
        )
    try:
        flatpak = _run(["flatpak", "--version"], timeout=5, runner=runner)
    except SpeechNoteError as exc:
        status = (
            SpeechNoteAvailabilityStatus.NOT_INSTALLED
            if exc.code is SpeechNoteErrorCode.NOT_INSTALLED
            else SpeechNoteAvailabilityStatus.COMMAND_FAILED
        )
        return SpeechNoteAvailability(
            status,
            flatpak_available=False,
            installed=False,
            running=False,
            message=str(exc),
            exit_code=exc.exit_code,
        )
    if flatpak.returncode != 0:
        return SpeechNoteAvailability(
            SpeechNoteAvailabilityStatus.COMMAND_FAILED,
            flatpak_available=False,
            installed=False,
            running=False,
            message="Flatpak no respondió correctamente",
            exit_code=flatpak.returncode,
        )

    try:
        installed = _run(["flatpak", "info", APP_ID], timeout=10, runner=runner)
    except SpeechNoteError as exc:
        return SpeechNoteAvailability(
            SpeechNoteAvailabilityStatus.COMMAND_FAILED,
            flatpak_available=True,
            installed=False,
            running=False,
            message=str(exc),
            exit_code=exc.exit_code,
        )
    if installed.returncode != 0:
        error = _friendly_error(
            installed.stderr or installed.stdout,
            exit_code=installed.returncode,
        )
        not_installed = error.code is SpeechNoteErrorCode.NOT_INSTALLED
        return SpeechNoteAvailability(
            SpeechNoteAvailabilityStatus.NOT_INSTALLED
            if not_installed
            else SpeechNoteAvailabilityStatus.COMMAND_FAILED,
            flatpak_available=True,
            installed=False,
            running=False,
            message=str(error),
            exit_code=installed.returncode,
        )

    try:
        version = get_version(runner=runner)
        processes = _run(
            ["flatpak", "ps", "--columns=application"],
            timeout=5,
            runner=runner,
        )
    except SpeechNoteError as exc:
        return SpeechNoteAvailability(
            SpeechNoteAvailabilityStatus.COMMAND_FAILED,
            flatpak_available=True,
            installed=True,
            running=False,
            message=str(exc),
            exit_code=exc.exit_code,
        )
    if processes.returncode != 0:
        return SpeechNoteAvailability(
            SpeechNoteAvailabilityStatus.COMMAND_FAILED,
            flatpak_available=True,
            installed=True,
            running=False,
            version=version,
            message="No se pudo consultar el estado de Speech Note",
            exit_code=processes.returncode,
        )
    running = APP_ID in processes.stdout.split()
    if not running:
        return SpeechNoteAvailability(
            SpeechNoteAvailabilityStatus.TEMPORARILY_UNAVAILABLE,
            flatpak_available=True,
            installed=True,
            running=False,
            version=version,
            message="Speech Note no está abierto",
        )
    if synthesis_lock_active():
        return SpeechNoteAvailability(
            SpeechNoteAvailabilityStatus.BUSY,
            flatpak_available=True,
            installed=True,
            running=True,
            version=version,
            message="Speech Note está sintetizando otra intervención",
        )
    return SpeechNoteAvailability(
        SpeechNoteAvailabilityStatus.AVAILABLE,
        flatpak_available=True,
        installed=True,
        running=True,
        version=version,
    )


def is_available(*, runner: Runner = subprocess.run) -> bool:
    return get_availability(runner=runner).available


def parse_tts_models(output: str) -> list[TTSModel]:
    models: list[TTSModel] = []
    for line in output.splitlines():
        match = MODEL_PATTERN.match(line)
        if match:
            models.append(TTSModel(match.group(1), match.group(2)))
    return models


def list_tts_models(*, runner: Runner = subprocess.run) -> list[TTSModel]:
    result = _run(
        _flatpak_command("--print-available-models", "tts"),
        timeout=30,
        runner=runner,
    )
    if result.returncode != 0:
        raise _friendly_error(result.stderr or result.stdout)
    return parse_tts_models(result.stdout)


def get_active_tts_model(*, runner: Runner = subprocess.run) -> TTSModel | None:
    result = _run(_flatpak_command("--print-active-model", "tts"), runner=runner)
    if result.returncode != 0:
        raise _friendly_error(result.stderr or result.stdout)
    models = parse_tts_models(result.stdout)
    return models[0] if models else None


def set_tts_model(model_id: str, *, runner: Runner = subprocess.run) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", model_id):
        raise ValueError("Identificador de voz no válido")
    result = _run(
        _flatpak_command("--action", "set-tts-model", "--id", model_id),
        runner=runner,
    )
    if result.returncode != 0:
        raise _friendly_error(result.stderr or result.stdout)


def _friendly_error(details: str, *, exit_code: int | None = None) -> SpeechNoteError:
    clean = " ".join(details.strip().split())
    lowered = clean.lower()
    if "action invocation is not enabled" in lowered:
        return SpeechNoteError(
            "La invocación externa está deshabilitada. En Speech Note abre Ajustes → "
            "Permitir aplicaciones externas para invocar acciones.",
            code=SpeechNoteErrorCode.EXTERNAL_ACTIONS_DISABLED,
            exit_code=exit_code,
            stderr=details,
        )
    unavailable_markers = ("not installed", "is not installed", "no está instalado")
    if "model" in lowered and (
        "download" in lowered
        or "descarg" in lowered
        or any(marker in lowered for marker in unavailable_markers)
    ):
        return SpeechNoteError(
            "El modelo de voz no está descargado",
            code=SpeechNoteErrorCode.MODEL_UNAVAILABLE,
            exit_code=exit_code,
            stderr=details,
        )
    if any(marker in lowered for marker in unavailable_markers):
        return SpeechNoteError(
            "Speech Note no está instalado",
            code=SpeechNoteErrorCode.NOT_INSTALLED,
            exit_code=exit_code,
            stderr=details,
        )
    if any(
        marker in lowered
        for marker in ("not running", "no se está ejecutando", "connection", "conexión", "dbus")
    ):
        return SpeechNoteError(
            "Speech Note no está abierto o su sesión gráfica no responde",
            code=SpeechNoteErrorCode.TEMPORARILY_UNAVAILABLE,
            exit_code=exit_code,
            stderr=details,
        )
    if "model" in lowered and ("not found" in lowered or "unknown" in lowered):
        return SpeechNoteError(
            "El modelo de voz no está disponible",
            code=SpeechNoteErrorCode.MODEL_UNAVAILABLE,
            exit_code=exit_code,
            stderr=details,
        )
    if any(
        marker in lowered
        for marker in ("permission", "permiso", "denied", "denegado")
    ):
        return SpeechNoteError(
            "Flatpak no tiene acceso a la ruta de salida",
            code=SpeechNoteErrorCode.PERMISSION_DENIED,
            exit_code=exit_code,
            stderr=details,
        )
    return SpeechNoteError(
        f"Speech Note devolvió un error: {clean or 'sin detalles'}",
        code=SpeechNoteErrorCode.COMMAND_FAILED,
        exit_code=exit_code,
        stderr=details,
    )


def _assert_controlled_output(output_path: Path, controlled_root: Path) -> None:
    lexical_root = controlled_root.absolute()
    lexical_output = output_path.absolute()
    if lexical_root != lexical_output and lexical_root not in lexical_output.parents:
        raise ValueError("La salida debe estar dentro de la carpeta controlada")
    cursor = lexical_output
    while cursor != lexical_root:
        if cursor.is_symlink():
            raise ValueError("No se permiten enlaces simbólicos como destino")
        cursor = cursor.parent
    root = controlled_root.resolve()
    output = output_path.resolve(strict=False)
    if root != output and root not in output.parents:
        raise ValueError("La salida debe estar dentro de la carpeta controlada")


def _wave_header_is_valid(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            header = handle.read(12)
    except OSError:
        return False
    return len(header) == 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"


def wait_for_wave(
    path: Path,
    *,
    timeout: float = 300,
    stable_seconds: float = 1.5,
    poll_interval: float = 0.25,
    probe: Callable[[Path], object] | None = None,
) -> None:
    started = time.monotonic()
    stable_since: float | None = None
    last_size = -1
    while time.monotonic() - started < timeout:
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            size = -1
        now = time.monotonic()
        if size > 44:
            if size == last_size:
                stable_since = stable_since or now
                if now - stable_since >= stable_seconds:
                    if not _wave_header_is_valid(path):
                        raise SpeechNoteError(
                            "Speech Note produjo un archivo WAV inválido",
                            code=SpeechNoteErrorCode.INVALID_OUTPUT,
                        )
                    if probe is not None:
                        try:
                            probe(path)
                        except (OSError, RuntimeError, ValueError) as exc:
                            raise SpeechNoteError(
                                "ffprobe rechazó el archivo WAV generado",
                                code=SpeechNoteErrorCode.INVALID_OUTPUT,
                            ) from exc
                    return
            else:
                stable_since = now
        else:
            stable_since = None
        last_size = size
        time.sleep(poll_interval)
    if not path.exists():
        raise SpeechNoteError(
            "Speech Note no creó el archivo de salida antes del timeout",
            code=SpeechNoteErrorCode.OUTPUT_NOT_CREATED,
            timed_out=True,
        )
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise SpeechNoteError(
            "No se pudo inspeccionar la salida de Speech Note",
            code=SpeechNoteErrorCode.INVALID_OUTPUT,
        ) from exc
    if size == 0:
        raise SpeechNoteError(
            "Speech Note produjo un archivo vacío",
            code=SpeechNoteErrorCode.EMPTY_OUTPUT,
        )
    if size <= 44:
        raise SpeechNoteError(
            "Speech Note produjo un archivo de audio incompleto",
            code=SpeechNoteErrorCode.INVALID_OUTPUT,
        )
    if not _wave_header_is_valid(path):
        raise SpeechNoteError(
            "Speech Note produjo un archivo WAV inválido",
            code=SpeechNoteErrorCode.INVALID_OUTPUT,
        )
    raise SpeechNoteError(
        "Timeout esperando que Speech Note terminara el archivo WAV",
        code=SpeechNoteErrorCode.TIMEOUT,
        timed_out=True,
    )


def _clean_diagnostic(value: str, limit: int = 800) -> str:
    return " ".join(value.strip().split())[-limit:]


def _synthesis_failure(
    output_path: Path,
    error: SpeechNoteError,
) -> SpeechNoteSynthesisResult:
    try:
        output_path.unlink(missing_ok=True)
    except OSError:
        _LOG.warning(
            "provider=speechnote operation=cleanup output_path=%s cleanup_failed=true",
            output_path,
        )
    _LOG.error(
        "provider=speechnote operation=synthesize exit_code=%s timeout=%s "
        "output_path=%s error_code=%s message=%s stderr=%s",
        error.exit_code,
        error.timed_out,
        output_path,
        error.code.value,
        _clean_diagnostic(str(error)),
        _clean_diagnostic(error.stderr),
    )
    return SpeechNoteSynthesisResult(
        ok=False,
        output_path=None,
        error_code=error.code,
        message=str(error),
        exit_code=error.exit_code,
        stdout=error.stdout,
        stderr=error.stderr,
        timed_out=error.timed_out,
    )


def synthesize(
    text: str,
    output_path: Path,
    controlled_root: Path,
    *,
    model_id: str,
    command_timeout: float = DEFAULT_COMMAND_TIMEOUT,
    output_timeout: float = DEFAULT_OUTPUT_TIMEOUT,
    runner: Runner = subprocess.run,
    probe: Callable[[Path], object] | None = None,
) -> SpeechNoteSynthesisResult:
    """Generate and validate one WAV through Speech Note's external Flatpak process."""

    if not text.strip():
        raise ValueError("No se puede sintetizar texto vacío")
    if not model_id.strip() or not re.fullmatch(r"[A-Za-z0-9_.-]+", model_id):
        raise ValueError("La intervención necesita una voz válida")
    if command_timeout <= 0 or output_timeout <= 0:
        raise ValueError("Los timeouts de Speech Note deben ser positivos")
    _assert_controlled_output(output_path, controlled_root)
    if output_path.exists():
        raise FileExistsError("La salida ya existe; usa una ruta nueva para regenerar")
    output_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not _SYNTHESIS_LOCK.acquire(blocking=False):
        return _synthesis_failure(
            output_path,
            SpeechNoteError(
                "Hay una síntesis real activa",
                code=SpeechNoteErrorCode.BUSY,
            ),
        )
    command_result: CommandResult | None = None
    try:
        try:
            command_result = _run(
                _flatpak_command(
                    "--action",
                    "start-reading-text",
                    "--id",
                    model_id,
                    "--text",
                    text,
                    "--output-file",
                    str(output_path),
                ),
                timeout=command_timeout,
                runner=runner,
            )
            if command_result.returncode != 0:
                error = _friendly_error(
                    command_result.stderr or command_result.stdout,
                    exit_code=command_result.returncode,
                )
                error.stdout = command_result.stdout
                error.stderr = command_result.stderr
                return _synthesis_failure(output_path, error)
            wait_for_wave(output_path, timeout=output_timeout, probe=probe)
        except SpeechNoteError as exc:
            if command_result is not None:
                if exc.exit_code is None:
                    exc.exit_code = command_result.returncode
                if not exc.stdout:
                    exc.stdout = command_result.stdout
                if not exc.stderr:
                    exc.stderr = command_result.stderr
            return _synthesis_failure(output_path, exc)
        except Exception as exc:
            return _synthesis_failure(
                output_path,
                SpeechNoteError(
                    f"Falló la integración con Speech Note: {exc}",
                    code=SpeechNoteErrorCode.COMMAND_FAILED,
                ),
            )
        try:
            size = output_path.stat().st_size
        except OSError:
            return _synthesis_failure(
                output_path,
                SpeechNoteError(
                    "Speech Note no confirmó un archivo de salida utilizable",
                    code=SpeechNoteErrorCode.OUTPUT_NOT_CREATED,
                    exit_code=command_result.returncode,
                    stdout=command_result.stdout,
                    stderr=command_result.stderr,
                ),
            )
        if size <= 0:
            return _synthesis_failure(
                output_path,
                SpeechNoteError(
                    "Speech Note produjo un archivo vacío",
                    code=SpeechNoteErrorCode.EMPTY_OUTPUT,
                    exit_code=command_result.returncode,
                    stdout=command_result.stdout,
                    stderr=command_result.stderr,
                ),
            )
        _LOG.info(
            "provider=speechnote operation=synthesize exit_code=%s timeout=false "
            "output_path=%s size_bytes=%s",
            command_result.returncode,
            output_path,
            size,
        )
        return SpeechNoteSynthesisResult(
            ok=True,
            output_path=output_path,
            exit_code=command_result.returncode,
            stdout=command_result.stdout,
            stderr=command_result.stderr,
        )
    finally:
        _SYNTHESIS_LOCK.release()


def synthesize_text(
    model_id: str,
    text: str,
    output_path: Path,
    controlled_root: Path,
    *,
    command_timeout: float = DEFAULT_COMMAND_TIMEOUT,
    output_timeout: float = DEFAULT_OUTPUT_TIMEOUT,
    runner: Runner = subprocess.run,
    probe: Callable[[Path], object] | None = None,
) -> SpeechNoteSynthesisResult:
    """Compatibility adapter that raises typed errors for application service code."""

    result = synthesize(
        text,
        output_path,
        controlled_root,
        model_id=model_id,
        command_timeout=command_timeout,
        output_timeout=output_timeout,
        runner=runner,
        probe=probe,
    )
    if result.ok:
        return result
    if result.error_code is SpeechNoteErrorCode.BUSY:
        raise SynthesisBusyError(result.message or "Hay una síntesis real activa")
    raise SpeechNoteSynthesisError(result)


def open_speechnote(*, popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen) -> None:
    try:
        popen(
            ["flatpak", "run", APP_ID],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise SpeechNoteError("Flatpak no está instalado") from exc
