"""Loopback client and lifecycle manager for the isolated KittenTTS runtime."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

from .paths import AppPaths, safe_write_path

DEFAULT_KITTEN_MODEL = "KittenML/kitten-tts-2-nano"
# Only this model is installed and verified in the isolated CPU runtime.
# Extending this list requires an explicit installation step, not a UI selection.
KITTEN_MODELS = (DEFAULT_KITTEN_MODEL,)
KITTEN_CACHE_DIR = Path.home() / ".cache/speechnote-dialogue-studio/kitten-hf"


class KittenClientError(RuntimeError):
    def __init__(self, message: str, *, code: str = "backend_error") -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class KittenClientConfig:
    port: int = 8767
    timeout: float = 120.0
    python: Path = Path.home() / ".local/share/speechnote-dialogue-studio/kitten-runtime/bin/python"
    model: str = DEFAULT_KITTEN_MODEL

    def __post_init__(self) -> None:
        if not 1 <= self.port <= 65535 or self.timeout <= 0:
            raise ValueError("Puerto o tiempo de espera KittenTTS inválido")

    @classmethod
    def from_env(cls) -> KittenClientConfig:
        return cls(
            port=int(os.environ.get("KITTEN_TTS_PORT", "8767")),
            timeout=float(os.environ.get("KITTEN_TTS_TIMEOUT", "120")),
            python=Path(
                os.environ.get(
                    "KITTEN_TTS_PYTHON",
                    str(
                        Path.home()
                        / ".local/share/speechnote-dialogue-studio/kitten-runtime/bin/python"
                    ),
                )
            ).expanduser(),
            model=os.environ.get("KITTEN_TTS_MODEL", DEFAULT_KITTEN_MODEL),
        )

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


class KittenClient:
    def __init__(self, config: KittenClientConfig | None = None) -> None:
        self.config = config or KittenClientConfig.from_env()
        self._opener = build_opener(ProxyHandler({}))

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = (
            json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        )
        request = Request(
            self.config.base_url + path,
            data=body,
            headers={"Content-Type": "application/json"} if body is not None else {},
            method="POST" if body is not None else "GET",
        )
        try:
            timeout = self.config.timeout if payload is not None else min(self.config.timeout, 2)
            with self._opener.open(request, timeout=timeout) as response:
                try:
                    result = json.load(response)
                except ValueError as exc:
                    raise KittenClientError(
                        "El puerto KittenTTS devolvió una respuesta ajena al servicio",
                        code="wrong_service",
                    ) from exc
        except HTTPError as exc:
            try:
                detail = json.load(exc)
            except (ValueError, OSError):
                detail = {}
            if not isinstance(detail, dict):
                detail = {}
            raise KittenClientError(
                str(detail.get("message") or f"KittenTTS respondió HTTP {exc.code}"),
                code=str(detail.get("code") or "http_error"),
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise KittenClientError(
                "El servicio local KittenTTS no responde",
                code="offline" if isinstance(reason, ConnectionRefusedError) else "unreachable",
            ) from exc
        if not isinstance(result, dict) or result.get("service") != "dialogue-studio-kitten":
            raise KittenClientError(
                "El puerto KittenTTS está ocupado por otro servicio", code="wrong_service"
            )
        return result

    def health(self) -> dict[str, Any]:
        return self._request("/health")

    def catalog(self, model_id: str = DEFAULT_KITTEN_MODEL) -> dict[str, Any]:
        return self._request("/catalog?" + urlencode({"model": model_id}))

    def synthesize(
        self,
        text: str,
        output_path: Path,
        controlled_root: Path,
        *,
        model_id: str,
        voice: str,
        language: str,
        speed: float = 1.0,
    ) -> dict[str, Any]:
        try:
            relative = output_path.resolve(strict=False).relative_to(controlled_root.resolve())
        except ValueError as exc:
            raise KittenClientError(
                "La salida debe estar dentro de la carpeta controlada", code="invalid_path"
            ) from exc
        return self._request(
            "/synthesize",
            {
                "text": text,
                "output_relative_path": relative.as_posix(),
                "model_id": model_id,
                "voice": voice,
                "language": language,
                "speed": speed,
            },
        )


class KittenBackendManager:
    def __init__(self, controlled_root: Path, config: KittenClientConfig | None = None) -> None:
        self.controlled_root = controlled_root
        self.config = config or KittenClientConfig.from_env()
        self.client = KittenClient(self.config)
        self.runtime_dir = controlled_root / "runtime"
        self.pid_file = self.runtime_dir / f"kitten-tts-{self.config.port}.pid"
        self.log_file = self.runtime_dir / f"kitten-tts-{self.config.port}.log"
        self.lock_file = self.runtime_dir / f"kitten-tts-{self.config.port}.lock"

    def status(self) -> dict[str, Any]:
        try:
            return self.client.health()
        except KittenClientError as exc:
            state = "offline" if exc.code == "offline" else "unreachable"
            return {"state": state, "message": str(exc), "code": exc.code}

    def is_ready(self, status: dict[str, Any]) -> bool:
        return (
            status.get("state") == "ready"
            and status.get("model") == self.config.model
            and self.config.model in status.get("loaded_models", [])
        )

    @contextmanager
    def _lock(self) -> Iterator[None]:
        lock_path = safe_write_path(
            self.controlled_root, self.lock_file.relative_to(self.controlled_root)
        )
        self.runtime_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            yield

    @staticmethod
    def _process_start_time(pid: int) -> str:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        # The command in parentheses can contain spaces; field 22 follows field 3.
        return stat.rsplit(") ", 1)[1].split()[19]

    def owned_pid(self) -> int | None:
        try:
            record = json.loads(self.pid_file.read_text(encoding="ascii"))
            pid = int(record["pid"])
            start_time = str(record["start_time"])
            command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00")
            cwd = Path(f"/proc/{pid}/cwd").resolve()
            valid = (
                pid > 1
                and start_time == self._process_start_time(pid)
                and command[:3]
                == [
                    str(self.config.python).encode(),
                    b"-m",
                    b"dialogue_studio.kitten_service",
                ]
                and cwd == Path(__file__).resolve().parents[1]
                and Path(f"/proc/{pid}").stat().st_uid == os.getuid()
            )
            return pid if valid else None
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return None

    def owns_process(self) -> bool:
        return self.owned_pid() is not None

    def start(self, *, wait_seconds: float = 60.0) -> dict[str, Any]:
        with self._lock():
            return self._start(wait_seconds)

    def _start(self, wait_seconds: float) -> dict[str, Any]:
        deadline = time.monotonic() + wait_seconds
        status = self.status()
        if self.is_ready(status):
            return status
        if status.get("state") in {"loading", "generating"} or self.owns_process():
            return self._wait_ready(deadline)
        if status.get("state") != "offline":
            raise KittenClientError(
                status.get("message") or "La instancia activa no tiene el modelo solicitado",
                code="not_ready",
            )
        if not self.config.python.is_file():
            raise KittenClientError(
                f"No existe el Python aislado: {self.config.python}", code="not_installed"
            )
        if self.config.model not in KITTEN_MODELS:
            raise KittenClientError("Modelo KittenTTS no autorizado", code="invalid_model")
        environment = os.environ.copy()
        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
            environment.pop(name, None)
        environment.update(
            {
                "KITTEN_TTS_PORT": str(self.config.port),
                "KITTEN_TTS_MODEL": self.config.model,
                "KITTEN_TTS_OUTPUT_ROOT": str(self.controlled_root),
                "HF_HOME": str(KITTEN_CACHE_DIR),
                "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "HF_HUB_OFFLINE": "1",
            }
        )
        repository = Path(__file__).resolve().parents[1]
        log_path = safe_write_path(
            self.controlled_root, self.log_file.relative_to(self.controlled_root)
        )
        pid_path = safe_write_path(
            self.controlled_root, self.pid_file.relative_to(self.controlled_root)
        )
        with log_path.open("ab") as log:
            process = subprocess.Popen(
                [str(self.config.python), "-m", "dialogue_studio.kitten_service"],
                cwd=repository,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
                close_fds=True,
            )
        try:
            pid_path.write_text(
                json.dumps(
                    {"pid": process.pid, "start_time": self._process_start_time(process.pid)}
                ),
                encoding="ascii",
            )
            pid_path.chmod(0o600)
            return self._wait_ready(deadline, process)
        except BaseException:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            pid_path.unlink(missing_ok=True)
            raise

    def _wait_ready(
        self,
        deadline: float,
        process: subprocess.Popen[bytes] | None = None,
    ) -> dict[str, Any]:
        while time.monotonic() < deadline:
            status = self.status()
            if self.is_ready(status):
                return status
            if (process is not None and process.poll() is not None) or status.get(
                "state"
            ) == "error":
                break
            time.sleep(0.2)
        raise KittenClientError(f"KittenTTS no inició; revisa {self.log_file}", code="start_failed")

    def stop(self, *, wait_seconds: float = 10.0) -> dict[str, Any]:
        with self._lock():
            return self._stop(wait_seconds)

    def _stop(self, wait_seconds: float) -> dict[str, Any]:
        pid = self.owned_pid()
        if pid is None:
            status = self.status()
            if status.get("state") != "offline":
                raise KittenClientError(
                    "La instancia activa no pertenece a esta sesión de Dialogue Studio",
                    code="not_owned",
                )
            self.pid_file.unlink(missing_ok=True)
            return status
        # Bind the signal to this process even if Linux later reuses the numeric PID.
        with suppress(ProcessLookupError):
            descriptor = os.pidfd_open(pid)
            try:
                if self.owned_pid() == pid:
                    signal.pidfd_send_signal(descriptor, signal.SIGTERM)
            finally:
                os.close(descriptor)
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if self.owned_pid() is None:
                self.pid_file.unlink(missing_ok=True)
                return self.status()
            time.sleep(0.1)
        raise KittenClientError(f"KittenTTS sigue activo con PID {pid}", code="stop_timeout")


def inspect_kitten_runtime(config: KittenClientConfig) -> tuple[str, str]:
    """Read metadata from the isolated environment without loading the model."""
    try:
        result = subprocess.run(
            [
                str(config.python),
                "-c",
                "from importlib.metadata import version; "
                "print(version('kittenml')); print(version('onnxruntime'))",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        kittenml, onnxruntime = result.stdout.splitlines()
        return kittenml, onnxruntime
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise KittenClientError(
            f"Runtime KittenTTS incompleto: {config.python}",
            code="not_installed",
        ) from exc


def cached_spanish_model(config: KittenClientConfig) -> bool:
    snapshots = (
        KITTEN_CACHE_DIR / "hub" / f"models--{config.model.replace('/', '--')}" / "snapshots"
    )
    required = ("config.json", "vocab.json", "kitten_tts_2_nano_es.onnx", "voices_es.npz")
    return any(
        all((snapshot / name).is_file() for name in required) for snapshot in snapshots.glob("*")
    )


def print_kitten_status(manager: KittenBackendManager) -> None:
    status = manager.status()
    state = "stopped" if status.get("state") == "offline" else status.get("state", "unknown")
    print("KittenTTS service")
    print("Host: 127.0.0.1")
    print(f"Port: {manager.config.port}")
    print(f"State: {state}")
    print(f"Model: {status.get('model', manager.config.model)}")
    print("Backend: CPU / ONNX")
    if pid := manager.owned_pid():
        print(f"PID: {pid}")
    if state not in {"ready", "stopped"} and status.get("message"):
        print(status["message"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Gestiona el servicio KittenTTS local")
    parser.add_argument("action", choices=("runtime", "status", "start", "stop"))
    action = parser.parse_args().action
    try:
        config = KittenClientConfig.from_env()
        if action == "runtime":
            kitten, onnx = inspect_kitten_runtime(config)
            print(f"Python: {config.python}")
            print(f"kittenml: {kitten} · ONNX Runtime: {onnx} · CPU")
            print(f"Modelo español en caché: {'sí' if cached_spanish_model(config) else 'no'}")
            return 0
        manager = KittenBackendManager(AppPaths.discover().root, config)
        if action == "status":
            print_kitten_status(manager)
        elif action == "start":
            current = manager.status()
            already_ready = manager.is_ready(current)
            if not already_ready:
                print("[KittenTTS] Preparando el servicio local CPU / ONNX…", flush=True)
            manager.start()
            state = "Ya está listo" if already_ready else "Listo"
            print(f"[KittenTTS] {state} en 127.0.0.1:{config.port} · {config.model}")
        else:
            manager.stop()
            print("[KittenTTS] State: stopped")
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[KittenTTS] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
