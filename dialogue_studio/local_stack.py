"""Start and inspect the same local components used by Dialogue Studio."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from .kitten_client import KittenBackendManager, print_kitten_status
from .paths import AppPaths, safe_write_path
from .qwen_client import QwenBackendManager, QwenClientError
from .storage import atomic_write_text
from .tts import SpeechNoteProvider

REPOSITORY = Path(__file__).resolve().parents[1]


def _start_marker(pid: int) -> str:
    stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
    return stat.rsplit(") ", 1)[1].split()[19]


def _signal_process(pid: int, start_marker: str, sig: int) -> None:
    with suppress(ProcessLookupError, FileNotFoundError):
        descriptor = os.pidfd_open(pid)
        try:
            if _start_marker(pid) == start_marker:
                signal.pidfd_send_signal(descriptor, sig)
        finally:
            os.close(descriptor)


class ManagedStreamlit:
    def __init__(self, paths: AppPaths, port: int) -> None:
        if not 1 <= port <= 65535:
            raise ValueError("Puerto Streamlit inválido")
        self.url = f"http://127.0.0.1:{port}/"
        self.port = port
        self.command = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.address",
            "127.0.0.1",
            "--server.port",
            str(port),
            "--browser.gatherUsageStats",
            "false",
        ]
        self.record = safe_write_path(paths.root, f"runtime/streamlit-{port}.pid")
        self.lock_path = safe_write_path(paths.root, f"runtime/streamlit-{port}.lock")

    @contextmanager
    def _lock(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = os.open(self.lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            yield

    def healthy(self) -> bool:
        try:
            opener = build_opener(ProxyHandler({}))
            with opener.open(f"{self.url}_stcore/health", timeout=2) as response:
                return response.read(16) == b"ok"
        except OSError:
            return False

    def owned_process(self) -> tuple[int, str] | None:
        try:
            record = json.loads(self.record.read_text(encoding="ascii"))
            pid, marker = int(record["pid"]), str(record["start"])
            if pid <= 1 or _start_marker(pid) != marker:
                return None
            process = Path(f"/proc/{pid}")
            argv = process.joinpath("cmdline").read_bytes().split(b"\0")
            if (
                process.stat().st_uid == os.getuid()
                and process.joinpath("cwd").resolve() == REPOSITORY
                and argv[1:-1] == [argument.encode() for argument in self.command[1:]]
            ):
                return pid, marker
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            pass
        return None

    def run(self) -> int:
        with self._lock():
            if self.owned_process():
                raise RuntimeError(f"Dialogue Studio ya está iniciado en {self.url}")
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    probe.bind(("127.0.0.1", self.port))
                except OSError as exc:
                    raise RuntimeError(
                        f"El puerto de Streamlit está ocupado en {self.url}"
                    ) from exc
            print(f"[Dialogue Studio] Iniciando Streamlit en {self.url}", flush=True)
            process = subprocess.Popen(self.command, cwd=REPOSITORY, start_new_session=True)
            try:
                atomic_write_text(
                    self.record,
                    json.dumps({"pid": process.pid, "start": _start_marker(process.pid)}),
                )
            except BaseException:
                process.terminate()
                process.wait()
                raise
        try:
            return process.wait()
        except KeyboardInterrupt:
            with suppress(ProcessLookupError):
                process.send_signal(signal.SIGINT)
            return process.wait(timeout=15)
        finally:
            with self._lock():
                try:
                    if json.loads(self.record.read_text(encoding="ascii"))["pid"] == process.pid:
                        self.record.unlink(missing_ok=True)
                except (OSError, ValueError, TypeError, KeyError):
                    pass

    def stop(self) -> None:
        with self._lock():
            owned = self.owned_process()
            if owned is None:
                print("Streamlit: sin PID gestionado por Make")
                return
            pid, marker = owned
            _signal_process(pid, marker, signal.SIGINT)
            deadline = time.monotonic() + 10
            while self.owned_process() and time.monotonic() < deadline:
                time.sleep(0.1)
            if self.owned_process():
                raise RuntimeError(f"Streamlit sigue activo con PID {pid}")
            print("Streamlit: detenido")


def _speech_note_catalog(paths: AppPaths) -> int:
    # Exactly the same adapter and list_models() call used in the Streamlit sidebar.
    provider = SpeechNoteProvider(paths.root)
    status = provider.get_status()
    count = len(provider.list_models())
    print(f"Speech Note: {status.state.value} · {count} selecciones detectadas", flush=True)
    if not count and status.message:
        print(f"Speech Note: {status.message}", flush=True)
    return count


def _stop_owned_qwen(manager: QwenBackendManager) -> None:
    try:
        pid = int(manager.pid_file.read_text(encoding="ascii"))
        process = Path(f"/proc/{pid}")
        argv = process.joinpath("cmdline").read_bytes().split(b"\0")
        root = f"QWEN_TTS_OUTPUT_ROOT={manager.paths.root}".encode()
        port = f"QWEN_TTS_PORT={manager.config.port}".encode()
        environment = process.joinpath("environ").read_bytes().split(b"\0")
        if (
            pid > 1
            and process.stat().st_uid == os.getuid()
            and process.joinpath("cwd").resolve() == REPOSITORY
            and argv[1:3] == [b"-m", b"dialogue_studio.qwen_service"]
            and root in environment
            and port in environment
        ):
            status = manager.stop()
            if status.get("state") != "offline":
                raise RuntimeError("Qwen sigue activo")
            print("Qwen: detenido")
            return
    except (OSError, ValueError):
        pass
    print("Qwen: sin PID gestionado en esta carpeta de trabajo")


def _stop_qwen(paths: AppPaths) -> None:
    try:
        manager = QwenBackendManager(paths)
    except QwenClientError:
        if any((paths.root / "runtime").glob("qwen-tts-*.pid")):
            raise
        print("Qwen: sin PID gestionado en esta carpeta de trabajo")
        return
    _stop_owned_qwen(manager)


def _status_all(paths: AppPaths, streamlit: ManagedStreamlit) -> None:
    _speech_note_catalog(paths)
    print_kitten_status(KittenBackendManager(paths.root))
    try:
        qwen = QwenBackendManager(paths).status()
        print(f"Qwen: {qwen.get('state', 'offline')} · {qwen.get('model', 'sin modelo')}")
    except (OSError, ValueError, QwenClientError) as exc:
        print(f"Qwen: no disponible ({exc})")
    state = "disponible" if streamlit.healthy() else "sin respuesta"
    owned = streamlit.owned_process()
    owner = f" · PID {owned[0]}" if owned else " · sin PID gestionado"
    print(f"Streamlit: {state} · {streamlit.url}{owner}")


def _stop_all(paths: AppPaths, streamlit: ManagedStreamlit) -> int:
    failed = False
    for label, stop in (
        ("Streamlit", streamlit.stop),
        ("KittenTTS", lambda: KittenBackendManager(paths.root).stop()),
        ("Qwen", lambda: _stop_qwen(paths)),
    ):
        try:
            stop()
            if label == "KittenTTS":
                print("KittenTTS: detenido")
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"[{label}] ERROR: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("streamlit", "run-all", "status-all", "stop-all"))
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    try:
        paths = AppPaths.discover()
        streamlit = ManagedStreamlit(paths, args.port)
        if args.action == "status-all":
            _status_all(paths, streamlit)
            return 0
        if args.action == "stop-all":
            return _stop_all(paths, streamlit)
        if args.action == "run-all":
            if not _speech_note_catalog(paths):
                raise RuntimeError("El catálogo Speech Note está vacío. Revisa las voces locales.")
            kitten = KittenBackendManager(paths.root)
            kitten.start()
            print(f"KittenTTS: ready · {kitten.config.model}", flush=True)
            qwen = QwenBackendManager(paths).start()
            if not qwen.get("ok") or qwen.get("state") in {"offline", "error", "gpu_fault"}:
                raise RuntimeError("Qwen no quedó disponible")
            print(f"Qwen: {qwen['state']} · {qwen.get('model', '')}", flush=True)
        return streamlit.run()
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"[Dialogue Studio] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
