"""CPU-only KittenTTS HTTP worker. Only binds to the local loopback interface."""

from __future__ import annotations

import json
import os
import threading
import time
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from .kitten_client import DEFAULT_KITTEN_MODEL, KITTEN_MODELS
from .paths import safe_write_path

SERVICE = "dialogue-studio-kitten"


class KittenRuntime:
    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.resolve()
        self.models: dict[str, object] = {}
        self.lock = threading.RLock()
        self.state = "no cargado"
        self.active_model = DEFAULT_KITTEN_MODEL

    def load(self, model_id: str) -> object:
        if model_id not in KITTEN_MODELS:
            raise ValueError("Modelo KittenTTS no admitido")
        with self.lock:
            if model_id not in self.models:
                self.state = "loading"
                from kittenml import KittenTTS

                try:
                    self.models[model_id] = KittenTTS(model_id, backend="onnx", device="cpu")
                except Exception:
                    self.state = "error"
                    raise
                self.state = "ready"
            self.active_model = model_id
            return self.models[model_id]

    def catalog(self, model_id: str) -> dict[str, object]:
        model = self.load(model_id)
        return {
            "model_id": model_id,
            "languages": list(model.languages),
            "voices": {lang: list(names) for lang, names in model.available_voices.items()},
            "sample_rate": int(model.sample_rate),
        }

    def synthesize(self, payload: dict[str, object]) -> dict[str, object]:
        text = payload.get("text")
        model_id = payload.get("model_id")
        voice = payload.get("voice")
        language = payload.get("language")
        speed = payload.get("speed", 1.0)
        relative = payload.get("output_relative_path")
        if not all(
            isinstance(item, str) and item.strip()
            for item in (text, model_id, voice, language, relative)
        ):
            raise ValueError("Texto, modelo, voz, idioma y salida son obligatorios")
        if not str(relative).lower().endswith(".wav"):
            raise ValueError("La salida debe ser un archivo WAV")
        if (
            isinstance(speed, bool)
            or not isinstance(speed, (int, float))
            or not 0.5 <= speed <= 2.0
        ):
            raise ValueError("La velocidad debe estar entre 0,5 y 2,0")
        target = safe_write_path(self.output_root, str(relative))
        if target.exists():
            raise FileExistsError("El WAV de salida ya existe")
        model = self.load(str(model_id))
        if language not in model.languages or voice not in model.available_voices[language]:
            raise ValueError("Voz o idioma no disponibles en el modelo")
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = target.with_name(target.stem + ".partial-" + uuid4().hex + ".wav")
        started = time.monotonic()
        try:
            with self.lock:
                self.state = "generating"
                model.generate_to_file(
                    str(text),
                    str(temporary),
                    voice=str(voice),
                    language=str(language),
                    speed=float(speed),
                )
                self.state = "ready"
            with wave.open(str(temporary), "rb") as wav:
                sample_rate = wav.getframerate()
                channels = wav.getnchannels()
                duration = wav.getnframes() / sample_rate
            if sample_rate != int(model.sample_rate) or channels != 1 or duration <= 0:
                raise ValueError("KittenTTS produjo un WAV nativo inválido")
            os.link(temporary, target)
            return {
                "output_path": str(target),
                "duration_seconds": duration,
                "sample_rate": sample_rate,
                "channels": channels,
                "elapsed_seconds": time.monotonic() - started,
            }
        finally:
            temporary.unlink(missing_ok=True)
            if self.state == "generating":
                self.state = "ready"


class Handler(BaseHTTPRequestHandler):
    runtime: KittenRuntime
    server_version = "DialogueStudioKitten/1"

    def _reply(self, status: HTTPStatus, payload: dict[str, object]) -> None:
        data = json.dumps({"service": SERVICE, **payload}, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        url = urlsplit(self.path)
        if url.path == "/health":
            self._reply(
                HTTPStatus.OK,
                {
                    "state": self.runtime.state,
                    "model": self.runtime.active_model,
                    "loaded_models": list(self.runtime.models),
                    "version": version("kittenml"),
                },
            )
            return
        if url.path == "/catalog":
            model_id = parse_qs(url.query).get("model", [DEFAULT_KITTEN_MODEL])[0]
            try:
                self._reply(HTTPStatus.OK, self.runtime.catalog(model_id))
            except (OSError, RuntimeError, ValueError) as exc:
                self._reply(HTTPStatus.BAD_REQUEST, {"code": "catalog_error", "message": str(exc)})
            return
        self._reply(HTTPStatus.NOT_FOUND, {"code": "not_found", "message": "Ruta desconocida"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/synthesize":
            self._reply(HTTPStatus.NOT_FOUND, {"code": "not_found", "message": "Ruta desconocida"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1_000_000:
                raise ValueError("Solicitud TTS vacía o demasiado grande")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Solicitud TTS inválida")
            result = self.runtime.synthesize(payload)
        except (OSError, RuntimeError, ValueError) as exc:
            status = (
                HTTPStatus.CONFLICT if isinstance(exc, FileExistsError) else HTTPStatus.BAD_REQUEST
            )
            self._reply(status, {"code": type(exc).__name__, "message": str(exc)})
            return
        except Exception as exc:
            self._reply(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"code": "synthesis_failed", "message": f"KittenTTS falló: {type(exc).__name__}"},
            )
            return
        self._reply(HTTPStatus.OK, result)

    def log_message(self, _format: str, *_args: object) -> None:
        return  # Never write user text or project paths to service logs.


def main() -> None:
    root = os.environ.get("KITTEN_TTS_OUTPUT_ROOT")
    if not root:
        raise RuntimeError("Falta KITTEN_TTS_OUTPUT_ROOT")
    model_id = os.environ.get("KITTEN_TTS_MODEL", DEFAULT_KITTEN_MODEL)
    runtime = KittenRuntime(Path(root))
    runtime.load(model_id)
    Handler.runtime = runtime
    port = int(os.environ.get("KITTEN_TTS_PORT", "8767"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.serve_forever(poll_interval=0.2)


if __name__ == "__main__":
    main()
