"""Filesystem, content-addressed cache for normalized utterance WAV artifacts."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from .audio import AudioInfo, probe_wave, sha256_file
from .storage import atomic_write_text, deterministic_json

CACHE_ENTRY_VERSION = 1
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CacheEntry:
    synthesis_key: str
    audio_path: Path
    audio_sha256: str
    generated_at: str
    codec: str
    sample_rate: int
    channels: int
    duration_seconds: float

    @property
    def audio_info(self) -> AudioInfo:
        return AudioInfo(
            self.codec,
            self.sample_rate,
            self.channels,
            self.duration_seconds,
        )


class TTSCache:
    """Cache normalized WAVs; projects always receive their own independent copy."""

    def __init__(self, root: Path) -> None:
        self.root = root.absolute()
        if self.root.is_symlink():
            raise ValueError("La raíz del caché no puede ser un enlace simbólico")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)

    @staticmethod
    def _validate_key(key: str) -> None:
        if len(key) != 64 or any(character not in "0123456789abcdef" for character in key):
            raise ValueError("La clave de caché debe ser un SHA-256 hexadecimal")

    def _paths(self, key: str) -> tuple[Path, Path]:
        self._validate_key(key)
        directory = self.root / key[:2]
        if directory.is_symlink():
            raise ValueError("El caché no admite directorios simbólicos")
        return directory / f"{key}.wav", directory / f"{key}.json"

    def lookup(self, key: str) -> CacheEntry | None:
        audio_path, metadata_path = self._paths(key)
        try:
            if (
                not audio_path.is_file()
                or audio_path.is_symlink()
                or audio_path.stat().st_size <= 0
                or not metadata_path.is_file()
                or metadata_path.is_symlink()
            ):
                if audio_path.exists() or metadata_path.exists():
                    self.remove(key)
                    LOGGER.warning("cache_corrupt key=%s", key[:12])
                else:
                    LOGGER.info("cache_miss key=%s", key[:12])
                return None
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
            if data.get("cache_entry_version") != CACHE_ENTRY_VERSION:
                raise ValueError("versión de entrada no soportada")
            if data.get("synthesis_key") != key:
                raise ValueError("sidecar no corresponde a la clave")
            digest = sha256_file(audio_path)
            if data.get("audio_sha256") != digest:
                raise ValueError("hash del audio no coincide")
            info = probe_wave(audio_path)
            if not info.is_master_format or info.duration_seconds <= 0:
                raise ValueError("audio de caché no es un WAV maestro válido")
            expected = (
                str(data.get("audio_codec", "")),
                int(data.get("sample_rate", 0)),
                int(data.get("channels", 0)),
            )
            if expected != (info.codec, info.sample_rate, info.channels):
                raise ValueError("formato del sidecar no coincide")
            entry = CacheEntry(
                synthesis_key=key,
                audio_path=audio_path,
                audio_sha256=digest,
                generated_at=str(data["generated_at"]),
                codec=info.codec,
                sample_rate=info.sample_rate,
                channels=info.channels,
                duration_seconds=info.duration_seconds,
            )
        except (KeyError, OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError):
            self.remove(key)
            LOGGER.warning("cache_corrupt key=%s", key[:12])
            return None
        LOGGER.info("cache_hit key=%s", key[:12])
        return entry

    def store(
        self,
        key: str,
        source: Path,
        *,
        generated_at: str,
    ) -> CacheEntry:
        audio_path, metadata_path = self._paths(key)
        if source.is_symlink() or not source.is_file() or source.stat().st_size <= 0:
            raise ValueError("El artefacto para caché no es un archivo regular válido")
        info = probe_wave(source)
        if not info.is_master_format or info.duration_seconds <= 0:
            raise ValueError("El caché sólo acepta WAV maestro normalizado")
        digest = sha256_file(source)
        audio_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(suffix=".wav", dir=audio_path.parent)
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            shutil.copyfile(source, temporary)
            staged_info = probe_wave(temporary)
            if not staged_info.is_master_format or sha256_file(temporary) != digest:
                raise ValueError("La copia preparada para caché no es íntegra")
            metadata = {
                "cache_entry_version": CACHE_ENTRY_VERSION,
                "synthesis_key": key,
                "audio_sha256": digest,
                "generated_at": generated_at,
                "audio_codec": info.codec,
                "sample_rate": info.sample_rate,
                "channels": info.channels,
                "duration_seconds": info.duration_seconds,
            }
            os.replace(temporary, audio_path)
            atomic_write_text(metadata_path, deterministic_json(metadata))
        finally:
            temporary.unlink(missing_ok=True)
        LOGGER.info("cache_store key=%s", key[:12])
        return CacheEntry(
            key,
            audio_path,
            digest,
            generated_at,
            info.codec,
            info.sample_rate,
            info.channels,
            info.duration_seconds,
        )

    def materialize(self, entry: CacheEntry, destination: Path) -> AudioInfo:
        current = self.lookup(entry.synthesis_key)
        if current is None:
            raise ValueError("La entrada de caché dejó de ser válida")
        if destination.is_symlink():
            raise ValueError("No se sobrescriben enlaces simbólicos")
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            suffix=destination.suffix,
            dir=destination.parent,
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            shutil.copyfile(current.audio_path, temporary)
            if sha256_file(temporary) != current.audio_sha256:
                raise ValueError("La copia materializada no es íntegra")
            info = probe_wave(temporary)
            if not info.is_master_format or info.duration_seconds <= 0:
                raise ValueError("La copia materializada no es un WAV maestro")
            os.replace(temporary, destination)
            return info
        finally:
            temporary.unlink(missing_ok=True)

    def remove(self, key: str) -> bool:
        audio_path, metadata_path = self._paths(key)
        removed = False
        for candidate in (audio_path, metadata_path):
            if candidate.is_symlink():
                raise ValueError("No se eliminan enlaces simbólicos del caché")
            if candidate.is_file():
                candidate.unlink()
                removed = True
        with suppress(OSError):
            audio_path.parent.rmdir()
        return removed

    def clear(self) -> int:
        removed = 0
        for metadata in tuple(self.root.glob("[0-9a-f][0-9a-f]/*.json")):
            key = metadata.stem
            try:
                removed += int(self.remove(key))
            except ValueError:
                continue
        # Remove orphan regular WAVs only when their names are validated keys.
        for audio in tuple(self.root.glob("[0-9a-f][0-9a-f]/*.wav")):
            try:
                self._validate_key(audio.stem)
            except ValueError:
                continue
            if not audio.is_symlink() and audio.is_file():
                audio.unlink()
                removed += 1
            with suppress(OSError):
                audio.parent.rmdir()
        return removed
