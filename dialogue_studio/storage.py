"""Atomic JSON persistence for portable dialogue projects."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .models import RECOVERABLE_SYNTHESIS_MESSAGE, DialogueProject
from .paths import AppPaths, safe_write_path


def deterministic_json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def persistent_project_data(project: DialogueProject) -> dict[str, object]:
    """Serialize transient generating states as recoverable stale states."""
    data = project.to_dict()
    for utterance in data["utterances"]:  # type: ignore[index]
        if utterance["status"] == "generating":
            utterance["status"] = "stale"
            utterance["error_message"] = RECOVERABLE_SYNTHESIS_MESSAGE
    return data


def atomic_write_text(path: Path, content: str) -> None:
    if path.is_symlink():
        raise ValueError("No se sobrescriben enlaces simbólicos")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class ProjectRecord:
    project_id: str
    title: str
    directory: Path
    updated_at: str


class ProjectDirectoryCollisionError(FileExistsError):
    """A canonical project directory already exists and cannot be overwritten safely."""


class ProjectStore:
    def __init__(self, paths: AppPaths):
        self.paths = paths
        self.paths.ensure()

    def create_directory(self, project: DialogueProject) -> Path:
        directory = self.paths.new_project_dir(project.title, project.project_id)
        if directory.exists():
            raise FileExistsError("Ya existe una carpeta para este proyecto")
        directory.mkdir(mode=0o700, parents=False)
        for relative in (
            "audio/raw",
            "audio/normalized",
            "audio/human/original",
            "audio/human/normalized",
            "exports",
        ):
            safe_write_path(directory, relative).mkdir(mode=0o700, parents=True)
        return directory

    @staticmethod
    def _stored_project_id(directory: Path) -> str | None:
        project_file = directory / "project.json"
        if not project_file.exists():
            return None
        if project_file.is_symlink() or not project_file.is_file():
            raise ValueError("No se puede verificar la identidad de la carpeta del proyecto")
        try:
            data = json.loads(project_file.read_text(encoding="utf-8"))
            project_id = str(data["project_id"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(
                "No se puede verificar la identidad de la carpeta del proyecto"
            ) from exc
        return project_id

    def _controlled_project_directory(self, directory: Path) -> Path:
        try:
            relative = directory.relative_to(self.paths.projects)
        except ValueError as exc:
            raise ValueError("La carpeta del proyecto está fuera del repositorio local") from exc
        controlled = safe_write_path(self.paths.projects, relative)
        if controlled.parent != self.paths.projects.resolve():
            raise ValueError("La carpeta del proyecto debe estar directamente en projects")
        return controlled

    def _sync_directory_name(
        self,
        project: DialogueProject,
        directory: Path,
    ) -> Path:
        canonical = self.paths.new_project_dir(project.title, project.project_id)
        current_id = self._stored_project_id(directory) if directory.exists() else None
        if current_id is not None and current_id != project.project_id:
            raise ValueError("La carpeta activa pertenece a otro proyecto")
        if directory == canonical:
            return directory

        if canonical.exists():
            canonical_id = self._stored_project_id(canonical)
            if canonical_id == project.project_id and not directory.exists():
                return canonical
            if canonical_id == project.project_id:
                raise ProjectDirectoryCollisionError(
                    "Ya existen dos carpetas para el mismo proyecto; no se sobrescribió ninguna"
                )
            raise ProjectDirectoryCollisionError(
                "La carpeta canónica ya existe y pertenece a otro proyecto"
            )
        if not directory.is_dir():
            raise FileNotFoundError("No se encontró la carpeta activa del proyecto")
        directory.rename(canonical)
        return canonical

    def save(
        self,
        project: DialogueProject,
        directory: Path | None = None,
        *,
        allow_overwrite: bool = True,
        sync_directory_name: bool = True,
    ) -> Path:
        project.normalize_order()
        project.validate()
        if directory is None:
            directory = self.create_directory(project)
        else:
            directory = self._controlled_project_directory(directory)
            existing_target = safe_write_path(directory, "project.json")
            if existing_target.exists() and not allow_overwrite:
                raise FileExistsError("El proyecto ya existe; confirma antes de sobrescribirlo")
            current_id = self._stored_project_id(directory) if directory.exists() else None
            if current_id is not None and current_id != project.project_id:
                raise ValueError("La carpeta activa pertenece a otro proyecto")
            if sync_directory_name or not directory.exists():
                directory = self._sync_directory_name(project, directory)
        target = safe_write_path(directory, "project.json")
        if target.exists() and not allow_overwrite:
            raise FileExistsError("El proyecto ya existe; confirma antes de sobrescribirlo")
        atomic_write_text(target, deterministic_json(persistent_project_data(project)))
        return directory

    def load(self, directory: Path) -> DialogueProject:
        directory = safe_write_path(self.paths.projects, directory.relative_to(self.paths.projects))
        target = safe_write_path(directory, "project.json")
        if target.is_symlink() or not target.is_file():
            raise FileNotFoundError("No se encontró project.json")
        data = json.loads(target.read_text(encoding="utf-8"))
        return DialogueProject.from_dict(data)

    def list_projects(self) -> list[ProjectRecord]:
        records: list[ProjectRecord] = []
        if not self.paths.projects.exists():
            return records
        for project_file in sorted(self.paths.projects.glob("*/project.json")):
            if project_file.is_symlink() or project_file.parent.is_symlink():
                continue
            try:
                project = DialogueProject.from_dict(
                    json.loads(project_file.read_text(encoding="utf-8"))
                )
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
            records.append(
                ProjectRecord(
                    project.project_id,
                    project.title,
                    project_file.parent,
                    project.updated_at,
                )
            )
        return sorted(records, key=lambda item: item.updated_at, reverse=True)


def human_recording_partials(project_dir: Path) -> tuple[Path, ...]:
    """List interrupted managed imports without treating them as active audio."""

    candidates: list[Path] = []
    for relative in ("audio/human/original", "audio/human/normalized"):
        directory = safe_write_path(project_dir, relative)
        if not directory.is_dir() or directory.is_symlink():
            continue
        for candidate in directory.glob("*.partial"):
            if candidate.is_file() and not candidate.is_symlink():
                candidates.append(candidate)
    return tuple(sorted(candidates))


def cleanup_human_recording_partials(project_dir: Path) -> int:
    """Delete only interrupted human-import artifacts from managed directories."""

    partials = human_recording_partials(project_dir)
    for candidate in partials:
        candidate.unlink(missing_ok=True)
    return len(partials)
