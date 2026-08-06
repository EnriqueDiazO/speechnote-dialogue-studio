"""Portable domain models for dialogue projects."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any, Literal
from uuid import UUID, uuid4

from .pronunciation import PronunciationProfile, PronunciationRule

SCHEMA_VERSION = 3
UTTERANCE_STATES = {"draft", "generating", "ready", "error", "stale"}
RECOVERABLE_SYNTHESIS_MESSAGE = (
    "La síntesis anterior no terminó. Puedes editar o regenerar esta intervención."
)
TTSProvider = Literal["speechnote", "qwen"]
TTS_PROVIDERS = {"speechnote", "qwen"}
AudioSourceKind = Literal["speechnote", "qwen", "human_recording"]
AUDIO_SOURCE_KINDS = {"speechnote", "qwen", "human_recording"}
AmbientLoopMode = Literal["once", "loop", "trim"]
AMBIENT_LOOP_MODES = {"once", "loop", "trim"}
DEFAULT_AMBIENT_GAIN_DB = -24.0
MIN_AMBIENT_GAIN_DB = -36.0
MAX_AMBIENT_GAIN_DB = -12.0
DEFAULT_DUCKING_REDUCTION_DB = 12.0
DEFAULT_DUCKING_ATTACK_MS = 20.0
DEFAULT_DUCKING_RELEASE_MS = 400.0
DEFAULT_AMBIENT_FADE_SECONDS = 0.5
DEFAULT_AMBIENT_CROSSFADE_SECONDS = 0.1


@dataclass
class SpeakerTTSConfig:
    """Durable provider settings for one character.

    ``instruction_text`` is reserved for future models that advertise ``supports_instruct``.
    It remains absent from serialized 0.6B configurations when unset.
    """

    provider: TTSProvider = "speechnote"
    voice_id: str = ""
    voice_label: str = ""
    language: str = "auto"
    generation_options: dict[str, int | float] = field(default_factory=dict)
    instruction_text: str | None = None

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any] | None,
        *,
        legacy_voice_id: str = "",
        legacy_voice_label: str = "",
    ) -> SpeakerTTSConfig:
        if not isinstance(data, dict):
            return cls(
                provider="speechnote",
                voice_id=legacy_voice_id,
                voice_label=legacy_voice_label,
            )
        return cls(
            provider=str(data.get("provider", "speechnote")),  # type: ignore[arg-type]
            voice_id=str(data.get("voice_id", legacy_voice_id)),
            voice_label=str(data.get("voice_label", legacy_voice_label)),
            language=str(data.get("language", "auto")),
            generation_options=dict(data.get("generation_options", {})),
            instruction_text=(
                str(data["instruction_text"]) if data.get("instruction_text") else None
            ),
        )

    def validate(self) -> None:
        if self.provider not in TTS_PROVIDERS:
            raise ValueError(f"Proveedor TTS desconocido: {self.provider}")
        if not self.language.strip():
            raise ValueError("La configuración TTS necesita un idioma")
        for name, value in self.generation_options.items():
            if not isinstance(name, str) or isinstance(value, bool) or not isinstance(
                value, (int, float)
            ):
                raise ValueError("Las opciones TTS deben ser valores numéricos")


@dataclass
class UtteranceTTSOverride:
    provider: TTSProvider | None = None
    voice_id: str | None = None
    language: str | None = None
    generation_options: dict[str, int | float] = field(default_factory=dict)
    instruction_text: str | None = None

    @classmethod
    def from_dict(cls, data: object) -> UtteranceTTSOverride | None:
        if not isinstance(data, dict):
            return None
        override = cls(
            provider=(str(data["provider"]) if data.get("provider") else None),  # type: ignore[arg-type]
            voice_id=(str(data["voice_id"]) if data.get("voice_id") else None),
            language=(str(data["language"]) if data.get("language") else None),
            generation_options=dict(data.get("generation_options", {})),
            instruction_text=(
                str(data["instruction_text"]) if data.get("instruction_text") else None
            ),
        )
        return None if override.is_empty else override

    @property
    def is_empty(self) -> bool:
        return not any(
            (
                self.provider,
                self.voice_id,
                self.language,
                self.generation_options,
                self.instruction_text,
            )
        )

    def validate(self) -> None:
        if self.provider is not None and self.provider not in TTS_PROVIDERS:
            raise ValueError(f"Proveedor TTS desconocido: {self.provider}")
        if self.voice_id is not None and not self.voice_id.strip():
            raise ValueError("El override de voz no puede estar vacío")
        if self.language is not None and not self.language.strip():
            raise ValueError("El override de idioma no puede estar vacío")
        for name, value in self.generation_options.items():
            if not isinstance(name, str) or isinstance(value, bool) or not isinstance(
                value, (int, float)
            ):
                raise ValueError("Las opciones TTS deben ser valores numéricos")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id() -> str:
    return str(uuid4())


def _valid_uuid(value: str, label: str) -> None:
    try:
        UUID(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label} debe ser un UUID válido") from exc


def validate_relative_path(value: str | None) -> None:
    if not value:
        return
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError("Las rutas de audio deben ser relativas y portables")


def _validate_sha256(value: str, label: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{label} debe ser un SHA-256 hexadecimal")


@dataclass(frozen=True)
class HumanRecording:
    """Durable, portable metadata for one externally recorded audio file."""

    original_filename: str
    original_relative_path: str
    normalized_relative_path: str
    media_type: str
    original_sha256: str
    normalized_sha256: str
    duration_seconds: float
    original_sample_rate: int
    original_channels: int
    normalized_sample_rate: int
    normalized_channels: int
    imported_at: str
    original_size_bytes: int
    original_codec: str
    written_text_sha256: str

    @classmethod
    def from_dict(cls, data: object) -> HumanRecording | None:
        if not isinstance(data, dict):
            return None
        return cls(
            original_filename=str(data.get("original_filename", "")),
            original_relative_path=str(data.get("original_relative_path", "")),
            normalized_relative_path=str(data.get("normalized_relative_path", "")),
            media_type=str(data.get("media_type", "application/octet-stream")),
            original_sha256=str(data.get("original_sha256", "")),
            normalized_sha256=str(data.get("normalized_sha256", "")),
            duration_seconds=float(data.get("duration_seconds", 0)),
            original_sample_rate=int(data.get("original_sample_rate", 0)),
            original_channels=int(data.get("original_channels", 0)),
            normalized_sample_rate=int(data.get("normalized_sample_rate", 0)),
            normalized_channels=int(data.get("normalized_channels", 0)),
            imported_at=str(data.get("imported_at", "")),
            original_size_bytes=int(data.get("original_size_bytes", 0)),
            original_codec=str(data.get("original_codec", "")),
            written_text_sha256=str(data.get("written_text_sha256", "")),
        )

    def validate(self) -> None:
        if (
            not self.original_filename
            or self.original_filename in {".", ".."}
            or "/" in self.original_filename
            or "\\" in self.original_filename
            or "\x00" in self.original_filename
        ):
            raise ValueError("El nombre original de la grabación no es válido")
        validate_relative_path(self.original_relative_path)
        validate_relative_path(self.normalized_relative_path)
        if not PurePosixPath(self.original_relative_path).is_relative_to(
            PurePosixPath("audio/human/original")
        ):
            raise ValueError("La grabación original debe estar en audio/human/original")
        if not PurePosixPath(self.normalized_relative_path).is_relative_to(
            PurePosixPath("audio/human/normalized")
        ):
            raise ValueError("La grabación normalizada debe estar en audio/human/normalized")
        is_partial = self.original_relative_path.endswith(
            ".partial"
        ) or self.normalized_relative_path.endswith(".partial")
        if is_partial:
            raise ValueError("Una grabación activa no puede referenciar archivos .partial")
        if not self.media_type.startswith("audio/"):
            raise ValueError("El tipo de medio de la grabación debe ser audio")
        _validate_sha256(self.original_sha256, "original_sha256")
        _validate_sha256(self.normalized_sha256, "normalized_sha256")
        _validate_sha256(self.written_text_sha256, "written_text_sha256")
        if self.duration_seconds <= 0:
            raise ValueError("La grabación humana necesita una duración positiva")
        if self.original_sample_rate <= 0 or self.original_channels <= 0:
            raise ValueError("El formato original de la grabación no es válido")
        if self.normalized_sample_rate != 48_000 or self.normalized_channels != 1:
            raise ValueError("La grabación normalizada debe ser mono a 48000 Hz")
        if self.original_size_bytes <= 0:
            raise ValueError("La grabación humana no puede estar vacía")
        if not self.original_codec or not self.imported_at:
            raise ValueError("Los metadatos de la grabación están incompletos")


@dataclass(frozen=True)
class AmbientTrack:
    """One portable project-level background track and its mix policy."""

    enabled: bool
    original_filename: str
    original_relative_path: str
    normalized_relative_path: str
    original_sha256: str
    normalized_sha256: str
    duration_seconds: float
    loop_mode: AmbientLoopMode
    start_offset_seconds: float
    gain_db: float
    ducking_enabled: bool
    ducking_reduction_db: float
    attack_ms: float
    release_ms: float
    fade_in_seconds: float
    fade_out_seconds: float
    limiter_enabled: bool
    crossfade_seconds: float
    media_type: str
    original_size_bytes: int
    original_codec: str
    original_sample_rate: int
    original_channels: int
    imported_at: str

    @classmethod
    def from_dict(cls, data: object) -> AmbientTrack | None:
        if not isinstance(data, dict):
            return None
        return cls(
            enabled=bool(data.get("enabled", True)),
            original_filename=str(data.get("original_filename", "")),
            original_relative_path=str(data.get("original_relative_path", "")),
            normalized_relative_path=str(data.get("normalized_relative_path", "")),
            original_sha256=str(data.get("original_sha256", "")),
            normalized_sha256=str(data.get("normalized_sha256", "")),
            duration_seconds=float(data.get("duration_seconds", 0)),
            loop_mode=str(data.get("loop_mode", "loop")),  # type: ignore[arg-type]
            start_offset_seconds=float(data.get("start_offset_seconds", 0)),
            gain_db=float(data.get("gain_db", DEFAULT_AMBIENT_GAIN_DB)),
            ducking_enabled=bool(data.get("ducking_enabled", True)),
            ducking_reduction_db=float(
                data.get("ducking_reduction_db", DEFAULT_DUCKING_REDUCTION_DB)
            ),
            attack_ms=float(data.get("attack_ms", DEFAULT_DUCKING_ATTACK_MS)),
            release_ms=float(data.get("release_ms", DEFAULT_DUCKING_RELEASE_MS)),
            fade_in_seconds=float(
                data.get("fade_in_seconds", DEFAULT_AMBIENT_FADE_SECONDS)
            ),
            fade_out_seconds=float(
                data.get("fade_out_seconds", DEFAULT_AMBIENT_FADE_SECONDS)
            ),
            limiter_enabled=bool(data.get("limiter_enabled", True)),
            crossfade_seconds=float(
                data.get("crossfade_seconds", DEFAULT_AMBIENT_CROSSFADE_SECONDS)
            ),
            media_type=str(data.get("media_type", "application/octet-stream")),
            original_size_bytes=int(data.get("original_size_bytes", 0)),
            original_codec=str(data.get("original_codec", "")),
            original_sample_rate=int(data.get("original_sample_rate", 0)),
            original_channels=int(data.get("original_channels", 0)),
            imported_at=str(data.get("imported_at", "")),
        )

    def validate(self) -> None:
        if (
            not self.original_filename
            or self.original_filename in {".", ".."}
            or "/" in self.original_filename
            or "\\" in self.original_filename
            or "\x00" in self.original_filename
        ):
            raise ValueError("El nombre original de la pista ambiental no es válido")
        validate_relative_path(self.original_relative_path)
        validate_relative_path(self.normalized_relative_path)
        if not PurePosixPath(self.original_relative_path).is_relative_to(
            PurePosixPath("audio/ambient/original")
        ):
            raise ValueError("La pista original debe estar en audio/ambient/original")
        if not PurePosixPath(self.normalized_relative_path).is_relative_to(
            PurePosixPath("audio/ambient/normalized")
        ):
            raise ValueError("La pista normalizada debe estar en audio/ambient/normalized")
        if self.original_relative_path.endswith(".partial") or (
            self.normalized_relative_path.endswith(".partial")
        ):
            raise ValueError("Una pista ambiental activa no puede usar archivos .partial")
        _validate_sha256(self.original_sha256, "original_sha256")
        _validate_sha256(self.normalized_sha256, "normalized_sha256")
        if self.duration_seconds <= 0:
            raise ValueError("La pista ambiental necesita una duración positiva")
        if self.loop_mode not in AMBIENT_LOOP_MODES:
            raise ValueError(f"Modo de pista ambiental desconocido: {self.loop_mode}")
        if self.start_offset_seconds < 0:
            raise ValueError("El inicio de la pista ambiental no puede ser negativo")
        if not MIN_AMBIENT_GAIN_DB <= self.gain_db <= MAX_AMBIENT_GAIN_DB:
            raise ValueError("La ganancia ambiental debe estar entre -36 y -12 dB")
        if not 0 <= self.ducking_reduction_db <= 36:
            raise ValueError("La reducción de ducking debe estar entre 0 y 36 dB")
        if not 0.01 <= self.attack_ms <= 2000:
            raise ValueError("Attack debe estar entre 0.01 y 2000 ms")
        if not 0.01 <= self.release_ms <= 9000:
            raise ValueError("Release debe estar entre 0.01 y 9000 ms")
        if not 0 <= self.fade_in_seconds <= 30 or not 0 <= self.fade_out_seconds <= 30:
            raise ValueError("Los fades deben estar entre 0 y 30 segundos")
        if not 0 <= self.crossfade_seconds <= 10:
            raise ValueError("El crossfade debe estar entre 0 y 10 segundos")
        if not self.media_type.startswith("audio/"):
            raise ValueError("El tipo de medio ambiental debe ser audio")
        if self.original_size_bytes <= 0:
            raise ValueError("La pista ambiental no puede estar vacía")
        if self.original_sample_rate <= 0 or self.original_channels <= 0:
            raise ValueError("El formato original de la pista ambiental no es válido")
        if not self.original_codec or not self.imported_at:
            raise ValueError("Los metadatos de la pista ambiental están incompletos")


@dataclass
class SpeakerProfile:
    speaker_id: str
    name: str
    model_id: str
    model_label: str
    color_key: str = "accent"
    enabled: bool = True
    tts: SpeakerTTSConfig | None = None

    @classmethod
    def create(
        cls,
        name: str,
        model_id: str = "",
        model_label: str = "",
        color_key: str = "accent",
        *,
        tts: SpeakerTTSConfig | None = None,
    ) -> SpeakerProfile:
        config = tts or SpeakerTTSConfig(
            provider="speechnote",
            voice_id=model_id,
            voice_label=model_label,
        )
        return cls(new_id(), name.strip(), model_id, model_label, color_key, True, config)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpeakerProfile:
        model_id = str(data.get("model_id", ""))
        model_label = str(data.get("model_label", ""))
        return cls(
            speaker_id=str(data["speaker_id"]),
            name=str(data.get("name", "")),
            model_id=model_id,
            model_label=model_label,
            color_key=str(data.get("color_key", "accent")),
            enabled=bool(data.get("enabled", True)),
            tts=SpeakerTTSConfig.from_dict(
                data.get("tts"),
                legacy_voice_id=model_id,
                legacy_voice_label=model_label,
            ),
        )

    @property
    def tts_config(self) -> SpeakerTTSConfig:
        if self.tts is None:
            self.tts = SpeakerTTSConfig(
                provider="speechnote",
                voice_id=self.model_id,
                voice_label=self.model_label,
            )
        return self.tts

    def validate(self) -> None:
        _valid_uuid(self.speaker_id, "speaker_id")
        if not self.name.strip():
            raise ValueError("Cada hablante necesita un nombre")
        self.tts_config.validate()


@dataclass
class Utterance:
    utterance_id: str
    order: int
    speaker_id: str
    text: str = ""
    audio_relative_path: str | None = None
    duration_seconds: float | None = None
    sha256: str | None = None
    status: str = "draft"
    error_message: str | None = None
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    tts_override: UtteranceTTSOverride | None = None
    audio_fingerprint: str | None = None
    use_pronunciation_engine: bool = True
    manual_spoken_text_override: str | None = None
    utterance_rules: list[PronunciationRule] = field(default_factory=list)
    spoken_text: str | None = None
    written_text_hash: str | None = None
    spoken_text_hash: str | None = None
    pronunciation_rules_hash: str | None = None
    pronunciation_engine_version: str | None = None
    applied_pronunciation_rule_ids: list[str] = field(default_factory=list)
    pronunciation_warnings: list[dict[str, Any]] = field(default_factory=list)
    audio_source_kind: AudioSourceKind = "speechnote"
    human_recording: HumanRecording | None = None

    @classmethod
    def create(cls, order: int, speaker_id: str, text: str = "") -> Utterance:
        return cls(new_id(), order, speaker_id, text)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Utterance:
        fields = set(cls.__dataclass_fields__)
        values = {key: value for key, value in data.items() if key in fields}
        if "text" not in values and "written_text" in data:
            values["text"] = str(data["written_text"])
        values["tts_override"] = UtteranceTTSOverride.from_dict(data.get("tts_override"))
        values["human_recording"] = HumanRecording.from_dict(data.get("human_recording"))
        values["utterance_rules"] = [
            PronunciationRule.from_dict(item, expected_scope="utterance")
            for item in data.get("utterance_rules", [])
            if isinstance(item, dict)
        ]
        return cls(**values)

    def validate(self) -> None:
        _valid_uuid(self.utterance_id, "utterance_id")
        _valid_uuid(self.speaker_id, "speaker_id")
        if self.order < 1:
            raise ValueError("El orden de una intervención debe ser positivo")
        if self.status not in UTTERANCE_STATES:
            raise ValueError(f"Estado de intervención desconocido: {self.status}")
        if self.duration_seconds is not None and self.duration_seconds < 0:
            raise ValueError("La duración no puede ser negativa")
        validate_relative_path(self.audio_relative_path)
        if self.audio_source_kind not in AUDIO_SOURCE_KINDS:
            raise ValueError(f"Origen de audio desconocido: {self.audio_source_kind}")
        if self.human_recording is not None:
            self.human_recording.validate()
            if (
                self.audio_source_kind == "human_recording"
                and self.audio_relative_path != self.human_recording.normalized_relative_path
            ):
                raise ValueError("El segmento activo no coincide con la grabación normalizada")
        if self.tts_override is not None:
            self.tts_override.validate()
        for rule in self.utterance_rules:
            rule.validate()
            if rule.scope != "utterance":
                raise ValueError("Las reglas de intervención necesitan alcance utterance")

    def mark_stale(self) -> None:
        if self.audio_source_kind == "human_recording":
            self.error_message = None
            self.updated_at = utc_now()
            return
        if self.audio_relative_path or self.status == "ready":
            self.status = "stale"
        elif self.status != "generating":
            self.status = "draft"
        self.error_message = None
        self.updated_at = utc_now()


@dataclass
class DialogueProject:
    schema_version: int
    project_id: str
    title: str
    description: str
    language: str
    pause_ms: int
    speakers: list[SpeakerProfile]
    utterances: list[Utterance]
    created_at: str
    updated_at: str
    pronunciation_profile: PronunciationProfile = field(
        default_factory=PronunciationProfile
    )
    pronunciation_rules: list[PronunciationRule] = field(default_factory=list)
    ambient_track: AmbientTrack | None = None

    @classmethod
    def new(cls, title: str = "Diálogo sin título") -> DialogueProject:
        now = utc_now()
        professor = SpeakerProfile.create(
            "Profesor",
            "es_piper_mx_claude_high",
            "Español mexicano · Piper Claude High",
            "professor",
        )
        student = SpeakerProfile.create(
            "Estudiante",
            "es_piper_es_sharvard_medium_1",
            "Español · Piper Sharvard Medium Female",
            "student",
        )
        return cls(
            schema_version=SCHEMA_VERSION,
            project_id=new_id(),
            title=title,
            description="",
            language="es-MX",
            pause_ms=650,
            speakers=[professor, student],
            utterances=[Utterance.create(1, professor.speaker_id)],
            created_at=now,
            updated_at=now,
            pronunciation_profile=PronunciationProfile.for_language("es-MX"),
        )

    @classmethod
    def sample(cls) -> DialogueProject:
        project = cls.new("Cómo aprende una red neuronal")
        professor, student = project.speakers
        project.description = "Diálogo breve de ejemplo para comprobar las voces."
        project.utterances = [
            Utterance.create(
                1,
                professor.speaker_id,
                "Hoy estudiaremos cómo aprende una red neuronal artificial.",
            ),
            Utterance.create(
                2,
                student.speaker_id,
                "¿El aprendizaje consiste únicamente en modificar los pesos de la red?",
            ),
            Utterance.create(
                3,
                professor.speaker_id,
                "No solamente. También se modifican los sesgos para reducir la función de pérdida.",
            ),
        ]
        project.touch()
        return project

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DialogueProject:
        version = int(data.get("schema_version", 1))
        if version > SCHEMA_VERSION:
            raise ValueError(
                "El proyecto usa schema_version "
                f"{version}; esta versión admite hasta {SCHEMA_VERSION}"
            )
        speakers = [SpeakerProfile.from_dict(item) for item in data.get("speakers", [])]
        utterances = [Utterance.from_dict(item) for item in data.get("utterances", [])]
        project = cls(
            schema_version=SCHEMA_VERSION,
            project_id=data["project_id"],
            title=data.get("title", "Diálogo sin título"),
            description=data.get("description", ""),
            language=data.get("language", "es-MX"),
            pause_ms=int(data.get("pause_ms", 650)),
            speakers=speakers,
            utterances=utterances,
            created_at=data.get("created_at", utc_now()),
            updated_at=data.get("updated_at", utc_now()),
            pronunciation_profile=PronunciationProfile.from_dict(
                data.get("pronunciation_profile"),
                fallback_language=str(data.get("language", "es-MX")),
            ),
            pronunciation_rules=[
                PronunciationRule.from_dict(item, expected_scope="project")
                for item in data.get("pronunciation_rules", [])
                if isinstance(item, dict)
            ],
            ambient_track=AmbientTrack.from_dict(data.get("ambient_track")),
        )
        if version < 2:
            for utterance in project.utterances:
                utterance.audio_source_kind = effective_tts_config(project, utterance).provider
        project.validate()
        return project

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for speaker in data["speakers"]:
            tts = speaker.get("tts")
            if isinstance(tts, dict) and tts.get("instruction_text") is None:
                tts.pop("instruction_text", None)
        for utterance in data["utterances"]:
            utterance["written_text"] = utterance["text"]
            override = utterance.get("tts_override")
            if override is None:
                utterance.pop("tts_override", None)
            elif isinstance(override, dict):
                for key in ("provider", "voice_id", "language", "instruction_text"):
                    if override.get(key) is None:
                        override.pop(key, None)
                if not override.get("generation_options"):
                    override.pop("generation_options", None)
            if utterance.get("audio_fingerprint") is None:
                utterance.pop("audio_fingerprint", None)
        return data

    def touch(self) -> None:
        self.updated_at = utc_now()

    def normalize_order(self) -> None:
        for index, utterance in enumerate(self.utterances, start=1):
            utterance.order = index
        self.touch()

    def speaker(self, speaker_id: str) -> SpeakerProfile:
        for speaker in self.speakers:
            if speaker.speaker_id == speaker_id:
                return speaker
        raise ValueError("La intervención referencia un hablante inexistente")

    def validate(self, *, require_utterance: bool = False) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"schema_version no soportada: {self.schema_version}")
        _valid_uuid(self.project_id, "project_id")
        if not self.speakers:
            raise ValueError("El proyecto necesita al menos un hablante")
        if not 0 <= self.pause_ms <= 5000:
            raise ValueError("pause_ms debe estar entre 0 y 5000")
        for speaker in self.speakers:
            speaker.validate()
        known_speakers = {speaker.speaker_id for speaker in self.speakers}
        expected_orders = list(range(1, len(self.utterances) + 1))
        if [item.order for item in self.utterances] != expected_orders:
            raise ValueError("El orden de las intervenciones debe ser consecutivo")
        for utterance in self.utterances:
            utterance.validate()
            if utterance.speaker_id not in known_speakers:
                raise ValueError("Una intervención referencia un hablante inexistente")
        self.pronunciation_profile.validate()
        for rule in self.pronunciation_rules:
            rule.validate()
            if rule.scope != "project":
                raise ValueError("Las reglas del proyecto necesitan alcance project")
        if self.ambient_track is not None:
            self.ambient_track.validate()
        if require_utterance and not self.utterances:
            raise ValueError("Se necesita al menos una intervención para exportar")


def effective_tts_config(
    project: DialogueProject, utterance: Utterance
) -> SpeakerTTSConfig:
    """Resolve a durable character configuration plus an optional utterance override."""
    base = project.speaker(utterance.speaker_id).tts_config
    override = utterance.tts_override
    if override is None:
        return SpeakerTTSConfig(
            provider=base.provider,
            voice_id=base.voice_id,
            voice_label=base.voice_label,
            language=base.language,
            generation_options=dict(base.generation_options),
            instruction_text=base.instruction_text,
        )
    options = dict(base.generation_options)
    options.update(override.generation_options)
    return SpeakerTTSConfig(
        provider=override.provider or base.provider,
        voice_id=override.voice_id or base.voice_id,
        voice_label=(
            override.voice_id.replace("_", " ").title()
            if override.voice_id
            else base.voice_label
        ),
        language=override.language or base.language,
        generation_options=options,
        instruction_text=(
            override.instruction_text
            if override.instruction_text is not None
            else base.instruction_text
        ),
    )
