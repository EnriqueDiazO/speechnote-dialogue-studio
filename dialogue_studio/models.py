"""Portable domain models for dialogue projects."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any
from uuid import UUID, uuid4

from .models_support import is_valid_provider_id
from .pronunciation import PronunciationProfile, PronunciationRule
from .video_models import (
    WAVE_STYLES,
    VideoSettings,
    WaveOverride,
    validate_color,
    visual_defaults_from_legacy,
)
from .voice_profiles import VoiceProfile

SCHEMA_VERSION = 4
UTTERANCE_STATES = {"draft", "generating", "ready", "error", "stale"}
RECOVERABLE_SYNTHESIS_MESSAGE = (
    "La síntesis anterior no terminó. Puedes editar o regenerar esta intervención."
)
# These remain the built-in choices, while persistence accepts any stable registry ID.
TTSProvider = str
TTS_PROVIDERS = {"speechnote", "qwen", "kitten"}
AudioSourceKind = str
AUDIO_SOURCE_KINDS = {"speechnote", "qwen", "kitten", "human_recording"}


def is_valid_audio_source_kind(source_kind: str) -> bool:
    return source_kind == "human_recording" or is_valid_provider_id(source_kind)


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
    model_id: str | None = None
    speed: float | None = None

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
            provider=str(data.get("provider", "speechnote")),
            voice_id=str(data.get("voice_id", legacy_voice_id)),
            voice_label=str(data.get("voice_label", legacy_voice_label)),
            language=str(data.get("language", "auto")),
            generation_options=dict(data.get("generation_options", {})),
            instruction_text=(
                str(data["instruction_text"]) if data.get("instruction_text") else None
            ),
            model_id=(str(data["model_id"]) if data.get("model_id") else None),
            speed=(float(data["speed"]) if data.get("speed") is not None else None),
        )

    def validate(self) -> None:
        if not is_valid_provider_id(self.provider):
            raise ValueError(f"Identificador de proveedor TTS no válido: {self.provider}")
        if not self.language.strip():
            raise ValueError("La configuración TTS necesita un idioma")
        if self.model_id is not None and not self.model_id.strip():
            raise ValueError("El modelo TTS no puede estar vacío")
        if self.speed is not None and not 0.5 <= self.speed <= 2.0:
            raise ValueError("La velocidad TTS debe estar entre 0,5 y 2,0")
        for name, value in self.generation_options.items():
            if (
                not isinstance(name, str)
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):
                raise ValueError("Las opciones TTS deben ser valores numéricos")


@dataclass
class UtteranceTTSOverride:
    provider: TTSProvider | None = None
    voice_id: str | None = None
    language: str | None = None
    generation_options: dict[str, int | float] = field(default_factory=dict)
    instruction_text: str | None = None
    model_id: str | None = None
    speed: float | None = None

    @classmethod
    def from_dict(cls, data: object) -> UtteranceTTSOverride | None:
        if not isinstance(data, dict):
            return None
        override = cls(
            provider=(str(data["provider"]) if data.get("provider") else None),
            voice_id=(str(data["voice_id"]) if data.get("voice_id") else None),
            language=(str(data["language"]) if data.get("language") else None),
            generation_options=dict(data.get("generation_options", {})),
            instruction_text=(
                str(data["instruction_text"]) if data.get("instruction_text") else None
            ),
            model_id=(str(data["model_id"]) if data.get("model_id") else None),
            speed=(float(data["speed"]) if data.get("speed") is not None else None),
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
                self.model_id,
                self.speed,
            )
        )

    def validate(self) -> None:
        if self.provider is not None and not is_valid_provider_id(self.provider):
            raise ValueError(f"Identificador de proveedor TTS no válido: {self.provider}")
        if self.voice_id is not None and not self.voice_id.strip():
            raise ValueError("El override de voz no puede estar vacío")
        if self.model_id is not None and not self.model_id.strip():
            raise ValueError("El override de modelo no puede estar vacío")
        if self.speed is not None and not 0.5 <= self.speed <= 2.0:
            raise ValueError("La velocidad TTS debe estar entre 0,5 y 2,0")
        if self.language is not None and not self.language.strip():
            raise ValueError("El override de idioma no puede estar vacío")
        for name, value in self.generation_options.items():
            if (
                not isinstance(name, str)
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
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
class SynthesisProvenance:
    """Durable description of the request and normalized synthesized artifact."""

    source_kind: str
    provider_id: str
    model_id: str | None
    voice_id: str | None
    language: str | None
    speed: float | None
    pitch: float | None
    emotion: str | None
    instruction_text: str | None
    sampling_options: dict[str, int | float]
    provider_options: dict[str, Any]
    effective_text_sha256: str
    synthesis_key: str
    identity_version: int
    generated_at: str
    audio_sha256: str
    audio_codec: str
    sample_rate: int
    channels: int
    duration_seconds: float

    @classmethod
    def from_dict(cls, data: object) -> SynthesisProvenance | None:
        if not isinstance(data, dict):
            return None
        return cls(
            source_kind=str(data.get("source_kind", "synthesized")),
            provider_id=str(data.get("provider_id", "")),
            model_id=str(data["model_id"]) if data.get("model_id") is not None else None,
            voice_id=str(data["voice_id"]) if data.get("voice_id") is not None else None,
            language=str(data["language"]) if data.get("language") is not None else None,
            speed=float(data["speed"]) if data.get("speed") is not None else None,
            pitch=float(data["pitch"]) if data.get("pitch") is not None else None,
            emotion=str(data["emotion"]) if data.get("emotion") is not None else None,
            instruction_text=(
                str(data["instruction_text"]) if data.get("instruction_text") is not None else None
            ),
            sampling_options=dict(data.get("sampling_options", {})),
            provider_options=dict(data.get("provider_options", {})),
            effective_text_sha256=str(data.get("effective_text_sha256", "")),
            synthesis_key=str(data.get("synthesis_key", "")),
            identity_version=int(data.get("identity_version", 0)),
            generated_at=str(data.get("generated_at", "")),
            audio_sha256=str(data.get("audio_sha256", "")),
            audio_codec=str(data.get("audio_codec", "")),
            sample_rate=int(data.get("sample_rate", 0)),
            channels=int(data.get("channels", 0)),
            duration_seconds=float(data.get("duration_seconds", 0)),
        )

    def validate(self) -> None:
        from .synthesis_identity import canonicalize_identity_value

        if self.source_kind != "synthesized":
            raise ValueError("Provenance TTS necesita source_kind synthesized")
        if not is_valid_provider_id(self.provider_id):
            raise ValueError("Provenance contiene un provider_id no válido")
        _validate_sha256(self.effective_text_sha256, "effective_text_sha256")
        _validate_sha256(self.synthesis_key, "synthesis_key")
        _validate_sha256(self.audio_sha256, "audio_sha256")
        if self.identity_version < 1 or not self.generated_at:
            raise ValueError("Provenance de síntesis incompleta")
        if not self.audio_codec or self.sample_rate <= 0 or self.channels <= 0:
            raise ValueError("Formato de audio de provenance no válido")
        if self.duration_seconds <= 0:
            raise ValueError("Provenance necesita una duración positiva")
        for name, value in self.sampling_options.items():
            if (
                not isinstance(name, str)
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):
                raise ValueError("Sampling de provenance no válido")
        canonicalize_identity_value(self.provider_options)


@dataclass(frozen=True)
class LastSynthesisAttempt:
    """Last operation outcome, independent from the current audio artifact state."""

    status: str
    attempted_at: str
    synthesis_key: str | None
    cache_status: str
    error_code: str | None = None
    error_message: str | None = None

    @classmethod
    def from_dict(cls, data: object) -> LastSynthesisAttempt | None:
        if not isinstance(data, dict):
            return None
        return cls(
            status=str(data.get("status", "")),
            attempted_at=str(data.get("attempted_at", "")),
            synthesis_key=(
                str(data["synthesis_key"]) if data.get("synthesis_key") is not None else None
            ),
            cache_status=str(data.get("cache_status", "")),
            error_code=str(data["error_code"]) if data.get("error_code") else None,
            error_message=(str(data["error_message"]) if data.get("error_message") else None),
        )

    def validate(self) -> None:
        if self.status not in {"success", "error"}:
            raise ValueError("Estado de último intento desconocido")
        if self.cache_status not in {"current", "hit", "miss", "force"}:
            raise ValueError("Estado de caché del último intento desconocido")
        if not self.attempted_at:
            raise ValueError("El último intento necesita timestamp")
        if self.synthesis_key is not None:
            _validate_sha256(self.synthesis_key, "synthesis_key del último intento")
        if self.status == "error" and not self.error_message:
            raise ValueError("Un intento fallido necesita mensaje")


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


@dataclass
class SpeakerProfile:
    speaker_id: str
    name: str
    model_id: str
    model_label: str
    color_key: str = "accent"
    enabled: bool = True
    tts: SpeakerTTSConfig | None = None
    voice_profile_id: str | None = None
    visual_color: str = "#2196F3"
    video_background_color: str | None = None
    default_video_relative_path: str | None = None
    wave_override: WaveOverride | None = None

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
        return cls(
            new_id(),
            name.strip(),
            model_id,
            model_label,
            color_key,
            True,
            config,
            visual_color=visual_defaults_from_legacy(color_key),
        )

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
            voice_profile_id=(
                str(data["voice_profile_id"]) if data.get("voice_profile_id") is not None else None
            ),
            visual_color=str(
                data.get(
                    "visual_color",
                    visual_defaults_from_legacy(str(data.get("color_key", "accent"))),
                )
            ),
            default_video_relative_path=data.get("default_video_relative_path"),
            video_background_color=data.get("video_background_color"),
            wave_override=WaveOverride.from_dict(data.get("wave_override")),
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
        if self.voice_profile_id is not None:
            _valid_uuid(self.voice_profile_id, "voice_profile_id")
        self.tts_config.validate()
        validate_color(self.visual_color)
        if self.video_background_color is not None:
            validate_color(self.video_background_color)
        validate_relative_path(self.default_video_relative_path)
        if self.wave_override is not None:
            self.wave_override.validate()


@dataclass(frozen=True)
class UtteranceVideo:
    """An individual export and the revisions of its WAV and visual settings."""

    relative_path: str
    source_audio_version: str
    visual_version: str
    style: str
    color: str

    @classmethod
    def from_dict(cls, data: object) -> UtteranceVideo | None:
        if not isinstance(data, dict):
            return None
        return cls(**{name: data.get(name, "") for name in cls.__dataclass_fields__})

    def validate(self, *, extension: str = ".mp4") -> None:
        validate_relative_path(self.relative_path)
        if not self.relative_path.startswith("exports/") or not self.relative_path.endswith(
            extension
        ):
            raise ValueError(f"El video individual {extension} debe estar dentro de exports/")
        _validate_sha256(self.source_audio_version, "source_audio_version")
        _validate_sha256(self.visual_version, "visual_version")
        if self.style not in WAVE_STYLES:
            raise ValueError("Estilo de video desconocido")
        validate_color(self.color)


@dataclass(frozen=True)
class LabTake:
    source_sha256: str
    sha256: str
    frames: int
    recipe: dict[str, Any]

    def __post_init__(self):
        for digest in (self.source_sha256, self.sha256):
            if not isinstance(digest, str):
                raise ValueError("Huella de Voice Lab inválida")
            _validate_sha256(digest, "Voice Lab")
        if type(self.frames) is not int or self.frames <= 0 or not isinstance(self.recipe, dict):
            raise ValueError("Variante de Voice Lab inválida")

    @property
    def relative_path(self) -> str:
        return f"audio/voice-lab/{self.sha256}.wav"

    @classmethod
    def from_dict(cls, data):
        if data is None:
            return None
        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError("Variante de Voice Lab inválida") from exc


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
    synthesis_provenance: SynthesisProvenance | None = None
    last_synthesis_attempt: LastSynthesisAttempt | None = None
    video_mode: str = "speaker"
    video_relative_path: str | None = None
    wave_override: WaveOverride | None = None
    approved_audio_sha256: str | None = None
    video: UtteranceVideo | None = None
    video_webm: UtteranceVideo | None = None
    video_background_color: str | None = None
    video_show_name: bool | None = None
    video_show_subtitle: bool | None = None
    lab_take: LabTake | None = None
    pause_after_ms: int | None = None

    def gap_ms(self, default: int) -> int:
        return default if self.pause_after_ms is None else self.pause_after_ms

    @property
    def playback_seconds(self) -> float | None:
        from .audio import MASTER_SAMPLE_RATE

        return self.lab_take.frames / MASTER_SAMPLE_RATE if self.lab_take else self.duration_seconds

    @classmethod
    def create(cls, order: int, speaker_id: str, text: str = "") -> Utterance:
        return cls(new_id(), order, speaker_id, text)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Utterance:
        fields = set(cls.__dataclass_fields__)
        values = {key: value for key, value in data.items() if key in fields}
        if "text" not in values and "written_text" in data:
            values["text"] = str(data["written_text"])
        values["lab_take"] = LabTake.from_dict(data.get("lab_take"))
        values["tts_override"] = UtteranceTTSOverride.from_dict(data.get("tts_override"))
        values["human_recording"] = HumanRecording.from_dict(data.get("human_recording"))
        values["synthesis_provenance"] = SynthesisProvenance.from_dict(
            data.get("synthesis_provenance")
        )
        values["last_synthesis_attempt"] = LastSynthesisAttempt.from_dict(
            data.get("last_synthesis_attempt")
        )
        values["wave_override"] = WaveOverride.from_dict(data.get("wave_override"))
        values["video"] = UtteranceVideo.from_dict(data.get("video"))
        values["video_webm"] = UtteranceVideo.from_dict(data.get("video_webm"))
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
        if self.pause_after_ms is not None and (
            type(self.pause_after_ms) is not int or not 0 <= self.pause_after_ms <= 5000
        ):
            raise ValueError("Pausa de intervención inválida")
        validate_relative_path(self.audio_relative_path)
        if not is_valid_audio_source_kind(self.audio_source_kind):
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
        if self.synthesis_provenance is not None:
            self.synthesis_provenance.validate()
        if self.last_synthesis_attempt is not None:
            self.last_synthesis_attempt.validate()
        if self.video_mode not in {"speaker", "custom", "none"}:
            raise ValueError("Modo de video de intervención no válido")
        validate_relative_path(self.video_relative_path)
        if self.video_mode == "custom" and not self.video_relative_path:
            raise ValueError("La intervención necesita un video propio")
        if self.wave_override is not None:
            self.wave_override.validate()
        if self.approved_audio_sha256 is not None:
            _validate_sha256(self.approved_audio_sha256, "approved_audio_sha256")
        if self.video is not None:
            self.video.validate()
        if self.video_webm is not None:
            self.video_webm.validate(extension=".webm")
        if self.video_background_color is not None:
            validate_color(self.video_background_color)
        for value in (self.video_show_name, self.video_show_subtitle):
            if value is not None and not isinstance(value, bool):
                raise ValueError("La visibilidad de título y subtítulo debe ser booleana")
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
    pronunciation_profile: PronunciationProfile = field(default_factory=PronunciationProfile)
    pronunciation_rules: list[PronunciationRule] = field(default_factory=list)
    voice_profiles: list[VoiceProfile] = field(default_factory=list)
    video_settings: VideoSettings = field(default_factory=VideoSettings)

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
        raw_utterances = data.get("utterances", [])
        utterances = [Utterance.from_dict(item) for item in raw_utterances]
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
            voice_profiles=[
                VoiceProfile.from_dict(item)
                for item in data.get("voice_profiles", [])
                if isinstance(item, dict)
            ],
            video_settings=VideoSettings.from_dict(data.get("video_settings")),
        )
        for utterance, raw in zip(utterances, raw_utterances, strict=True):
            if "audio_source_kind" not in raw:
                utterance.audio_source_kind = effective_tts_config(project, utterance).provider
        if version < 3:
            for utterance in project.utterances:
                if utterance.audio_source_kind == "human_recording":
                    if utterance.human_recording is not None:
                        utterance.status = "ready"
                    continue
                # A legacy synthesized artifact has no request provenance, so it is
                # preserved but cannot be asserted READY.
                if utterance.audio_relative_path:
                    utterance.status = "stale"
                elif utterance.status == "ready":
                    utterance.status = "draft"
        project.validate()
        return project

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for profile in data["voice_profiles"]:
            if profile["lab"] is None:
                profile.pop("lab")
        for speaker in data["speakers"]:
            tts = speaker.get("tts")
            if isinstance(tts, dict) and tts.get("instruction_text") is None:
                tts.pop("instruction_text", None)
            if isinstance(tts, dict) and tts.get("model_id") is None:
                tts.pop("model_id", None)
            if isinstance(tts, dict) and tts.get("speed") is None:
                tts.pop("speed", None)
            if speaker.get("voice_profile_id") is None:
                speaker.pop("voice_profile_id", None)
            if speaker.get("wave_override") is None:
                speaker.pop("wave_override", None)
            if speaker.get("video_background_color") is None:
                speaker.pop("video_background_color", None)
        for utterance in data["utterances"]:
            utterance["written_text"] = utterance["text"]
            override = utterance.get("tts_override")
            if override is None:
                utterance.pop("tts_override", None)
            elif isinstance(override, dict):
                for key in (
                    "provider",
                    "voice_id",
                    "language",
                    "instruction_text",
                    "model_id",
                    "speed",
                ):
                    if override.get(key) is None:
                        override.pop(key, None)
                if not override.get("generation_options"):
                    override.pop("generation_options", None)
            if utterance.get("audio_fingerprint") is None:
                utterance.pop("audio_fingerprint", None)
            if utterance.get("synthesis_provenance") is None:
                utterance.pop("synthesis_provenance", None)
            if utterance.get("last_synthesis_attempt") is None:
                utterance.pop("last_synthesis_attempt", None)
            for key in (
                "wave_override",
                "approved_audio_sha256",
                "video",
                "video_webm",
                "video_background_color",
                "video_show_name",
                "video_show_subtitle",
                "lab_take",
                "pause_after_ms",
            ):
                if utterance.get(key) is None:
                    utterance.pop(key, None)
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

    def voice_profile(self, profile_id: str) -> VoiceProfile:
        for profile in self.voice_profiles:
            if profile.profile_id == profile_id:
                return profile
        raise ValueError("El hablante referencia un perfil de voz inexistente")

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
        profile_ids = [profile.profile_id for profile in self.voice_profiles]
        if len(profile_ids) != len(set(profile_ids)):
            raise ValueError("Los IDs de perfiles de voz deben ser únicos")
        for profile in self.voice_profiles:
            profile.validate()
        known_profiles = set(profile_ids)
        for speaker in self.speakers:
            if (
                speaker.voice_profile_id is not None
                and speaker.voice_profile_id not in known_profiles
            ):
                raise ValueError("Un hablante referencia un perfil de voz inexistente")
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
        self.video_settings.validate()
        if require_utterance and not self.utterances:
            raise ValueError("Se necesita al menos una intervención para exportar")


def effective_tts_config(project: DialogueProject, utterance: Utterance) -> SpeakerTTSConfig:
    """Resolve a durable character configuration plus an optional utterance override."""
    speaker = project.speaker(utterance.speaker_id)
    override = utterance.tts_override
    base = effective_speaker_tts_config(
        project, speaker, provider_id=override.provider if override else None
    )
    if override is None:
        return base
    options = dict(base.generation_options)
    options.update(override.generation_options)
    return SpeakerTTSConfig(
        provider=override.provider or base.provider,
        model_id=override.model_id or base.model_id,
        speed=override.speed if override.speed is not None else base.speed,
        voice_id=override.voice_id or base.voice_id,
        voice_label=(
            override.voice_id.replace("_", " ").title() if override.voice_id else base.voice_label
        ),
        language=override.language or base.language,
        generation_options=options,
        instruction_text=(
            override.instruction_text
            if override.instruction_text is not None
            else base.instruction_text
        ),
    )


def effective_speaker_tts_config(
    project: DialogueProject,
    speaker: SpeakerProfile,
    *,
    provider_id: str | None = None,
) -> SpeakerTTSConfig:
    """Use the assigned profile or direct settings for the requested provider."""

    base = speaker.tts_config
    if speaker.voice_profile_id is not None:
        profile = project.voice_profile(speaker.voice_profile_id)
        binding = profile.binding
        if binding is None:
            raise ValueError("El perfil asignado no tiene un binding explícito")
        if provider_id is None or binding.provider_id == provider_id:
            selection_id = binding.voice_id or binding.model_id or ""
            base = SpeakerTTSConfig(
                provider=binding.provider_id,
                model_id=binding.model_id if binding.provider_id == "kitten" else None,
                speed=binding.speed,
                voice_id=selection_id,
                voice_label=selection_id,
                language=binding.language or "auto",
                generation_options=(
                    binding.sampling.to_dict() if binding.sampling is not None else {}
                ),
                instruction_text=binding.instruction_text,
            )
    if provider_id is not None and base.provider != provider_id:
        return SpeakerTTSConfig(provider=provider_id)
    return SpeakerTTSConfig(
        provider=base.provider,
        model_id=base.model_id,
        speed=base.speed,
        voice_id=base.voice_id,
        voice_label=base.voice_label,
        language=base.language,
        generation_options=dict(base.generation_options),
        instruction_text=base.instruction_text,
    )
