"""Provider-independent voice intent and concrete executable bindings."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from uuid import UUID, uuid4

from .models_support import is_valid_provider_id
from .tts_types import SamplingOptions
from .voice_lab.settings import LabSettings


def _validate_optional_trait(name: str, value: float | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} debe ser numérico o None")
    if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} debe estar entre 0.0 y 1.0")


@dataclass(frozen=True)
class VoiceTraits:
    """Abstract acoustic intent on a 0..1 scale; ``None`` means no preference."""

    pace: float | None = None
    pitch: float | None = None
    warmth: float | None = None
    energy: float | None = None
    clarity: float | None = None
    authority: float | None = None
    expressiveness: float | None = None

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _validate_optional_trait(name, getattr(self, name))

    @classmethod
    def from_dict(cls, data: object) -> VoiceTraits:
        if not isinstance(data, dict):
            return cls()
        values = {
            name: float(data[name]) if data.get(name) is not None else None
            for name in cls.__dataclass_fields__
        }
        return cls(**values)


def _sampling_from_dict(data: object) -> SamplingOptions | None:
    if not isinstance(data, dict):
        return None
    known = set(SamplingOptions.__dataclass_fields__)
    values = {key: value for key, value in data.items() if key in known}
    return SamplingOptions(**values)


@dataclass(frozen=True)
class VoiceBinding:
    """Concrete provider configuration, independent of text and output destination."""

    provider_id: str
    model_id: str | None = None
    voice_id: str | None = None
    language: str | None = None
    speed: float | None = None
    pitch: float | None = None
    emotion: str | None = None
    instruction_text: str | None = None
    sampling: SamplingOptions | None = None

    def __post_init__(self) -> None:
        if not is_valid_provider_id(self.provider_id):
            raise ValueError(f"Identificador de proveedor TTS no válido: {self.provider_id}")
        for name in ("model_id", "voice_id", "language", "emotion", "instruction_text"):
            value = getattr(self, name)
            if value is not None and not value.strip():
                raise ValueError(f"{name} no puede estar vacío")
        for name in ("speed", "pitch"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} debe ser un número finito")
        if self.sampling is not None:
            for name, value in self.sampling.to_dict().items():
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    raise ValueError(f"sampling.{name} debe ser un número finito")

    @classmethod
    def from_dict(cls, data: object) -> VoiceBinding | None:
        if not isinstance(data, dict):
            return None
        optional_strings = (
            "model_id",
            "voice_id",
            "language",
            "emotion",
            "instruction_text",
        )
        return cls(
            provider_id=str(data.get("provider_id", "")),
            **{
                name: str(data[name]) if data.get(name) is not None else None
                for name in optional_strings
            },
            speed=float(data["speed"]) if data.get("speed") is not None else None,
            pitch=float(data["pitch"]) if data.get("pitch") is not None else None,
            sampling=_sampling_from_dict(data.get("sampling")),
        )


@dataclass(frozen=True)
class VoiceProfile:
    """Portable provider-independent intent plus an explicit O4-A binding."""

    profile_id: str
    name: str
    description: str = ""
    locale: str | None = None
    traits: VoiceTraits = field(default_factory=VoiceTraits)
    tags: tuple[str, ...] = ()
    preferred_provider_ids: tuple[str, ...] = ()
    binding: VoiceBinding | None = None
    lab: LabSettings | None = None

    @classmethod
    def create(
        cls,
        name: str,
        *,
        description: str = "",
        locale: str | None = None,
        traits: VoiceTraits | None = None,
        tags: tuple[str, ...] = (),
        preferred_provider_ids: tuple[str, ...] = (),
        binding: VoiceBinding | None = None,
    ) -> VoiceProfile:
        return cls(
            str(uuid4()),
            name.strip(),
            description.strip(),
            locale.strip() if locale else None,
            traits or VoiceTraits(),
            tuple(tags),
            tuple(preferred_provider_ids),
            binding,
        )

    @classmethod
    def from_dict(cls, data: object) -> VoiceProfile:
        if not isinstance(data, dict):
            raise ValueError("VoiceProfile debe ser un objeto")
        return cls(
            profile_id=str(data.get("profile_id", "")),
            name=str(data.get("name", "")),
            description=str(data.get("description", "")),
            locale=str(data["locale"]) if data.get("locale") is not None else None,
            traits=VoiceTraits.from_dict(data.get("traits")),
            tags=tuple(str(value) for value in data.get("tags", ())),
            preferred_provider_ids=tuple(
                str(value) for value in data.get("preferred_provider_ids", ())
            ),
            binding=VoiceBinding.from_dict(data.get("binding")),
            lab=LabSettings.from_dict(data.get("lab")),
        )

    def validate(self) -> None:
        try:
            UUID(self.profile_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("profile_id debe ser un UUID válido") from exc
        if not self.name.strip():
            raise ValueError("Cada perfil de voz necesita un nombre")
        if self.locale is not None and not self.locale.strip():
            raise ValueError("locale no puede estar vacío")
        if len(set(self.tags)) != len(self.tags) or any(not tag.strip() for tag in self.tags):
            raise ValueError("Los tags deben ser únicos y no vacíos")
        if len(set(self.preferred_provider_ids)) != len(self.preferred_provider_ids):
            raise ValueError("Los proveedores preferidos no pueden repetirse")
        for provider_id in self.preferred_provider_ids:
            if not is_valid_provider_id(provider_id):
                raise ValueError(f"Proveedor preferido no válido: {provider_id}")
