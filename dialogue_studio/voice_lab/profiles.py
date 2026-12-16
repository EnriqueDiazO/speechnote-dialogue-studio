"""VoiceProfile exchange, including the Kitten WF_S001 / voz.json dialect."""

from __future__ import annotations

import json
from dataclasses import asdict, replace

from ..storage import deterministic_json
from ..voice_profiles import VoiceBinding, VoiceProfile
from .settings import Effects, LabSettings, Performance

SPECTRAL = {
    "tono_principal": "pitch",
    "factor_formantes": "formants",
    "tono_copia": "copy_pitch",
    "ganancia_copia": "copy_gain",
    "retraso_ms": "delay_ms",
    "sala_s": "decay",
    "mezcla_sala": "room",
    "semilla": "seed",
    "lufs": "target",
    "techo": "ceiling",
    "extincion_s": "tail",
}


def export_profile(profile: VoiceProfile) -> str:
    profile.validate()
    binding = profile.binding
    if not binding:
        raise ValueError("Falta la voz base")
    data = {
        "version": 1,
        "character": profile.name,
        "studio": asdict(profile),
        "provider": binding.provider_id,
        "model": binding.model_id,
    }
    lab = profile.lab or LabSettings()
    fx = lab.get(lab.active).effects
    lang = binding.language or profile.locale or "es"
    voice = {
        "voice": binding.voice_id or binding.model_id,
        "speed": binding.speed or 1.0,
        "language": lang,
        "reading": lab.reading,
    }
    data.update(voice)
    if lang.startswith("es"):
        data["es"] = voice
    data["spectral"] = {old: getattr(fx, new) for old, new in SPECTRAL.items()}
    data["spectral"]["semilla"] = int(fx.seed)
    return deterministic_json(data)


def import_profile(raw: bytes | str) -> VoiceProfile:
    if len(raw) > 256000:
        raise ValueError("Perfil demasiado grande")
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("Se esperaba un perfil de versión 1")
        if "studio" in data:
            profile = VoiceProfile.from_dict(data["studio"])
        else:
            if data["provider"] != "kitten":
                raise ValueError("El formato voz.json clásico requiere Kitten")
            voice = data.get("es", data)
            binding = VoiceBinding(
                "kitten", data["model"], voice["voice"], voice["language"], voice["speed"]
            )
            fx = Effects(
                **{new: data["spectral"][old] for old, new in SPECTRAL.items()}, normalize=True
            )
            act = Performance("Caracterización espectral", 1.0, 0, fx)
            lab = LabSettings("Narración", voice["reading"], {"Narración": act})
            profile = replace(
                VoiceProfile.create(data["character"], locale=voice["language"], binding=binding),
                lab=lab,
            )
        profile.validate()
        if not profile.binding:
            raise ValueError("Falta la voz base")
        return profile
    except (TypeError, KeyError, AttributeError, OverflowError, RecursionError) as exc:
        raise ValueError("Perfil de voz inválido") from exc
