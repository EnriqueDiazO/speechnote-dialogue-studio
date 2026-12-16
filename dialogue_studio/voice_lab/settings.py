"""Portable parameters, independent of numpy, the UI and TTS runtimes."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields


def bounded(default: float, low: float, high: float, label: str):
    return field(default=default, metadata={"low": low, "high": high, "label": label})


@dataclass(frozen=True)
class Effects:
    pitch: float = bounded(0.0, -6.0, 6.0, "F₀ global (semitonos)")
    middle: float = bounded(0.0, -4.0, 4.0, "Contorno en el foco (semitonos)")
    ending: float = bounded(0.0, -4.0, 4.0, "Cadencia final (semitonos)")
    focus: float = bounded(0.55, 0.1, 0.9, "Posición relativa del foco")
    emphasis: float = bounded(0.0, -6.0, 6.0, "Énfasis local (dB)")
    formants: float = bounded(1.0, 0.8, 1.2, "Escala de formantes")
    tempo: float = bounded(1.0, 0.7, 1.4, "Velocidad acústica (×)")
    low: float = bounded(0.0, -9.0, 9.0, "Graves a 250 Hz (dB)")
    high: float = bounded(0.0, -9.0, 9.0, "Brillo a 4 kHz (dB)")
    presence: float = bounded(0.0, -9.0, 9.0, "Presencia a 2 kHz (dB)")
    ratio: float = bounded(1.0, 1.0, 8.0, "Relación de compresión")
    threshold: float = bounded(-20.0, -45.0, -6.0, "Umbral (dBFS)")
    deess: float = bounded(0.0, 0.0, 1.0, "Reducción de sibilantes")
    gain: float = bounded(0.0, -12.0, 12.0, "Intensidad global (dB)")
    copy_pitch: float = bounded(0.0, -12.0, 12.0, "Tono de la segunda voz (semitonos)")
    copy_gain: float = bounded(0.0, 0.0, 0.6, "Ganancia de la segunda voz")
    delay_ms: float = bounded(31.0, 0.0, 500.0, "Retardo de la segunda voz (ms)")
    room: float = bounded(0.0, 0.0, 0.6, "Mezcla de sala")
    decay: float = bounded(0.65, 0.15, 3.0, "Decaimiento de sala (s)")
    seed: float = bounded(476.0, 0.0, 65535.0, "Semilla de sala")
    tail: float = bounded(0.35, 0.0, 3.0, "Cola máxima de sala (s)")
    ceiling: float = bounded(0.89, 0.4, 0.99, "Techo de amplitud")
    target: float = bounded(-19.0, -32.0, -12.0, "Objetivo (LUFS)")
    normalize: bool = False

    def __post_init__(self):
        for f in fields(self):
            x = getattr(self, f.name)
            if f.name == "normalize":
                if type(x) is not bool:
                    raise ValueError("normalize debe ser booleano")
            elif (
                type(x) not in (float, int)
                or not math.isfinite(x)
                or not f.metadata["low"] <= x <= f.metadata["high"]
            ):
                raise ValueError(f"Parámetro fuera de rango: {f.name}")
        if int(self.seed) != self.seed:
            raise ValueError("La semilla de sala debe ser un entero")


@dataclass(frozen=True)
class Performance:
    instruction: str
    rate: float
    phrase_ms: int
    effects: Effects = field(default_factory=Effects)

    def __post_init__(self):
        if not isinstance(self.instruction, str) or len(self.instruction) > 500:
            raise ValueError("Indicación de actuación inválida")
        if type(self.rate) not in (float, int) or not 0.7 <= self.rate <= 1.3:
            raise ValueError("Velocidad de actuación inválida")
        if type(self.phrase_ms) is not int or not 0 <= self.phrase_ms <= 1500:
            raise ValueError("Pausa de frase inválida")


PERFORMANCES = {
    "Neutralidad": Performance("", 1.0, 0),
    "Entusiasmo": Performance(
        "Anima al interlocutor y destaca el hallazgo.",
        1.05,
        130,
        Effects(middle=1.2, ending=0.3, emphasis=1.4),
    ),
    "Curiosidad": Performance(
        "Pregunta con interés y deja tiempo para contestar.",
        0.99,
        200,
        Effects(middle=0.65, ending=1.0, emphasis=0.6),
    ),
    "Sorpresa": Performance(
        "Marca el descubrimiento al principio y luego relaja la voz.",
        1.03,
        240,
        Effects(focus=0.28, middle=1.8, ending=-0.4, emphasis=1.5),
    ),
    "Reflexión": Performance(
        "Piensa en voz alta. Separa la duda de su consecuencia.",
        0.93,
        370,
        Effects(middle=0.4, ending=-0.9),
    ),
    "Humor": Performance(
        "Prepara la expectativa y deja una pausa antes del remate.",
        1.02,
        310,
        Effects(focus=0.8, middle=1.05, ending=-0.7, emphasis=0.9),
    ),
    "Tristeza": Performance(
        "Habla con contención y cierra las ideas suavemente.",
        0.90,
        410,
        Effects(middle=-0.3, ending=-1.1, gain=-1.5),
    ),
    "Narración": Performance(
        "Guía la escena y separa los cambios de perspectiva.",
        0.97,
        250,
        Effects(middle=0.7, ending=-0.6, emphasis=0.45),
    ),
    "Misterio": Performance(
        "Dosifica las pistas y reserva el dato decisivo para el final.",
        0.91,
        450,
        Effects(focus=0.78, middle=-0.6, ending=0.45, emphasis=0.7),
    ),
    "Explicación académica": Performance(
        "Distingue la definición del ejemplo. Articula los símbolos.",
        0.95,
        290,
        Effects(middle=0.45, ending=-0.5, emphasis=0.85, presence=0.6, ratio=1.3),
    ),
}


@dataclass(frozen=True)
class LabSettings:
    active: str = "Neutralidad"
    reading: dict[str, str] = field(default_factory=dict)
    performances: dict[str, Performance] = field(default_factory=dict)

    def __post_init__(self):
        if (
            self.active not in PERFORMANCES
            or not isinstance(self.performances, dict)
            or self.performances.keys() - PERFORMANCES.keys()
            or not all(isinstance(v, Performance) for v in self.performances.values())
        ):
            raise ValueError("Actuación desconocida")
        if (
            not isinstance(self.reading, dict)
            or len(self.reading) > 200
            or not all(
                isinstance(v, str) and v.strip() and len(v) <= 160
                for pair in self.reading.items()
                for v in pair
            )
        ):
            raise ValueError("Se esperan hasta 200 pares de término y lectura")

    def get(self, name: str) -> Performance:
        return self.performances.get(name, PERFORMANCES[name])

    @classmethod
    def from_dict(cls, data):
        if data is None:
            return None
        try:
            acts = {
                name: Performance(
                    row["instruction"], row["rate"], row["phrase_ms"], Effects(**row["effects"])
                )
                for name, row in data["performances"].items()
            }
            return cls(data["active"], data["reading"], acts)
        except (TypeError, AttributeError, KeyError) as exc:
            raise ValueError("Configuración de actuación inválida") from exc
