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
