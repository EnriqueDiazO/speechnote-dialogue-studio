"""Señal de control con periodo y resonancias conocidos para ambos cuadernos."""

import numpy as np
from scipy import signal

from dialogue_studio.voice_lab.acoustics import FS, analyze, loudness, match, peak
from dialogue_studio.voice_lab.dsp import process
from dialogue_studio.voice_lab.settings import Effects


def vowel(hz=160.0, seconds=1.2):
    """Excitación armónica y tres resonadores en cascada. Salida mono de 48 kHz."""
    t = np.arange(round(seconds * FS)) / FS
    x = sum(np.sin(2 * np.pi * k * hz * t) / k for k in range(1, 51))
    for frequency, bandwidth in [(720, 100), (1250, 130), (2550, 200)]:
        radius = np.exp(-np.pi * bandwidth / FS)
        pole = radius * np.exp(2j * np.pi * frequency / FS)
        x = signal.lfilter([1], np.poly([pole, pole.conjugate()]), x)
    return 0.35 * x / max(abs(x)) * signal.windows.tukey(len(t), alpha=0.1)


def main():
    x = vowel()
    y = process(x, Effects(pitch=2.0, tempo=1.2))
    f0 = analyze(y).metrics["f0_p50_hz"]
    assert abs(f0 - 160 * 2 ** (2 / 12)) < 2
    assert abs(len(y) / FS - 1) < 0.002
    a, b = match(x, 0.25 * y)
    assert abs(loudness(a) - loudness(b)) <= 0.2
    assert max(peak(a), peak(b)) < 0.881
    print(f"Control acústico correcto · F0 = {f0:.2f} Hz · duración = {len(y) / FS:.3f} s")


if __name__ == "__main__":
    main()
