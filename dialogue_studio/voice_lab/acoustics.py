"""Speech measurements in sample time. Input is mono full-scale at the Studio rate."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import parselmouth as pm
import pyloudnorm as pyln
import soundfile as sf
from scipy import signal

from ..audio import MASTER_SAMPLE_RATE as FS

MAX_SECONDS = 360
# Slowest supported tempo plus room, delay and breath. Limit imports separately.
MAX_RENDERED_SECONDS = 521


def read_audio(source: bytes | Path, *, limit=MAX_SECONDS) -> np.ndarray:
    """Bound decoding before allocating. A stereo file is downmixed only in memory."""
    with sf.SoundFile(io.BytesIO(source) if isinstance(source, bytes) else source) as f:
        if not 8000 <= f.samplerate <= 192000 or not 1 <= f.channels <= 2:
            raise ValueError("Usa audio mono o estéreo de 8 a 192 kHz")
        if not 0 < len(f) <= limit * f.samplerate:
            raise ValueError(f"Elige una intervención de hasta {limit} segundos")
        x = f.read(always_2d=True).mean(axis=1)
        if not len(x) or not np.isfinite(x).all() or np.max(abs(x)) > 4:
            raise ValueError("PCM vacío o fuera de escala")
        if f.samplerate != FS:
            x = signal.resample_poly(x, FS, f.samplerate)
    return x


def wav(x: np.ndarray) -> bytes:
    with io.BytesIO() as buf:
        sf.write(buf, x, FS, subtype="PCM_16", format="WAV")
        return buf.getvalue()


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-6))


def loudness(x: np.ndarray) -> float | None:
    # Very short clips use a single zero-padded measurement block, never padded playback.
    padded = np.pad(x, (0, max(0, int(0.4 * FS) - len(x))))
    value = pyln.Meter(FS).integrated_loudness(padded)
    return float(value) if np.isfinite(value) else None


def peak(x: np.ndarray) -> float:
    """4x interpolated peak estimate in bounded chunks with FIR context."""
    step = FS * 8
    return max(
        float(np.max(abs(signal.resample_poly(x[max(0, i - 32) : i + step + 32], 4, 1))))
        for i in range(0, len(x), step)
    )


def match(a: np.ndarray, b: np.ndarray, target: float = -20.0) -> tuple[np.ndarray, np.ndarray]:
    """Attenuate BOTH when either would clip. Refuse comparisons below the gate."""
    pair = (a, b)
    levels = [loudness(x) for x in pair]
    if None in levels:
        raise ValueError("La sonoridad es indefinida en silencio. No se puede igualar A/B.")
    gains = [10 ** ((target - level) / 20) for level in levels]
    trim = min(1.0, *(0.88 / (peak(x) * g) for x, g in zip(pair, gains, strict=True)))
    out = a * gains[0] * trim, b * gains[1] * trim
    measured = [loudness(x) for x in out]
    if None in measured or abs(measured[0] - measured[1]) > 0.2:
        raise ValueError("El umbral de sonoridad impide igualar estas tomas a ±0,2 LU.")
    return out


@dataclass
class Analysis:
    seconds: np.ndarray
    waveform: np.ndarray
    spectrum: np.ndarray
    pitch: np.ndarray
    intensity: np.ndarray
    formants: np.ndarray
    metrics: dict[str, float | None]


def analyze(x: np.ndarray) -> Analysis:
    """Bound chart density independently of clip length. Mask unvoiced formants."""
    length = len(x) / FS
    blocks = min(1200, max(1, len(x) // 480))
    # Integer bins partition the entire signal, including the final partial interval.
    edges = np.linspace(0, len(x), blocks + 1, dtype=int)
    times = (edges[1:] + edges[:-1]) / (2 * FS)
    wave = np.array([np.minimum.reduceat(x, edges[:-1]), np.maximum.reduceat(x, edges[:-1])])
    power = np.add.reduceat(x**2, edges[:-1]) / np.diff(edges)
    intensity = db(np.sqrt(power))
    reduced = signal.resample_poly(x, 1, 3)
    padded = np.pad(reduced, 256)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 512)[(times * 16000).astype(int)]
    win = signal.windows.hann(512)
    spectrum = db(abs(np.fft.rfft(windows * win)) * 2 / win.sum()).T
    pitch = np.full(blocks, np.nan)
    formants = np.full((3, blocks), np.nan)
    voiced = np.array([])
    if length >= 0.1 and np.max(abs(x)) > 1e-6:
        sound = pm.Sound(reduced, 16000)
        p = sound.to_pitch(0.01, 55.0, 500.0)
        freq = p.selected_array["frequency"]
        voiced = freq[freq > 0]
        if voiced.size:
            nearest = np.rint((times - p.x1) / p.dx).astype(int)
            valid = (nearest >= 0) & (nearest < len(freq))
            pitch[valid] = freq[nearest[valid]]
            pitch[pitch <= 0] = np.nan
            burg = sound.to_formant_burg(
                time_step=max(0.01, length / blocks), maximum_formant=5500.0
            )
            for i in np.flatnonzero(np.isfinite(pitch)):
                for j in range(3):
                    formants[j, i] = burg.get_value_at_time(j + 1, times[i])
    metrics = {
        "duration_s": length,
        "lufs": loudness(x),
        "peak4_dbfs": float(db(peak(x))),
        "rms_dbfs": float(db(np.sqrt(np.mean(x**2)))),
        "quiet_fraction": float(np.mean(intensity < -45)),
    }
    for q in (5, 50, 95):
        metrics[f"f0_p{q}_hz"] = float(np.percentile(voiced, q)) if voiced.size else None
    for j, row in enumerate(formants, 1):
        metrics[f"f{j}_hz"] = float(np.nanmedian(row)) if np.isfinite(row).any() else None
    return Analysis(times, wave, spectrum, pitch, intensity, formants, metrics)
