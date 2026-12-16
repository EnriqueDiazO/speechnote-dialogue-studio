"""CPU transformations for isolated dialogue. No models, hardware scans or network."""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import parselmouth as pm
import pedalboard as pb
import soundfile as sf
from parselmouth.praat import call
from scipy import signal
from scipy.ndimage import uniform_filter1d

from ..audio import MASTER_SAMPLE_RATE as FS
from ..audio_cache import TTSCache
from ..models import utc_now
from ..storage import deterministic_json
from .acoustics import loudness, peak
from .settings import Effects


def _pitch(sound):
    if sound.duration < 0.1:
        raise ValueError("Para transformar F₀ se necesitan al menos 100 ms de voz")
    p = sound.to_pitch(0.01, 55.0, 500.0)
    valid = p.selected_array["frequency"] > 0
    if valid.sum() < 3:
        raise ValueError("F₀ insuficiente para transformar la voz de forma fiable")
    return p.xs()[valid], p.selected_array["frequency"][valid]


def _layer(x, steps, scale, tempo=1.0):
    """Adapt WF_S001/montaje.py's robust limits to an isolated mono take."""
    if (steps, scale, tempo) == (0, 1, 1):
        return x
    sound = pm.Sound(x, FS)
    _, hz = _pitch(sound)
    p5, p95 = np.percentile(hz, [5, 95])
    floor, ceiling = max(48.0, 0.7 * p5), min(600.0, 1.52 * p95)
    y = call(sound, "Change speaker", floor, ceiling, scale, 2 ** (steps / 12), 1.0, 1 / tempo)
    return y.values[0].copy()


def _contour(x, fx, reference):
    """Interpolate semitone offsets across voiced time; never assign F0 to silence."""
    sound = pm.Sound(x, FS)
    times, hz = _pitch(sound)
    progress = (times - times[0]) / (times[-1] - times[0])
    delta = np.interp(progress, [0.0, fx.focus, 1.0], [0.0, fx.middle, fx.ending])
    if reference is not None:
        ref_t, ref_hz = _pitch(pm.Sound(reference, FS))
        rel = 12 * np.log2(ref_hz / np.median(ref_hz))
        ref_progress = (ref_t - ref_t[0]) / (ref_t[-1] - ref_t[0])
        # Halfway toward the reference, with an explicit limit on displacement.
        desired = np.interp(progress, ref_progress, rel)
        delta += np.clip(0.5 * (desired - 12 * np.log2(hz / np.median(hz))), -3, 3)
    manip = call(sound, "To Manipulation", 0.01, 55.0, 500.0)
    tier = call("Create PitchTier", "direction", 0.0, sound.duration)
    for t, f in zip(times, hz * 2 ** (delta / 12), strict=True):
        call(tier, "Add point", t, f)
    call([tier, manip], "Replace pitch tier")
    return call(manip, "Get resynthesis (overlap-add)").values[0].copy()


def _room(x, fx):
    """Mono adaptation of Virgilio's espacio (cell 13), with bounded tail."""
    t = np.arange(round(fx.decay * FS)) / FS
    band = signal.butter(2, [160, 4500], btype="bandpass", fs=FS, output="sos")
    # Randomness belongs exclusively to the fixed room impulse response.
    diffuse = signal.sosfilt(band, np.random.default_rng(int(fx.seed)).normal(size=len(t)))
    diffuse *= 10 ** (-3 * t / fx.decay) * (1 - np.exp(-t / 0.012))
    impulse = np.pad(diffuse / np.linalg.norm(diffuse), (round(0.055 * FS), 0))
    for delay, amplitude in ((38, 0.36), (67, -0.21), (112, 0.15)):
        impulse[round(delay * FS / 1000)] += amplitude
    wet = signal.oaconvolve(x, impulse)[: len(x) + round(fx.tail * FS)]
    fade = min(len(wet), round(0.04 * FS))
    wet[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade)) ** 2
    wet *= fx.room * np.sqrt(np.sum(x * x) / max(1e-12, np.sum(wet * wet)))
    wet[: len(x)] += x
    return wet


def _dynamics(y, fx):
    if fx.deess:
        sos = signal.butter(3, [5000, 10500], "bandpass", fs=FS, output="sos")
        sib = signal.sosfiltfilt(sos, y)
        window = int(0.012 * FS)
        fraction = uniform_filter1d(sib * sib, window) / (uniform_filter1d(y * y, window) + 1e-8)
        y = y - fx.deess * np.clip((fraction - 0.08) / 0.42, 0, 1) * sib
    board = pb.Pedalboard()
    for plugin, freq, gain in (
        (pb.LowShelfFilter, 250, fx.low),
        (pb.HighShelfFilter, 4000, fx.high),
        (pb.PeakFilter, 2000, fx.presence),
    ):
        if gain:
            board.append(plugin(cutoff_frequency_hz=freq, gain_db=gain))
    if fx.ratio > 1:
        board.append(
            pb.Compressor(threshold_db=fx.threshold, ratio=fx.ratio, attack_ms=8, release_ms=100)
        )
    return board(y, FS).astype(float) if len(board) else y


def process(x: np.ndarray, fx: Effects, *, breath=None, reference=None) -> np.ndarray:
    if x.ndim != 1 or len(x) < 48 or not np.isfinite(x).all():
        raise ValueError("Se necesita una señal mono finita de al menos 1 ms")
    y = _layer(x, fx.pitch, fx.formants, fx.tempo)
    if fx.middle or fx.ending or reference is not None:
        y = _contour(y, fx, reference)
    if fx.emphasis:
        # Smooth local gain, centered on the explicitly marked syllable/phrase.
        width = min(0.1 * len(y), 0.18 * FS)
        distance = (np.arange(len(y)) - fx.focus * len(y)) / width
        y = y * 10 ** (fx.emphasis * np.exp(-0.5 * distance**2) / 20)
    y = _dynamics(y, fx)
    if fx.copy_gain:
        layer = _layer(x, fx.copy_pitch, fx.formants, fx.tempo)
        offset = round(fx.delay_ms * FS / 1000)
        y = np.pad(y, (0, max(0, len(layer) + offset - len(y))))
        y[offset : offset + len(layer)] += layer * fx.copy_gain
    if breath is not None:
        if not 0.05 * FS <= len(breath) <= 2 * FS or not np.isfinite(breath).all():
            raise ValueError("Usa una respiración real de 50 ms a 2 s")
        b = breath * min(1.0, 0.12 / max(1e-8, np.max(abs(breath))))
        b[:480] *= np.linspace(0, 1, 480)
        b[-480:] *= np.linspace(1, 0, 480)
        y = np.concatenate((b, np.zeros(round(0.08 * FS)), y))
    if fx.room:
        y = _room(y, fx)
    if not np.isfinite(y).all():
        raise ValueError("El procesador generó muestras no finitas")
    gain = 10 ** (fx.gain / 20)
    if fx.normalize:
        level = loudness(y)
        if level is None:
            raise ValueError("No se puede normalizar una señal sin sonoridad medible")
        gain = 10 ** ((fx.target - level) / 20)
    return y * min(gain, fx.ceiling / max(1e-9, peak(y)))


def render(cache_root: Path, x, fx: Effects, *, breath=None, reference=None) -> Path:
    """Reuse Studio's atomic PCM cache in a separate namespace from dry TTS."""
    key = hashlib.sha256(deterministic_json({"dsp": 1, "effects": asdict(fx)}).encode())
    for audio in (x, breath, reference):
        if audio is None:
            key.update(b"none")
        else:
            key.update(len(audio).to_bytes(8, "little"))
            key.update(np.ascontiguousarray(audio, dtype="<f8"))
    cache = TTSCache(cache_root / "voice-lab")
    entry = cache.lookup(key.hexdigest())
    if entry is None:
        y = process(x, fx, breath=breath, reference=reference)
        with tempfile.TemporaryDirectory(dir=cache.root) as directory:
            output = Path(directory) / "take.wav"
            sf.write(output, y, FS, subtype="PCM_16")
            entry = cache.store(key.hexdigest(), output, generated_at=utc_now())
    return entry.audio_path
