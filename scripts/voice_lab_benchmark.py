"""Compare CPU operations on the same deterministic, voiced 2 s signal."""

from __future__ import annotations

import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

TOOLS = (
    "praat",
    "praat-parselmouth",
    "pedalboard",
    "librosa",
    "pyworld",
    "scipy",
    "pyrubberband",
    "soundfile",
    "pyloudnorm",
    "ffmpeg",
)


def stimulus():
    import numpy as np

    fs = 24000
    t = np.arange(2 * fs) / fs
    return 0.18 * np.sin(2 * np.pi * 180 * t) + 0.06 * np.sin(2 * np.pi * 360 * t), fs


def run(name, x, fs):
    import numpy as np

    if name == "praat":
        import soundfile as sf

        with tempfile.TemporaryDirectory() as folder:
            sf.write(Path(folder) / "tone.wav", x, fs)
            script = Path(folder) / "measure.praat"
            script.write_text(
                'Read from file: "tone.wav"\nTo Pitch: 0.01, 60, 400\n'
                'm = Get mean: 0, 0, "Hertz"\nwriteInfoLine: m\n'
            )
            return float(subprocess.check_output(["praat", "--run", script], timeout=30))
    if name == "praat-parselmouth":
        import parselmouth as pm

        return np.median(pm.Sound(x, fs).to_pitch().selected_array["frequency"])
    if name == "pedalboard":
        from pedalboard import Compressor

        y = Compressor(threshold_db=-22, ratio=2)(x, fs)
        return np.sqrt(np.mean(y * y))
    if name == "librosa":
        import librosa

        return np.median(librosa.yin(x, fmin=80, fmax=400, sr=fs))
    if name == "pyworld":
        import pyworld

        f0, sp, ap = pyworld.wav2world(x, fs)
        y = pyworld.synthesize(f0 * 2 ** (1 / 12), sp, ap, fs)
        return np.argmax(abs(np.fft.rfft(y))) * fs / len(y)
    if name == "scipy":
        from scipy import signal

        f, p = signal.periodogram(x, fs)
        return f[np.argmax(p)]
    if name == "pyrubberband":
        import pyrubberband

        return len(pyrubberband.time_stretch(x, fs, 1.1)) / fs
    if name == "soundfile":
        import io

        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, x, fs, format="WAV", subtype="PCM_16")
        buf.seek(0)
        y, rate = sf.read(buf)
        assert rate == fs
        return np.max(abs(y - x))
    if name == "pyloudnorm":
        from pyloudnorm import Meter

        return Meter(fs).integrated_loudness(x)
    data = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "f64le",
            "-ar",
            str(fs),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-af",
            "atempo=1.1",
            "-f",
            "f64le",
            "pipe:1",
        ],
        check=True,
        input=x.astype("<f8").tobytes(),
        capture_output=True,
        timeout=30,
    ).stdout
    return len(data) / 8 / fs


def measure(name):
    x, fs = stimulus()
    if name in ("praat", "ffmpeg"):
        path = Path(shutil.which(name) or name)
        version = (
            subprocess.check_output(
                [path, "--version" if name == "praat" else "-version"], text=True, timeout=10
            )
            .splitlines()[0]
            .split()[1 if name == "praat" else 2]
        )
        size = path.stat().st_size
    else:
        dist = metadata.distribution(name)
        version = dist.version
        size = sum(f.size or 0 for f in dist.files or [])
    start = time.perf_counter()
    results = []
    for _ in range(2):
        t = time.perf_counter()
        result = float(run(name, x, fs))
        results.append(round(1000 * (time.perf_counter() - t), 2))
    lo, hi = {
        "pedalboard": (0.01, 0.13),
        "pyworld": (188, 194),
        "pyrubberband": (1.78, 1.86),
        "ffmpeg": (1.78, 1.86),
        "soundfile": (0, 1 / 32768),
        "pyloudnorm": (-22, -14),
    }.get(name, (178, 182))
    if not lo <= result <= hi:
        raise ValueError((name, result, lo, hi))
    cpu = [resource.getrusage(i) for i in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return dict(
        tool=name,
        version=version,
        result=result,
        ms=results,
        wall_s=time.perf_counter() - start,
        rss_mib=round(max(u.ru_maxrss for u in cpu) / 1024, 1),
        cpu_s=round(sum(u.ru_utime + u.ru_stime for u in cpu), 3),
        disk_mib=round(size / 2**20, 2),
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(measure(sys.argv[1])))
    else:
        for tool in TOOLS:
            subprocess.run(
                [sys.executable, __file__, tool],
                check=True,
                timeout=180,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            )
