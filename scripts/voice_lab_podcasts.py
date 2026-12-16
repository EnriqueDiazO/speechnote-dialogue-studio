"""Non-destructive, local A/B*/C/D*/E study of the neural-network series."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pyworld
import soundfile as sf
from scipy import signal

from dialogue_studio.audio import sha256_file
from dialogue_studio.audio_cache import TTSCache
from dialogue_studio.models import DialogueProject, utc_now
from dialogue_studio.paths import AppPaths, safe_write_path
from dialogue_studio.storage import atomic_write_text, deterministic_json
from dialogue_studio.tts import create_provider_registry
from dialogue_studio.voice_lab.acoustics import FS, analyze, match, peak, read_audio
from dialogue_studio.voice_lab.direction import pause_after, synthesize
from dialogue_studio.voice_lab.dsp import render
from dialogue_studio.voice_lab.settings import PERFORMANCES

CASES = (
    ("AR001", "primera", 20, "Confirmación breve", "Entusiasmo"),
    ("AR001", "primera", 10, "Respuesta", "Explicación académica"),
    ("AR002", "capitulo-dos-la", 40, "Pregunta abierta", "Curiosidad"),
    ("AR002", "capitulo-dos-la", 10, "Fórmula", "Explicación académica"),
    ("AR002", "capitulo-dos-el", 26, "Analogía", "Sorpresa"),
    ("AR003", "capitulo-3", 3, "Explicación", "Reflexión"),
)


def direct(text, role):
    # Edition of the spoken copy only. Retain the lexical content of the source.
    changes = {
        "Confirmación breve": ("Si así", "Sí, así"),
        "Respuesta": ("retrazo. Tanto", "retraso.\n\nTanto"),
        "Pregunta abierta": ("Profesora,", "Profesora.\n\n"),
        "Fórmula": ("como\nEne", "como.\n\nEne"),
        "Analogía": ("Entonces...", "Entonces.\n\n"),
        "Explicación": ("Pero con una precisión.", "Pero, con una precisión."),
    }
    before, after = changes[role]
    return text.strip().replace(before, after)


def world(cache_root, source):
    """Expand log F0 by 10% about the voiced median without shifting formants."""
    cache = TTSCache(cache_root / "lab-world")
    key = hashlib.sha256(("world-v1:" + sha256_file(source)).encode()).hexdigest()
    entry = cache.lookup(key)
    if entry is None:
        x = signal.resample_poly(read_audio(source), 1, 2)
        f0, sp, ap = pyworld.wav2world(x, FS // 2)
        voiced = f0 > 0
        if not voiced.any():
            raise ValueError("WORLD no encontró voz")
        center = np.median(f0[voiced])
        f0[voiced] = center * (f0[voiced] / center) ** 1.1
        y = signal.resample_poly(pyworld.synthesize(f0, sp, ap, FS // 2), 2, 1)[: 2 * len(x)]
        y *= min(1.0, 0.89 / peak(y))
        with tempfile.TemporaryDirectory(dir=cache.root) as tmp:
            output = Path(tmp) / "trial.wav"
            sf.write(output, y, FS, subtype="PCM_16")
            entry = cache.store(key, output, generated_at=utc_now())
    return entry.audio_path


def measure(label, job, original):
    start = time.perf_counter()
    cpu = time.process_time()
    path = job()
    elapsed = time.perf_counter() - start
    effort = time.process_time() - cpu
    x = read_audio(path)
    metrics = analyze(x).metrics
    if label != "A":
        _, matched = match(original, x)
        metrics["ab_gain_db"] = float(20 * np.log10(np.linalg.norm(matched) / np.linalg.norm(x)))
    return dict(
        path=str(path),
        sha256=sha256_file(path),
        wall_s=elapsed,
        cpu_s=effort,
        max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        metrics=metrics,
    )


def study(root, paths):
    paths.ensure()
    registry = create_provider_registry(paths.root)
    reports = []
    for chapter, part, number, role, name in CASES:
        files = list((root / chapter / "dialogue").glob(part + "*/project.json"))
        if len(files) != 1:
            raise ValueError(f"Se necesita un proyecto para {chapter} {part}")
        file = files[0]
        initial = sha256_file(file)
        project = DialogueProject.from_dict(json.loads(file.read_text()))
        line = project.utterances[number - 1]
        source = safe_write_path(file.parent, line.audio_relative_path)
        if not line.sha256 or sha256_file(source) != line.sha256:
            raise ValueError("La huella de la toma seca cambió")
        model = line.synthesis_provenance.model_id
        if project.speaker(line.speaker_id).tts_config.voice_id != model:
            raise ValueError("Cambió la selección de voz")
        act = PERFORMANCES[name]
        if role == "Pregunta abierta":
            act = replace(act, effects=replace(act.effects, ending=-0.5))
        fx = replace(act.effects, ratio=1.45, deess=0.23, presence=0.75, normalize=True)
        spoken = direct(line.spoken_text, role)
        dry = read_audio(source)
        # Execute each job immediately, in order. No mutating project operations.
        print(chapter, number, role, model, flush=True)
        trials = {}
        trials["A"] = measure("A", lambda p=source: p, dry)
        trials["B*"] = measure(
            "B*",
            lambda p=project, u=line, t=spoken, a=act: synthesize(paths, p, u, registry, t, a),
            dry,
        )
        trials["C"] = measure("C", lambda x=dry, f=fx: render(paths.cache, x, f), dry)
        b = Path(trials["B*"]["path"])
        trials["D*"] = measure("D*", lambda p=b, f=fx: render(paths.cache, read_audio(p), f), dry)
        trials["E"] = measure("E", lambda p=source: world(paths.cache, p), dry)
        assert initial == sha256_file(file) and sha256_file(source) == line.sha256
        reports.append(
            dict(
                chapter=chapter,
                number=number,
                role=role,
                model=model,
                original=line.spoken_text,
                directed=spoken,
                pause_ms=pause_after(role, act),
                performance=name,
                fx=asdict(fx),
                trials=trials,
            )
        )
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audiograms", type=Path)
    args = parser.parse_args()
    paths = AppPaths.discover()
    rows = study(args.audiograms.resolve(), paths)
    destination = safe_write_path(paths.root, "voice-lab/podcasts.json")
    atomic_write_text(destination, deterministic_json(rows))
    print(destination)
