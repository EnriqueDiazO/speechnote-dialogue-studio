"""Bounded displays and listener-controlled, level-matched pairs."""

from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path
from uuid import uuid4

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from ..audio import sha256_file
from ..models import utc_now
from ..paths import safe_write_path
from ..storage import atomic_write_text, deterministic_json
from .acoustics import (
    MAX_RENDERED_SECONDS,
    Analysis,
    analyze,
    loudness,
    match,
    peak,
    read_audio,
    wav,
)

AXES = (
    "Naturalidad",
    "Inteligibilidad",
    "Expresividad adecuada",
    "Identidad conservada",
    "Ausencia de artefactos",
)


def chart(a: Analysis, length: float) -> Image.Image:
    """Draw all plots on the same clock. Leave missing estimates blank."""
    canvas = Image.new("RGB", (1040, 1050), "#10171B")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 23)
    except OSError:
        font = ImageFont.load_default(size=23)
    left, width, height = 108, 900, 132
    x = left + a.seconds * width / length
    white = "#DFEAE9"
    blue = "#69D1C5"
    amber = "#FFC074"
    for i, (label, lo, hi) in enumerate(
        (
            ("Onda · amplitud", -1, 1),
            ("Espectrograma · Hz   /   −85 a 0 dBFS", 0, 8000),
            ("Frecuencia fundamental · Hz", 50, 500),
            ("Intensidad RMS · dBFS", -80, 0),
            ("Formantes · Hz", 0, 5500),
        )
    ):
        y = 62 + i * 198
        draw.text((left, y - 43), label, font=font, fill=white)
        draw.rectangle((left, y, left + width, y + height), fill="#18262C")
        for v in (lo, (lo + hi) / 2, hi):
            pos = y + height * (hi - v) / (hi - lo)
            draw.text((left - 10, pos), f"{v:g}", font=font, fill=white, anchor="rm")
            draw.line((left, pos, left + width, pos), fill="#31434A")
        for boundary in np.linspace(0, 1, 5):
            xx = left + width * boundary
            draw.line((xx, y, xx, y + height), fill="#31434A")
            if i == 4:
                draw.text(
                    (xx, y + height + 14),
                    f"{length * boundary:.2f}",
                    font=font,
                    anchor="mt",
                    fill=white,
                )
        if i == 1:
            intensity = np.clip((a.spectrum[::-1] + 85) / 85, 0, 1)
            palette = np.array(
                [[13, 22, 32], [25, 66, 93], [48, 149, 150], [243, 199, 99], [255, 248, 226]]
            )
            rgb = np.stack([np.interp(intensity * 4, np.arange(5), c) for c in palette.T], axis=2)
            span = max(1, round(width * a.metrics["duration_s"] / length))
            canvas.paste(Image.fromarray(rgb.astype("uint8")).resize((span, height)), (left, y))
            continue
        tracks = {0: a.waveform, 2: [a.pitch], 3: [a.intensity], 4: a.formants}[i]
        for j, values in enumerate(tracks):
            color = (blue, amber, "#F38CC2")[j] if i == 4 else (amber if i == 2 else blue)
            if i == 4:
                draw.text((760 + j * 80, y - 43), f"F{j + 1}", fill=color, font=font)
            yy = y + height * (hi - np.clip(values, lo, hi)) / (hi - lo)
            if i == 0:
                for u, v in zip(x, yy, strict=True):
                    draw.line((u, y + height / 2, u, v), fill=color, width=2)
            else:
                previous = None
                for u, v in zip(x, yy, strict=True):
                    if np.isfinite(v):
                        if previous and i != 4:
                            draw.line((*previous, u, v), fill=color, width=3)
                        draw.ellipse((u - 2, v - 2, u + 2, v + 2), fill=color)
                        previous = (u, v)
                    else:
                        previous = None
    draw.text((left - 30, 1012), "s", fill=white, font=font)
    return canvas


def _ratings(paths, key, order, labels, sources, context):
    with st.form(f"lab-score-{key}"):
        st.caption(
            "Evalúa cada toma de 1 (muy baja) a 5 (muy alta). Usa la voz de referencia "
            "para juzgar identidad. Escucha con el mismo volumen."
        )
        scores = {}
        for col, idx, name in zip(st.columns(2), order, ("A", "B"), strict=True):
            col.markdown(f"**Toma {name}**")
            scores[labels[idx]] = {
                axis: col.radio(
                    axis,
                    [1, 2, 3, 4, 5],
                    horizontal=True,
                    index=None,
                    key=f"lab-{key}-{idx}-{axis}",
                )
                for axis in AXES
            }
        if st.form_submit_button("Registrar escucha local"):
            if any(None in row.values() for row in scores.values()):
                st.warning("Completa los cinco criterios para cada toma.")
            else:
                data = dict(
                    pair=key,
                    created=utc_now(),
                    order=[labels[i] for i in order],
                    ratings=scores,
                    sources=dict(zip(labels, sources, strict=True)),
                    context=context,
                )
                destination = safe_write_path(paths.root, f"voice-lab/ratings/{uuid4().hex}.json")
                atomic_write_text(destination, deterministic_json(data))
                st.success(f"Escucha guardada en {destination.name}")


def compare(paths, first, second, labels=("Original", "Procesada"), *, blind=False, context=None):
    """Keep playback gain out of all measurements, downloads and master renders."""
    sources = (first, second)
    hashes = [
        hashlib.sha256(p).hexdigest() if isinstance(p, bytes) else sha256_file(p) for p in sources
    ]
    key = hashlib.sha256(json.dumps([hashes, labels]).encode()).hexdigest()
    pair = st.session_state.get("lab-comparison")
    if pair is None or pair["key"] != key:
        with st.spinner("Midiendo ambas señales…"):
            x = read_audio(first)
            y = read_audio(second, limit=MAX_RENDERED_SECONDS)
            stats = [analyze(z) for z in (x, y)]
            length = max(s.metrics["duration_s"] for s in stats)
            pair = dict(
                key=key,
                metrics=[s.metrics for s in stats],
                charts=[chart(s, length) for s in stats],
                swap=secrets.randbelow(2),
            )
            try:
                audio = [wav(z) for z in match(x, y)]
                levels = [loudness(read_audio(z, limit=MAX_RENDERED_SECONDS)) for z in audio]
                if None in levels or abs(levels[0] - levels[1]) > 0.2:
                    raise ValueError("El PCM final excede la tolerancia de 0,2 LU")
                pair.update(audio=audio, levels=levels)
            except ValueError as exc:
                pair["error"] = str(exc)
            st.session_state["lab-comparison"] = pair
    order = [1, 0] if blind and pair["swap"] else [0, 1]
    st.markdown("#### Escucha A/B")
    if blind:
        st.caption("El orden se sortea al cargar el par. Evalúa antes de revelar las condiciones.")
    if "error" in pair:
        st.warning(pair["error"])
    else:
        if min(m["duration_s"] for m in pair["metrics"]) < 0.4:
            st.caption("En clips de menos de 400 ms se completa con ceros un bloque de medida.")
        for name, col, i in zip("AB", st.columns(2), order, strict=True):
            label = "" if blind else " · " + labels[i]
            col.markdown(f"**{name}{label}** · {pair['levels'][i]:.1f} LUFS")
            col.audio(pair["audio"][i], format="audio/wav")
        st.caption("Ganancia de escucha independiente del archivo procesado. Tolerancia de 0,2 LU.")
        if blind:
            _ratings(paths, key, order, labels, hashes, context)
            if not st.checkbox("Revelar condiciones y medidas", key=f"lab-reveal-{key}"):
                return
    for name, col, i in zip("AB", st.columns(2), order, strict=True):
        col.markdown(f"**{name} · {labels[i]}**")
        col.image(pair["charts"][i], width="stretch")
    st.caption(
        "Medidas sin igualar. Los huecos indican valores sin estimación. "
        "F1–F3 son candidatos de Burg, especialmente inciertos fuera de las vocales."
    )
    rows = [{"Toma": labels[i], **pair["metrics"][i]} for i in order]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.download_button(
        "Descargar métricas",
        deterministic_json(rows),
        "medidas.json",
        "application/json",
        key="lab-metrics",
    )


def _verified_trial(trial):
    path = Path(trial["path"])
    if path.suffix != ".wav" or not path.is_file() or sha256_file(path) != trial["sha256"]:
        raise ValueError("Falta una toma o cambió su huella. Repite el estudio local.")
    return path


def _speaker_id(row):
    return row.get("model") or row["role"].split(" · ")[0]


def _reference(rows, selected):
    # A different phrase gives a timbre anchor without disclosing which take is dry.
    candidates = [
        row["trials"]["A"]
        for i, row in enumerate(rows)
        if i != selected and _speaker_id(row) == _speaker_id(rows[selected])
    ]
    if not candidates:
        return None
    trial = min(candidates, key=lambda t: abs(t.get("metrics", {}).get("duration_s", 5) - 5))
    x = read_audio(_verified_trial(trial))
    level = loudness(x)
    if level is None:
        return None
    gain = min(0.88 / peak(x), 10 ** ((-20 - level) / 20))
    st.caption("Referencia de identidad · otra frase de la misma voz original")
    st.audio(wav(x * gain), format="audio/wav")
    return trial["sha256"]


def podcast_panel(paths):
    study = st.radio("Estudio", ["Redes neuronales", "Dicción"], horizontal=True)
    file = "podcasts" if study == "Redes neuronales" else "diction"
    report = safe_write_path(paths.root, f"voice-lab/{file}.json")
    if not report.is_file():
        st.info("Ejecuta el estudio local de podcasts descrito en docs/VOICE_LAB.md.")
        return
    rows = json.loads(report.read_text())
    if not rows:
        raise ValueError("El informe de escucha está vacío")
    if file == "diction":
        selected = st.selectbox(
            "Prueba de pronunciación", range(len(rows)), format_func=lambda n: rows[n]["role"]
        )
        st.write(rows[selected]["display"])
        condition = "B"
        labels = ("Lectura 1", "Lectura 2")
    else:
        selected = st.selectbox(
            "Fragmento",
            range(len(rows)),
            format_func=lambda i: f"{rows[i]['chapter']} · {rows[i]['number']} · {rows[i]['role']}",
        )
        st.caption(
            "B* usa dirección textual y pausas. D* combina esa lectura con DSP. "
            "E emplea WORLD. Pulsa reproducir en ambas tomas antes de calificar."
        )
        condition = st.radio("Comparar con el original", ["B*", "C", "D*", "E"], horizontal=True)
        labels = ("A", condition)
    row = rows[selected]
    files = [_verified_trial(row["trials"][k]) for k in ("A", condition)]
    context = {k: row[k] for k in ("chapter", "number", "role", "model") if k in row}
    context.update(study=file, reference_sha256=_reference(rows, selected))
    compare(paths, *files, labels=labels, blind=True, context=context)
