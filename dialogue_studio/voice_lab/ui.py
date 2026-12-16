"""Opt-in Streamlit panel. Nothing is synthesized or selected on a widget rerun."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, fields, replace
from pathlib import Path
from uuid import uuid4

import streamlit as st

from ..audio import sha256_file
from ..models import Utterance
from ..paths import safe_write_path
from ..service import (
    add_voice_profile,
    assign_speaker_voice_profile,
    resolve_effective_voice_binding,
    update_voice_profile,
)
from ..storage import deterministic_json
from ..tts import create_provider_registry
from ..voice_profiles import VoiceProfile
from ..voice_resolver import validate_voice_binding
from .acoustics import read_audio
from .comparison import compare, podcast_panel
from .direction import PAUSES, function, pause_after, phrases, reading, synthesize
from .dsp import render
from .profiles import export_profile, import_profile
from .settings import PERFORMANCES, Effects, LabSettings, Performance
from .takes import restore, select_take

AUDIO = ["wav", "flac", "ogg", "mp3"]
GROUPS = (
    ("Prosodia y énfasis", ("pitch", "formants", "tempo", "focus", "middle", "ending", "emphasis")),
    ("Ecualización y dinámica", ("low", "presence", "high", "ratio", "threshold", "deess")),
    (
        "Segunda voz y sala",
        ("copy_gain", "delay_ms", "copy_pitch", "room", "decay", "tail", "seed"),
    ),
    ("Nivel de salida", ("gain", "ceiling", "target")),
)


def _effects(fx, key):
    values = asdict(fx)
    specs = {f.name: f.metadata for f in fields(fx)}
    for title, params in GROUPS:
        with st.expander(title, expanded=title == GROUPS[0][0]):
            if "gain" in params:
                values["normalize"] = st.checkbox(
                    "Normalizar sonoridad integrada", value=fx.normalize, key=key + "normalize"
                )
                st.caption(
                    "El techo tiene prioridad sobre el objetivo. La normalización "
                    "sustituye la ganancia global."
                )
            if "middle" in params:
                st.caption(
                    "Sitúa el foco en la idea clave. El contorno interpola desde cero "
                    "hasta el foco y la cadencia. El énfasis modifica el nivel local."
                )
            cols = st.columns(2)
            for i, p in enumerate(params):
                meta = specs[p]
                values[p] = cols[i % 2].slider(
                    meta["label"],
                    meta["low"],
                    meta["high"],
                    float(values[p]),
                    step=1.0 if p == "seed" else 0.01,
                    key=key + p,
                    disabled=(p == "gain" and values["normalize"])
                    or (p == "target" and not values["normalize"]),
                )
    return Effects(**values)


def _profile_controls(project, speaker, registry, save, busy, directed_line):
    current = project.voice_profile(speaker.voice_profile_id) if speaker.voice_profile_id else None
    lab = current.lab if current and current.lab else LabSettings()
    prefix = f"lab-{project.project_id}-{speaker.speaker_id}-{speaker.voice_profile_id}-"
    with st.expander("Biblioteca de personajes · importar o reutilizar"):
        st.caption(
            "Importa un perfil de Studio o voz.json de WF_S001. La importación crea "
            "una copia independiente. Asígnala en Hablantes para cambiar de voz."
        )
        incoming = st.file_uploader("Perfil JSON", type=["json"], key=prefix + "import")
        if incoming:
            profile = import_profile(incoming.getvalue())
            st.write(profile.name, asdict(profile.binding))
            if st.button("Importar como perfil nuevo", key=prefix + "apply", disabled=busy):
                validation = validate_voice_binding(profile.binding, registry)
                if not validation.ok:
                    raise ValueError(" · ".join(validation.errors))
                add_voice_profile(project, replace(profile, profile_id=str(uuid4())))
                save()
    base = Utterance.create(1, speaker.speaker_id, "Prueba")
    try:
        binding = resolve_effective_voice_binding(project, base, registry).binding
    except (KeyError, ValueError) as exc:
        st.info(f"Configura la voz en Hablantes para guardar el perfil o sintetizar. {exc}")
        binding = None
    if binding:
        st.caption(
            f"{current.name if current else speaker.name} · {binding.provider_id} · "
            f"{binding.voice_id or binding.model_id} · {binding.language or project.language}"
        )
    names = list(PERFORMANCES)
    name = st.selectbox("Actuación", names, index=names.index(lab.active), key=prefix + "act")
    act = lab.get(name)
    key = prefix + name
    st.caption(act.instruction or "Lectura sin indicación de estilo.")
    effective = (
        resolve_effective_voice_binding(project, directed_line, registry).binding
        if directed_line and directed_line.tts_override
        else binding
    )
    with st.expander("Dirección y pronunciación", expanded=True):
        caps = (
            registry.get(effective.provider_id).get_capabilities(effective.model_id)
            if effective
            else None
        )
        instruction = act.instruction
        if caps and caps.instruct_control:
            instruction = st.text_input("Instrucción nativa", instruction, key=key + "instruction")
        else:
            st.caption(
                "Sin instrucciones nativas. Dirige la lectura con puntuación, "
                "líneas en blanco y las opciones disponibles para esta voz."
            )
        rate = act.rate
        if caps and caps.speed_control:
            rate = st.slider(
                "Velocidad TTS relativa a la base", 0.7, 1.3, float(rate), 0.01, key=key + "rate"
            )
        gap = st.slider(
            "Silencio añadido entre frases (ms)", 0, 1500, act.phrase_ms, 10, key=key + "gap"
        )
        if project.language.startswith("es") and st.button(
            "Proponer lecturas de redes neuronales", key=prefix + "aliases"
        ):
            old = json.loads(
                st.session_state.get(prefix + "reading", deterministic_json(lab.reading))
            )
            if not isinstance(old, dict):
                raise ValueError("El diccionario debe ser un objeto JSON")
            rules = {
                "N₂(t−1)": "ene sub dos de te menos uno",
                "IA": "inteligencia artificial",
                "RNA": "red neuronal artificial",
                "Turing": "Tiúring",
            }
            st.session_state[prefix + "reading"] = deterministic_json({**rules, **old})
        text = st.text_area(
            "Diccionario del personaje (JSON)",
            deterministic_json(lab.reading),
            key=prefix + "reading",
            help='Por ejemplo, {"LPC": "ele pe ce"}. Se aplica solo a la locución.',
        )
        dictionary = json.loads(text)
    effects = _effects(act.effects, key)
    act = Performance(instruction, rate, gap, effects)
    settings = LabSettings(name, dictionary, {**lab.performances, name: act})
    if binding:
        profile = current or VoiceProfile.create(
            speaker.name, locale=project.language, binding=binding
        )
        candidate = replace(profile, lab=settings)
        left, right = st.columns(2)
        if left.button("Guardar actuación en el personaje", key=key + "store", disabled=busy):
            if current:
                update_voice_profile(project, current.profile_id, candidate)
            else:
                add_voice_profile(project, candidate)
                assign_speaker_voice_profile(project, speaker.speaker_id, candidate.profile_id)
                st.session_state.pop(f"speaker-profile-{speaker.speaker_id}", None)
            save()
        right.download_button(
            "Exportar perfil y efectos",
            export_profile(candidate),
            "voz.json",
            "application/json",
            key=key + "download",
        )
        if current:
            st.caption(
                "Los cambios guardados se comparten entre los personajes asignados "
                "al mismo perfil. Las tomas existentes conservan su sonido."
            )
    return settings, act


def _rhythm(project, line, act, save, busy):
    with st.expander("Ritmo de la conversación"):
        role = function(line.text)
        prefix = f"lab-gap-{line.utterance_id}"
        role = st.selectbox(
            "Función de la intervención",
            list(PAUSES),
            index=list(PAUSES).index(role),
            key=prefix + "role",
        )
        follows = project.utterances[line.order] if line.order < len(project.utterances) else None
        suggested = pause_after(
            role, act, change_speaker=not follows or follows.speaker_id != line.speaker_id
        )
        st.caption(
            f"Pausa vigente de {line.gap_ms(project.pause_ms)} ms. Propuesta de "
            f"{suggested} ms. El último turno termina sin silencio añadido."
        )
        ms = st.number_input(
            "Pausa después de este turno (ms)",
            0,
            5000,
            suggested,
            key=prefix + role + str(suggested),
        )
        left, right = st.columns(2)
        if left.button("Fijar pausa", disabled=busy):
            line.pause_after_ms = ms
            project.touch()
            save()
        if right.button("Volver a la pausa del proyecto", disabled=busy):
            line.pause_after_ms = None
            project.touch()
            save()


def _source(paths, project, line, registry, lab, act, capabilities):
    binding = resolve_effective_voice_binding(project, line, registry).binding
    provider = binding.provider_id
    spoken = reading(project, line, lab.reading, st.session_state.global_pronunciation_rules)
    st.caption(
        f"Lectura para {provider} · {binding.voice_id or binding.model_id}. "
        "Separa ideas con una línea en blanco. El guion y los subtítulos se conservan."
    )
    spoken = st.text_area(
        "Copia para locución",
        spoken,
        height=140,
        key="lab-spoken-" + hashlib.sha256((line.utterance_id + spoken).encode()).hexdigest(),
    )
    if not spoken.strip():
        return None, None
    parts = phrases(spoken, act)
    st.caption(f"{len(parts)} fragmentos · {act.phrase_ms} ms añadidos por transición.")
    recipe = dict(
        binding=asdict(binding),
        spoken=spoken,
        rate=act.rate,
        gap=act.phrase_ms,
        instruction=act.instruction,
    )
    token = deterministic_json(recipe)
    available = capabilities.provider_available(provider) and capabilities.can_synthesize
    if st.button("Generar muestra dirigida", disabled=not available, key="lab-synthesis"):
        with st.spinner("Sintetizando con la voz del personaje…"):
            path = synthesize(
                paths,
                project,
                line,
                registry,
                spoken,
                act,
                cpu_confirmed=st.session_state.get("qwen_cpu_emergency_confirmed", False),
                session=st.session_state.session_token,
            )
            st.session_state["lab-generated"] = (token, path)
    if not available:
        st.info("Comprueba la disponibilidad del motor en Hablantes y su panel de estado.")
    prior, path = st.session_state.get("lab-generated", (None, None))
    if prior == token and path.is_file():
        st.audio(str(path))
        return path, recipe
    return None, None


def _fingerprint(source):
    if isinstance(source, Path):
        return sha256_file(source)
    return hashlib.sha256(source).hexdigest() if source else None


def _workbench(paths, project, directory, capabilities, save):
    mode = st.radio(
        "Origen",
        ["Intervención", "Archivo", "Síntesis", "Escucha de podcasts"],
        horizontal=True,
        key="lab-mode",
    )
    if mode == "Escucha de podcasts":
        podcast_panel(paths)
        return
    busy = capabilities.has_active_synthesis or not capabilities.can_edit_project
    registry = create_provider_registry(paths.root)
    source = original = line = None
    directed = mode == "Síntesis"
    if mode == "Intervención":
        if not project.utterances:
            st.info("Añade una intervención o elige Archivo.")
            return
        ids = [u.utterance_id for u in project.utterances]
        titles = {
            u.utterance_id: f"{u.order} · {project.speaker(u.speaker_id).name} · {u.text[:80]}"
            for u in project.utterances
        }
        choice = st.selectbox("Toma del proyecto", ids, format_func=titles.get, key="lab-line")
        line = project.utterances[ids.index(choice)]
        speaker = project.speaker(line.speaker_id)
        if line.lab_take:
            st.success(
                "Hay una variante activa en las exportaciones. La comparación parte "
                "siempre del archivo original."
            )
            if st.button("Restaurar audio original", disabled=busy):
                restore(project, line)
                save()
        if line.status == "ready" and directory and line.audio_relative_path:
            source = original = safe_write_path(directory, line.audio_relative_path)
            if line.audio_source_kind != "human_recording":
                directed = st.checkbox(
                    "Probar una lectura nueva con el mismo personaje", key="lab-redo-" + choice
                )
        else:
            st.info("Genera la toma en Intervenciones para poder sustituirla en el montaje.")
    else:
        if not project.speakers:
            st.info("Crea un personaje en Hablantes.")
            return
        names = {s.speaker_id: s.name for s in project.speakers}
        speaker = project.speaker(
            st.selectbox("Personaje", list(names), format_func=names.get, key="lab-speaker")
        )
        if directed:
            text = st.text_area(
                "Texto de prueba", "¿Cómo aprende una red neuronal?", key="lab-copy"
            )
            line = Utterance.create(1, speaker.speaker_id, text)
            # This preview is ephemeral. Keep its text editor stable across widget reruns.
            line.utterance_id = speaker.speaker_id
        else:
            uploaded = st.file_uploader(
                "Audio mono o estéreo · hasta seis minutos", type=AUDIO, key="lab-file"
            )
            if uploaded:
                source = uploaded.getvalue()
    lab, act = _profile_controls(project, speaker, registry, save, busy, line if directed else None)
    synthesis = None
    if mode == "Intervención":
        _rhythm(project, line, act, save, busy)
    if directed and line.text.strip():
        source, synthesis = _source(paths, project, line, registry, lab, act, capabilities)
    if not source:
        return
    if synthesis:
        st.download_button(
            "Descargar lectura sin efectos",
            source.read_bytes(),
            "lectura.wav",
            "audio/wav",
            key="lab-dry",
        )
        if original and st.checkbox("Comparar la lectura sin procesamiento acústico"):
            compare(paths, original, source, ("Original", "Lectura"), blind=True)
            if st.button("Usar lectura sin efectos para exportar", disabled=busy):
                select_take(
                    project,
                    directory,
                    line,
                    source,
                    sha256_file(original),
                    {"acting": lab.active, "synthesis": synthesis},
                )
                save()
            return
    with st.expander("Respiración y transferencia prosódica opcionales"):
        st.caption(
            "Usa material autorizado. La respiración se añade al inicio. Para el "
            "contorno usa la misma frase y un ritmo parecido. Se interpola en tiempo "
            "relativo con un límite de tres semitonos."
        )
        breath = st.file_uploader("Respiración grabada · 0,05 a 2 s", type=AUDIO, key="lab-air")
        guide = st.file_uploader("Referencia de entonación", type=AUDIO, key="lab-guide")
    extras = [f.getvalue() if f else None for f in (breath, guide)]
    recipe = dict(
        acting=lab.active,
        settings=asdict(act),
        synthesis=synthesis,
        source=_fingerprint(source),
        breath=_fingerprint(extras[0]),
        guide=_fingerprint(extras[1]),
        dry=_fingerprint(original),
    )
    token = deterministic_json(recipe)
    if st.button("Procesar y comparar", type="primary", key="lab-render"):
        with st.spinner("Procesando en CPU…"):
            b, r = [read_audio(blob) if blob else None for blob in extras]
            output = render(paths.cache, read_audio(source), act.effects, breath=b, reference=r)
            st.session_state["lab-output"] = (token, output)
    last, output = st.session_state.get("lab-output", (None, None))
    if last != token or not output.is_file():
        return
    a = source
    if synthesis and original:
        a = st.radio(
            "Referencia A", ["Original del proyecto", "Nueva síntesis sin efectos"], horizontal=True
        )
        a = original if a.startswith("Original") else source
    blind = st.checkbox("Ocultar el orden y registrar escucha", key="lab-blind")
    compare(paths, a, output, ("Fuente", "Variante"), blind=blind)
    st.download_button(
        "Descargar variante WAV",
        output.read_bytes(),
        "variante.wav",
        "audio/wav",
        key="lab-download",
    )
    if original and st.button("Usar variante para exportar", key="lab-select", disabled=busy):
        select_take(project, directory, line, output, recipe["dry"], recipe)
        save()


def render_lab(paths, project, directory, capabilities, save):
    try:
        _workbench(paths, project, directory, capabilities, save)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        st.error(f"Voice Lab · {exc}")
