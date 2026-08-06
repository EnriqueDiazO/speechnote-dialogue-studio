"""Streamlit interface for the local dialogue studio."""

from __future__ import annotations

import html
import json
from collections.abc import Container
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import streamlit as st

from . import __version__
from .ambient import (
    SUPPORTED_AMBIENT_AUDIO_TYPES,
    AmbientTrackError,
    ambient_track_partials,
    cleanup_ambient_track_partials,
    delete_ambient_track,
    import_ambient_track_bytes,
    mix_ambient_with_voice,
    update_ambient_track,
)
from .audio import export_mp3, has_ffmpeg, probe_audio, probe_wave, sha256_file
from .export import (
    export_project_zip,
    individual_export_filename,
    individual_export_widget_key,
    individual_mp3_path,
    individual_wav_source,
    is_mp3_file,
    prepare_individual_mp3,
    prepare_mixed_master_mp3,
)
from .human_recordings import (
    SUPPORTED_HUMAN_AUDIO_TYPES,
    HumanRecordingError,
    delete_human_recording,
    human_recording_text_changed,
    import_human_recording_bytes,
    reuse_human_recording,
    set_utterance_audio_source,
)
from .models import (
    MAX_AMBIENT_GAIN_DB,
    MIN_AMBIENT_GAIN_DB,
    DialogueProject,
    SpeakerProfile,
    SpeakerTTSConfig,
    Utterance,
    UtteranceTTSOverride,
    effective_tts_config,
)
from .paths import AppPaths
from .pronunciation.import_export import (
    GlobalPronunciationStore,
    PendingTermStore,
)
from .pronunciation.ui import render_pronunciation, render_utterance_pronunciation
from .qwen_client import QwenBackendManager, QwenClient, QwenClientError
from .qwen_gpu_safety import GpuSafetyPolicy, load_gpu_safety_policy, policy_json
from .qwen_preview import QwenPreview, clear_qwen_previews, generate_qwen_previews
from .qwen_service import (
    DEFAULT_GENERATION_OPTIONS,
    DEFAULT_MODEL,
    FALLBACK_LANGUAGES,
    FALLBACK_SPEAKERS,
)
from .recovery import (
    RECOVERABLE_MESSAGE,
    inspect_interrupted_synthesis,
    recover_interrupted_synthesis,
)
from .service import (
    add_speaker,
    add_utterance,
    build_master,
    delete_utterance,
    duplicate_utterance,
    generate_utterance,
    move_utterance,
    prepare_generation_paths,
    project_metrics,
    remove_speaker,
    update_speaker_name,
    update_speaker_tts,
    update_speaker_voice,
    update_utterance,
    update_utterance_tts_override,
)
from .speechnote import (
    SpeechNoteError,
    check_flatpak,
    check_speechnote_installed,
    check_speechnote_open,
    get_active_tts_model,
    list_tts_models,
    open_speechnote,
    synthesize_text,
)
from .storage import (
    ProjectStore,
    atomic_write_text,
    cleanup_human_recording_partials,
    human_recording_partials,
)
from .synthesis import (
    GLOBAL_SYNTHESIS_COORDINATOR,
    SynthesisBusyError,
    run_with_synthesis_state,
)

COLORS = {
    "professor": "#D1A65A",
    "student": "#C68EB5",
    "accent": "#66B3A7",
    "blue": "#78A7C1",
    "sage": "#8FB58A",
    "clay": "#C58E72",
}
STATUS_LABELS = {
    "draft": "Borrador",
    "generating": "Sintetizando",
    "ready": "Listo",
    "error": "Error",
    "stale": "Desactualizado",
}
AUDIO_SOURCE_LABELS = {
    "speechnote": "Speech Note",
    "qwen": "Qwen3-TTS",
    "human_recording": "Grabación humana",
}


@dataclass(frozen=True)
class ProjectCapabilities:
    """Independent UI capabilities; TTS health never controls project editing."""

    can_edit_project: bool
    can_synthesize: bool
    can_build_master: bool
    can_export_project: bool
    has_active_synthesis: bool
    active_utterance_id: str | None
    speechnote_available: bool
    qwen_available: bool


@dataclass(frozen=True)
class UtteranceCapabilities:
    can_edit: bool
    can_synthesize: bool
    can_play: bool


CSS = """
<style>
:root { color-scheme: dark; }
.stApp { background: #10171B; }
[data-testid="stSidebar"] { border-right: 1px solid #31434A; }
.block-container { max-width: 1160px; padding-top: 2.2rem; padding-bottom: 5rem; }
h1, h2, h3 { letter-spacing: -0.025em; }
h1 { font-weight: 620; }
.studio-kicker {
    color: #66B3A7; font-size: .76rem; font-weight: 700; letter-spacing: .14em;
    text-transform: uppercase; margin-bottom: .35rem;
}
.studio-lead { color: #A8B2B3; max-width: 760px; margin-bottom: 1.4rem; }
.speaker-rule { height: 3px; border-radius: 4px; margin: .15rem 0 .55rem; }
.utterance-head { display:flex; justify-content:space-between; gap:1rem; align-items:center; }
.utterance-number {
    color:#A8B2B3; font-size:.78rem; letter-spacing:.09em; text-transform:uppercase;
}
.status-chip {
    display:inline-block; padding:.14rem .5rem; border:1px solid #49616A; border-radius:999px;
    color:#CFD7D5; font-size:.72rem; letter-spacing:.035em;
}
.system-line { color:#A8B2B3; font-size:.84rem; margin:.15rem 0; }
.system-good { color:#70B98A; }
.system-warn { color:#D4B869; }
.system-bad { color:#D77A72; }
.quiet-note { color:#A8B2B3; font-size:.82rem; }
[data-testid="stMetric"] {
    background:#172227; border:1px solid #31434A; border-radius:.65rem; padding:.7rem .85rem;
}
div[data-testid="stVerticalBlockBorderWrapper"] { border-color:#31434A; }
.stButton button, .stDownloadButton button { border-radius:.45rem; }
</style>
"""


@st.cache_data(ttl=20, show_spinner=False)
def system_diagnostics() -> dict[str, object]:
    data: dict[str, object] = {
        "flatpak": False,
        "installed": False,
        "open": False,
        "ffmpeg": has_ffmpeg(),
        "models": [],
        "active": None,
        "error": None,
        "qwen": {
            "ok": False,
            "state": "offline",
            "model": DEFAULT_MODEL,
            "last_error": None,
        },
        "qwen_capabilities": {
            "speakers": list(FALLBACK_SPEAKERS),
            "languages": list(FALLBACK_LANGUAGES),
            "source": "verified_fallback",
            "supports_instruct": False,
            "supports_voice_design": False,
            "supports_voice_cloning": False,
            "supports_sampling_controls": True,
            "supports_speaker_selection": True,
            "supports_language_selection": True,
            "defaults": dict(DEFAULT_GENERATION_OPTIONS),
        },
        "qwen_preflight": None,
        "qwen_diagnostic": None,
    }
    try:
        data["flatpak"] = check_flatpak()
        data["installed"] = check_speechnote_installed()
        if data["installed"]:
            data["open"] = check_speechnote_open()
            if data["open"]:
                data["models"] = list_tts_models()
                data["active"] = get_active_tts_model()
    except (RuntimeError, SpeechNoteError) as exc:
        data["error"] = str(exc)
    try:
        qwen = QwenClient()
        data["qwen"] = qwen.health()
        data["qwen_capabilities"] = qwen.capabilities()
        data["qwen_preflight"] = qwen.preflight()
        data["qwen_diagnostic"] = qwen.diagnostic()
    except (QwenClientError, ValueError) as exc:
        qwen_status = data["qwen"]
        if isinstance(qwen_status, dict):
            qwen_status["last_error"] = str(exc)
        try:
            data["qwen_preflight"] = QwenBackendManager(AppPaths.discover()).preflight().to_dict()
        except (OSError, RuntimeError, ValueError) as exc:
            data["qwen_preflight_error"] = str(exc)
    return data


def _request_project_widget_reset() -> None:
    st.session_state.reset_project_widgets = True


def _apply_project_widget_reset() -> None:
    if not st.session_state.pop("reset_project_widgets", False):
        return
    prefixes = (
        "speaker-",
        "utterance-",
        "title-",
        "description-",
        "pause-",
        "new-speaker-",
        "pronunciation-project-",
        "utterance-pronunciation-",
        "ambient-",
    )
    for key in list(st.session_state):
        if key.startswith(prefixes):
            st.session_state.pop(key, None)
    st.session_state.qwen_gallery_records = []


def _init_state() -> tuple[AppPaths, ProjectStore]:
    paths = AppPaths.discover()
    store = ProjectStore(paths)
    if "project" not in st.session_state:
        st.session_state.project = DialogueProject.new()
        st.session_state.project_dir = None
        st.session_state.master_wav = None
        st.session_state.master_mp3 = None
        st.session_state.master_mixed_wav = None
        st.session_state.master_mixed_mp3 = None
        st.session_state.ambient_preview = None
        st.session_state.project_zip = None
        st.session_state.preview_voice = None
        st.session_state.external_actions_enabled = None
        st.session_state.session_token = uuid4().hex
        st.session_state.recovery_notice = None
        st.session_state.qwen_gallery_records = []
        st.session_state.qwen_gallery_options = dict(DEFAULT_GENERATION_OPTIONS)
        st.session_state.speechnote_voice_catalog = {}
        st.session_state.qwen_session_confirmed = False
        st.session_state.qwen_cpu_emergency_confirmed = False
    # ``busy`` existed in v0.1 and could survive an interrupted Streamlit run forever.
    # It is not evidence of a real process-local synthesis and is safe to migrate away.
    st.session_state.pop("busy", None)
    st.session_state.pop("active_synthesis_id", None)
    if "session_token" not in st.session_state:
        st.session_state.session_token = uuid4().hex
    if "qwen_gallery_records" not in st.session_state:
        st.session_state.qwen_gallery_records = []
    if "qwen_gallery_options" not in st.session_state:
        st.session_state.qwen_gallery_options = dict(DEFAULT_GENERATION_OPTIONS)
    if "speechnote_voice_catalog" not in st.session_state:
        st.session_state.speechnote_voice_catalog = {}
    if "qwen_session_confirmed" not in st.session_state:
        st.session_state.qwen_session_confirmed = False
    if "qwen_cpu_emergency_confirmed" not in st.session_state:
        st.session_state.qwen_cpu_emergency_confirmed = False
    if "master_mixed_wav" not in st.session_state:
        st.session_state.master_mixed_wav = None
    if "master_mixed_mp3" not in st.session_state:
        st.session_state.master_mixed_mp3 = None
    if "ambient_preview" not in st.session_state:
        st.session_state.ambient_preview = None
    if "global_pronunciation_rules" not in st.session_state:
        loaded_dictionary = GlobalPronunciationStore(paths).load()
        st.session_state.global_pronunciation_rules = list(loaded_dictionary.rules)
        st.session_state.pronunciation_store_warnings = list(loaded_dictionary.warnings)
    if "pronunciation_pending_terms" not in st.session_state:
        st.session_state.pronunciation_pending_terms = list(PendingTermStore(paths).load())
    if "pronunciation_preview_result" not in st.session_state:
        st.session_state.pronunciation_preview_result = None
    if "pronunciation_import_preview" not in st.session_state:
        st.session_state.pronunciation_import_preview = None
    _apply_project_widget_reset()
    GLOBAL_SYNTHESIS_COORDINATOR.clear_abandoned()
    return paths, store


def _reset_artifacts() -> None:
    st.session_state.master_wav = None
    st.session_state.master_mp3 = None
    _reset_ambient_artifacts()


def _reset_ambient_artifacts() -> None:
    st.session_state.master_mixed_wav = None
    st.session_state.master_mixed_mp3 = None
    st.session_state.ambient_preview = None
    st.session_state.project_zip = None


def _ensure_saved(store: ProjectStore) -> Path:
    project: DialogueProject = st.session_state.project
    current = st.session_state.project_dir
    directory = store.save(project, Path(current) if current else None)
    st.session_state.project_dir = str(directory)
    return directory


def _safe_audio(project_dir: Path, relative: str | None) -> Path | None:
    if not relative:
        return None
    candidate = (project_dir / relative).resolve()
    root = project_dir.resolve()
    if root not in candidate.parents or candidate.is_symlink() or not candidate.is_file():
        return None
    return candidate


def _valid_ready_audio(project_dir: Path | None, utterance: Utterance) -> Path | None:
    if project_dir is None or utterance.status != "ready":
        return None
    candidate = _safe_audio(project_dir, utterance.audio_relative_path)
    if candidate is None:
        return None
    try:
        with candidate.open("rb") as handle:
            header = handle.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            return None
        if not probe_wave(candidate).is_master_format:
            return None
    except (OSError, RuntimeError, ValueError):
        return None
    return candidate


def _utterance_capabilities(
    project: DialogueProject,
    utterance: Utterance,
    project_dir: Path | None,
    capabilities: ProjectCapabilities,
) -> tuple[UtteranceCapabilities, Path | None]:
    audio = _valid_ready_audio(project_dir, utterance)
    tts = effective_tts_config(project, utterance)
    provider_available = (
        capabilities.qwen_available
        if tts.provider == "qwen"
        else capabilities.speechnote_available
    )
    return (
        UtteranceCapabilities(
            can_edit=(
                capabilities.can_edit_project
                and capabilities.active_utterance_id != utterance.utterance_id
            ),
            can_synthesize=(
                capabilities.can_synthesize
                and provider_available
                and utterance.audio_source_kind != "human_recording"
                and bool(utterance.text.strip())
                and bool(tts.voice_id)
            ),
            can_play=audio is not None,
        ),
        audio,
    )


def _project_capabilities(
    project: DialogueProject,
    diagnostics: dict[str, object],
    project_dir: Path | None,
) -> ProjectCapabilities:
    active = GLOBAL_SYNTHESIS_COORDINATOR.active
    has_active_synthesis = active is not None
    external_state = diagnostics.get(
        "external_actions_enabled", st.session_state.external_actions_enabled
    )
    tts_available = (
        bool(diagnostics["installed"]) and bool(diagnostics["open"]) and external_state is not False
    )
    qwen_status = diagnostics.get("qwen", {})
    qwen_state = qwen_status.get("state", "offline") if isinstance(qwen_status, dict) else "offline"
    raw_preflight = diagnostics.get("qwen_preflight")
    preflight = raw_preflight if isinstance(raw_preflight, dict) else None
    preflight_allowed = preflight is None or preflight.get("allowed") is True
    confirmation_required = preflight is not None and preflight_allowed
    confirmed = bool(st.session_state.get("qwen_session_confirmed"))
    raw_policy = qwen_status.get("policy", {}) if isinstance(qwen_status, dict) else {}
    cpu_allowed = bool(
        isinstance(raw_policy, dict)
        and raw_policy.get("allow_cpu_fallback") is True
        and st.session_state.get("qwen_cpu_emergency_confirmed")
    )
    qwen_available = (
        qwen_state == "idle"
        and (
            cpu_allowed
            or (preflight_allowed and (confirmed or not confirmation_required))
        )
    )
    playable = [
        _valid_ready_audio(project_dir, utterance) is not None for utterance in project.utterances
    ]
    return ProjectCapabilities(
        can_edit_project=True,
        can_synthesize=(tts_available or qwen_available) and not has_active_synthesis,
        can_build_master=(bool(playable) and all(playable) and not has_active_synthesis),
        can_export_project=bool(project.utterances),
        has_active_synthesis=has_active_synthesis,
        active_utterance_id=active.utterance_id if active else None,
        speechnote_available=tts_available,
        qwen_available=qwen_available,
    )


def _system_line(label: str, state: bool | None, detail: str = "") -> None:
    if state is True:
        marker, css = "●", "system-good"
    elif state is False:
        marker, css = "●", "system-bad"
    else:
        marker, css = "◆", "system-warn"
    st.markdown(
        f'<div class="system-line"><span class="{css}">{marker}</span> '
        f"{html.escape(label)} {html.escape(detail)}</div>",
        unsafe_allow_html=True,
    )


def _render_sidebar(
    paths: AppPaths,
    store: ProjectStore,
    diagnostics: dict[str, object],
    capabilities: ProjectCapabilities,
) -> None:
    project: DialogueProject = st.session_state.project
    with st.sidebar:
        st.markdown("### SpeechNote Dialogue Studio")
        st.caption("Estudio local de diálogo")
        st.markdown("#### Estado del sistema")
        _system_line("Speech Note", bool(diagnostics["installed"]))
        _system_line("Aplicación abierta", bool(diagnostics["open"]))
        external_state = diagnostics.get(
            "external_actions_enabled", st.session_state.external_actions_enabled
        )
        if not diagnostics["open"]:
            external_state = False
        _system_line(
            "Invocación externa",
            external_state,
            "por comprobar"
            if diagnostics["open"] and external_state is None
            else "requiere Speech Note abierto"
            if not diagnostics["open"]
            else "",
        )
        _system_line("FFmpeg", bool(diagnostics["ffmpeg"]))
        st.caption(f"Música · {paths.music_dir}")
        if diagnostics["error"]:
            st.warning(str(diagnostics["error"]))
        if st.button("Actualizar voces de Speech Note", use_container_width=True):
            _clear_diagnostics_cache()
            st.rerun()
        if st.button("Abrir app", use_container_width=True):
            try:
                open_speechnote()
                st.toast("Speech Note se está abriendo")
            except SpeechNoteError as exc:
                st.error(str(exc))

        st.divider()
        st.markdown("#### Proyecto")
        actions = st.columns(2)
        if actions[0].button(
            "Nuevo",
            use_container_width=True,
            disabled=not capabilities.can_edit_project,
        ):
            st.session_state.project = DialogueProject.new()
            st.session_state.project_dir = None
            _request_project_widget_reset()
            _reset_artifacts()
            st.rerun()
        if actions[1].button(
            "Ejemplo",
            use_container_width=True,
            disabled=not capabilities.can_edit_project,
        ):
            st.session_state.project = DialogueProject.sample()
            st.session_state.project_dir = None
            _request_project_widget_reset()
            _reset_artifacts()
            st.rerun()

        records = store.list_projects()
        if records:
            labels = {
                record.project_id: f"{record.title} · {record.project_id[:8]}"
                for record in records
            }
            selected = st.selectbox(
                "Proyectos guardados",
                options=[record.project_id for record in records],
                format_func=lambda value: labels[value],
                key="open_project_choice",
            )
            if st.button(
                "Abrir seleccionado",
                use_container_width=True,
                disabled=not capabilities.can_edit_project,
            ):
                record = next(item for item in records if item.project_id == selected)
                st.session_state.project = store.load(record.directory)
                st.session_state.project_dir = str(record.directory)
                _request_project_widget_reset()
                _reset_artifacts()
                st.rerun()
        else:
            st.caption("Aún no hay proyectos guardados.")

        title = st.text_input(
            "Título",
            project.title,
            key=f"title-{project.project_id}",
            disabled=not capabilities.can_edit_project,
        )
        if title != project.title:
            project.title = title.strip() or "Diálogo sin título"
            project.touch()
        if st.button(
            "Guardar proyecto",
            type="primary",
            use_container_width=True,
            disabled=not capabilities.can_edit_project,
        ):
            try:
                _ensure_saved(store)
                st.toast("Proyecto guardado")
            except (OSError, ValueError) as exc:
                st.error(str(exc))

        st.divider()
        st.markdown("#### Configuración")
        pause = st.number_input(
            "Pausa entre intervenciones (ms)",
            min_value=0,
            max_value=5000,
            value=project.pause_ms,
            step=50,
            key=f"pause-{project.project_id}",
        )
        if pause != project.pause_ms:
            project.pause_ms = int(pause)
            project.touch()
            _reset_artifacts()
        st.checkbox("Incluir WAV", value=True, disabled=True)
        st.checkbox(
            "Habilitar MP3",
            value=bool(diagnostics["ffmpeg"]),
            disabled=not bool(diagnostics["ffmpeg"]),
            key="enable_mp3",
        )


def _render_header(project: DialogueProject, capabilities: ProjectCapabilities) -> None:
    st.markdown('<div class="studio-kicker">Estudio de voz académico</div>', unsafe_allow_html=True)
    st.title(project.title)
    st.markdown(
        '<p class="studio-lead">Escribe, asigna voces y ensambla un diálogo local sin '
        "enviar el texto ni el audio a la nube.</p>",
        unsafe_allow_html=True,
    )
    description = st.text_area(
        "Descripción",
        project.description,
        height=72,
        placeholder="Contexto, objetivo o notas del diálogo…",
        key=f"description-{project.project_id}",
        disabled=not capabilities.can_edit_project,
    )
    if description != project.description:
        project.description = description
        project.touch()
    metrics = project_metrics(project)
    columns = st.columns(4)
    columns[0].metric("Intervenciones", metrics["utterances"])
    columns[1].metric("Generadas", metrics["generated"])
    columns[2].metric("Duración", f"{metrics['duration_seconds']:.1f} s")
    columns[3].metric("Pendientes", metrics["pending"])


def _clear_diagnostics_cache() -> None:
    clear = getattr(system_diagnostics, "clear", None)
    if callable(clear):
        clear()


def _speechnote_models(diagnostics: dict[str, object]) -> dict[str, str]:
    models = diagnostics.get("models", [])
    if not isinstance(models, (list, tuple)):
        return {}
    return {
        str(model.model_id): str(model.label)
        for model in models
        if getattr(model, "model_id", None)
    }


def _remember_speechnote_voice_catalog(diagnostics: dict[str, object]) -> None:
    current = _speechnote_models(diagnostics)
    if not current:
        return
    catalog = dict(st.session_state.get("speechnote_voice_catalog", {}))
    catalog.update(current)
    st.session_state.speechnote_voice_catalog = catalog


def _mib(value: object) -> str:
    return f"{int(value)} MiB" if isinstance(value, int) else "—"


def _render_qwen_backend(paths: AppPaths, diagnostics: dict[str, object]) -> None:
    raw_status = diagnostics.get("qwen", {})
    status = raw_status if isinstance(raw_status, dict) else {}
    raw_capabilities = diagnostics.get("qwen_capabilities", {})
    qwen_capabilities = raw_capabilities if isinstance(raw_capabilities, dict) else {}
    raw_preflight = diagnostics.get("qwen_preflight")
    preflight = raw_preflight if isinstance(raw_preflight, dict) else {}
    state = str(status.get("state", "offline"))
    state_labels = {
        "offline": "Apagado",
        "starting": "Iniciando",
        "starting_worker": "Iniciando worker",
        "cpu_emergency": "CPU de emergencia",
        "idle": "Disponible",
        "blocked": "Bloqueado",
        "gpu_fault": "Fallo GPU",
        "loading_model": "Cargando modelo",
        "generating": "Generando",
        "validating": "Validando",
        "error": "Error",
    }
    allowed = preflight.get("allowed") is True
    warnings = preflight.get("warnings", [])
    blockers = preflight.get("blockers", [])
    if state in {"gpu_fault", "error"}:
        safety_label = "Fallo"
    elif blockers or (preflight and not allowed):
        safety_label = "Bloqueado"
    elif warnings:
        safety_label = "Advertencia"
    elif allowed:
        safety_label = "Seguro según preflight"
    else:
        safety_label = "Sin comprobar"
    with st.expander("Seguridad GPU de Qwen", expanded=state != "offline" or bool(blockers)):
        summary = st.columns(5)
        summary[0].metric("Seguridad", safety_label)
        summary[1].metric("Servicio", state_labels.get(state, state))
        summary[2].metric("GPU", str(preflight.get("gpu_name") or status.get("gpu") or "—"))
        summary[3].metric(
            "Temperatura",
            f"{preflight['temperature_c']} °C"
            if isinstance(preflight.get("temperature_c"), int)
            else "—",
        )
        summary[4].metric(
            "Uso GPU",
            f"{preflight['gpu_util_percent']}%"
            if isinstance(preflight.get("gpu_util_percent"), int)
            else "—",
        )
        memory = st.columns(4)
        memory[0].metric("VRAM usada", _mib(preflight.get("vram_used_mb")))
        memory[1].metric("VRAM libre", _mib(preflight.get("vram_free_mb")))
        memory[2].metric("VRAM total", _mib(preflight.get("vram_total_mb")))
        memory[3].metric("Worker PID", str(status.get("worker_pid") or "—"))
        st.caption(
            f"Modelo · {status.get('model', DEFAULT_MODEL)}  |  "
            f"driver · {preflight.get('driver_version', '—')}  |  "
            f"Torch · {preflight.get('runtime_torch_version', status.get('torch', '—'))}  |  "
            f"CUDA · {preflight.get('cuda_version', status.get('cuda_version', '—'))}  |  "
            f"BF16 · {'sí' if preflight.get('bf16_available', status.get('bf16')) else '—'}  |  "
            f"dtype · {status.get('dtype', 'bfloat16')}  |  "
            f"atención · {status.get('attention', 'sdpa')}  |  salida · 24000 Hz"
        )
        queue_state = status.get("queue", [])
        st.caption(
            f"Modelo cargado · {'sí' if status.get('model_loaded') else 'no'}  |  "
            f"inactividad · {float(status.get('idle_seconds', 0)):.1f} s  |  "
            f"cola · {len(queue_state) if isinstance(queue_state, list) else 0}"
        )
        speakers = qwen_capabilities.get("speakers", FALLBACK_SPEAKERS)
        languages = qwen_capabilities.get("languages", FALLBACK_LANGUAGES)
        st.caption(f"Voces · {len(speakers)}  |  Idiomas · {len(languages)}")
        st.info(
            "Qwen utilizará CUDA en una GPU que también maneja pantallas. Esta mitigación reduce "
            "el riesgo, pero no garantiza que una pantalla nunca se congele. El modelo 0.6B no "
            "admite instrucciones emocionales, VoiceDesign ni clonación de voz."
        )
        if blockers:
            st.error("Generación bloqueada para proteger la sesión gráfica.")
            for blocker in blockers:
                st.error(str(blocker))
        for warning in warnings if isinstance(warnings, (list, tuple)) else []:
            st.warning(str(warning))
        actions = preflight.get("recommended_actions", [])
        for action in actions if isinstance(actions, (list, tuple)) else []:
            if "code --disable-gpu" in str(action):
                st.code("code --disable-gpu .", language="bash")
            else:
                st.caption(str(action))
        graphics = preflight.get("graphics_processes", [])
        compute = preflight.get("compute_processes", [])
        with st.expander("Procesos y eventos observados"):
            st.write("Procesos gráficos", graphics or "Ninguno detectado")
            st.write("Procesos de cómputo", compute or "Ninguno detectado")
            st.write("Xid recientes", preflight.get("recent_xid_events", []) or "Ninguno")
        if status.get("last_error"):
            st.error(str(status["last_error"]))
        active_policy = status.get("policy")
        if not isinstance(active_policy, dict):
            try:
                active_policy = load_gpu_safety_policy(paths.qwen_gpu_policy).to_dict()
            except ValueError:
                active_policy = GpuSafetyPolicy().to_dict()
        cpu_policy_enabled = active_policy.get("allow_cpu_fallback") is True
        if cpu_policy_enabled:
            st.warning("Modo CPU de emergencia: muy lento. Sólo para diagnóstico o frases cortas.")
            cpu_confirmation = st.checkbox(
                "Activar explícitamente CPU de emergencia para esta sesión",
                value=bool(st.session_state.get("qwen_cpu_emergency_confirmed")),
                key="qwen-cpu-emergency-confirmation",
                help="Nunca se activa automáticamente después de un fallo GPU.",
            )
            if cpu_confirmation != bool(
                st.session_state.get("qwen_cpu_emergency_confirmed")
            ):
                st.session_state.qwen_cpu_emergency_confirmed = cpu_confirmation
                if cpu_confirmation:
                    st.session_state.qwen_session_confirmed = False
                st.rerun()
        controls = st.columns(5)
        if controls[0].button(
            "Ejecutar preflight",
            use_container_width=True,
        ):
            try:
                manager = QwenBackendManager(paths)
                if state == "offline":
                    manager.preflight()
                else:
                    manager.client.preflight()
                _clear_diagnostics_cache()
                st.rerun()
            except (OSError, ValueError, QwenClientError) as exc:
                st.error(str(exc))
        if cpu_policy_enabled and st.button(
            "Iniciar CPU de emergencia",
            disabled=(
                state != "offline"
                or not st.session_state.get("qwen_cpu_emergency_confirmed")
            ),
            use_container_width=True,
        ):
            try:
                manager = QwenBackendManager(paths)
                manager.start(
                    execution_mode="cpu",
                    confirm_cpu_fallback=True,
                )
                _clear_diagnostics_cache()
                st.rerun()
            except (OSError, ValueError, QwenClientError) as exc:
                st.error(str(exc))
        if controls[1].button(
            "Iniciar Qwen de forma segura",
            disabled=state != "offline" or not allowed,
            use_container_width=True,
        ):
            try:
                manager = QwenBackendManager(paths)
                manager.start()
                _clear_diagnostics_cache()
                st.rerun()
            except (OSError, ValueError, QwenClientError) as exc:
                st.error(str(exc))
        if controls[2].button(
            "Descargar modelo",
            disabled=state == "offline" or not bool(status.get("model_loaded")),
            use_container_width=True,
        ):
            try:
                manager = QwenBackendManager(paths)
                manager.client.unload()
                _clear_diagnostics_cache()
                st.rerun()
            except QwenClientError as exc:
                st.error(str(exc))
        if controls[3].button(
            "Detener worker",
            disabled=state == "offline" or not bool(status.get("worker_alive")),
            use_container_width=True,
        ):
            try:
                manager = QwenBackendManager(paths)
                manager.client.stop_worker()
                _clear_diagnostics_cache()
                st.rerun()
            except QwenClientError as exc:
                st.error(str(exc))
        if controls[4].button(
            "Detener servicio",
            disabled=state == "offline",
            use_container_width=True,
        ):
            try:
                manager = QwenBackendManager(paths)
                manager.stop()
                _clear_diagnostics_cache()
                st.rerun()
            except (OSError, QwenClientError) as exc:
                st.error(str(exc))

        raw_diagnostic = diagnostics.get("qwen_diagnostic")
        if isinstance(raw_diagnostic, dict):
            diagnostic = raw_diagnostic
        else:
            local_policy = status.get("policy")
            if not isinstance(local_policy, dict):
                local_policy = GpuSafetyPolicy().to_dict()
            diagnostic = {
                "schema_version": 1,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "application_version": __version__,
                "policy": local_policy,
                "preflight": preflight or None,
                "worker": {
                    key: status.get(key)
                    for key in (
                        "state",
                        "worker_pid",
                        "worker_alive",
                        "worker_exit_code",
                        "model_loaded",
                    )
                },
                "metrics": [status.get("latest_gpu_metric")]
                if status.get("latest_gpu_metric")
                else [],
                "errors": [status.get("last_error")] if status.get("last_error") else [],
                "outputs": [],
            }
        filename_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        st.download_button(
            "Descargar diagnóstico",
            data=json.dumps(diagnostic, ensure_ascii=False, indent=2, sort_keys=True),
            file_name=f"qwen-gpu-diagnostic-{filename_stamp}.json",
            mime="application/json",
            use_container_width=True,
        )

        if allowed and not st.session_state.get("qwen_session_confirmed"):
            st.warning(
                "Preflight aprobado. Qwen utilizará CUDA en una GPU que también maneja "
                "pantallas. Cierra aplicaciones gráficas pesadas para reducir el riesgo."
            )
            if st.checkbox(
                "Entiendo el riesgo compartido y habilitar Qwen durante esta sesión",
                key="qwen-risk-confirmation",
            ):
                st.session_state.qwen_session_confirmed = True
                st.rerun()
        elif st.session_state.get("qwen_session_confirmed"):
            st.success("Preflight confirmado para esta sesión segura.")

        with st.expander("Política GPU activa y editable"):
            policy_text = st.text_area(
                "JSON de política local",
                json.dumps(active_policy, ensure_ascii=False, indent=2, sort_keys=True),
                height=320,
                key="qwen-gpu-policy-json",
                help="Los valores predeterminados son prudentes para este equipo, no universales.",
            )
            if st.button("Guardar política GPU", key="save-qwen-gpu-policy"):
                try:
                    decoded = json.loads(policy_text)
                    if not isinstance(decoded, dict):
                        raise ValueError("La política debe ser un objeto JSON")
                    policy = GpuSafetyPolicy.from_mapping(decoded)
                    paths.ensure()
                    atomic_write_text(paths.qwen_gpu_policy, policy_json(policy))
                    st.session_state.qwen_session_confirmed = False
                    st.session_state.qwen_cpu_emergency_confirmed = False
                    _clear_diagnostics_cache()
                    st.success("Política GPU guardada; vuelve a ejecutar el preflight.")
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    st.error(str(exc))


def _render_recovery(
    project: DialogueProject,
    store: ProjectStore,
    capabilities: ProjectCapabilities,
) -> None:
    notice = st.session_state.get("recovery_notice")
    if notice:
        st.success(str(notice))
        st.session_state.recovery_notice = None
    current = st.session_state.project_dir
    if not current:
        return
    directory = Path(current)
    report = inspect_interrupted_synthesis(project, directory)
    partials = human_recording_partials(directory)
    ambient_partials = ambient_track_partials(directory)
    if not report.items and not partials and not ambient_partials:
        return
    if partials:
        st.warning(
            f"Se detectaron {len(partials)} archivos parciales de importación humana. "
            "No se usarán como audio final."
        )
        if st.button(
            "Limpiar importaciones humanas parciales",
            disabled=capabilities.has_active_synthesis,
        ):
            removed = cleanup_human_recording_partials(directory)
            st.session_state.recovery_notice = (
                f"Importaciones parciales eliminadas de forma segura: {removed}."
            )
            st.rerun()
    if ambient_partials:
        st.warning(
            f"Se detectaron {len(ambient_partials)} archivos ambientales parciales. "
            "No se usarán como pista activa."
        )
        if st.button(
            "Limpiar importaciones ambientales parciales",
            disabled=capabilities.has_active_synthesis,
        ):
            removed = cleanup_ambient_track_partials(directory)
            st.session_state.recovery_notice = (
                f"Importaciones ambientales parciales eliminadas de forma segura: {removed}."
            )
            st.rerun()
    if not report.items:
        return
    st.warning(
        f"Se detectaron {report.affected_count} síntesis interrumpidas. "
        "El proyecto sigue siendo editable."
    )
    proposed_labels = {
        "mark_ready": "Recuperar WAV válido como listo",
        "mark_stale": "Marcar como pendiente de regeneración",
        "preserve_partial": "Conservar como .partial y marcar pendiente",
    }
    audio_labels = {
        "valid": "válido",
        "missing": "ausente",
        "invalid": "inválido",
        "mismatched": "no corresponde a la intervención",
    }
    with st.expander("Detalle de recuperación"):
        for item in report.items:
            st.write(
                f"Intervención {item.order:02d} · WAV {audio_labels[item.audio_state]} · "
                f"{proposed_labels[item.proposed_action]}"
            )
    if st.button(
        "Recuperar síntesis interrumpida",
        type="primary",
        disabled=capabilities.has_active_synthesis,
    ):
        recovered = recover_interrupted_synthesis(project, directory)
        if recovered.changed:
            store.save(project, directory)
            st.session_state.recovery_notice = (
                f"Recuperación completada: {recovered.recovered_ready} WAV válidos y "
                f"{recovered.converted_recoverable} pendientes."
            )
        st.rerun()


def _model_options(
    project: DialogueProject, diagnostics: dict[str, object]
) -> tuple[list[str], dict[str, str]]:
    current = _speechnote_models(diagnostics)
    catalog = dict(st.session_state.get("speechnote_voice_catalog", {}))
    labels = {voice_id: str(label) for voice_id, label in catalog.items()}
    labels.update(current)
    for speaker in project.speakers:
        config = speaker.tts_config
        if (
            config.provider == "speechnote"
            and config.voice_id
            and config.voice_id not in labels
        ):
            labels[config.voice_id] = config.voice_label or config.voice_id
    displayed = {
        voice_id: (
            label if voice_id in current else f"{label} · guardada; no detectada ahora"
        )
        for voice_id, label in labels.items()
    }
    return list(labels), displayed


QWEN_VOICE_LABELS = {
    "aiden": "Aiden",
    "dylan": "Dylan",
    "eric": "Eric",
    "ono_anna": "Ono Anna",
    "ryan": "Ryan",
    "serena": "Serena",
    "sohee": "Sohee",
    "uncle_fu": "Uncle Fu",
    "vivian": "Vivian",
}
QWEN_LANGUAGE_LABELS = {
    "auto": "Automático",
    "chinese": "Chino",
    "english": "Inglés",
    "french": "Francés",
    "german": "Alemán",
    "italian": "Italiano",
    "japanese": "Japonés",
    "korean": "Coreano",
    "portuguese": "Portugués",
    "russian": "Ruso",
    "spanish": "Español",
}
PROVIDER_LABELS = {"speechnote": "Speech Note", "qwen": "Qwen3-TTS"}


def _qwen_options(diagnostics: dict[str, object]) -> tuple[list[str], list[str]]:
    raw = diagnostics.get("qwen_capabilities", {})
    capabilities = raw if isinstance(raw, dict) else {}
    speakers = [str(value).lower() for value in capabilities.get("speakers", FALLBACK_SPEAKERS)]
    languages = [str(value).lower() for value in capabilities.get("languages", FALLBACK_LANGUAGES)]
    return speakers or list(FALLBACK_SPEAKERS), languages or list(FALLBACK_LANGUAGES)


def _qwen_defaults(config: SpeakerTTSConfig) -> dict[str, int | float]:
    options = dict(DEFAULT_GENERATION_OPTIONS)
    options.update(config.generation_options)
    return options


def _selectbox_model_default(
    state: Container[str],
    key: str,
    options: list[str],
    selected: str,
) -> dict[str, int]:
    """Provide a model default only before Streamlit owns this widget key."""

    if key in state:
        return {}
    return {"index": options.index(selected)}


def _sampling_controls(
    config: SpeakerTTSConfig,
    *,
    key_prefix: str,
    disabled: bool,
) -> tuple[dict[str, int | float], bool]:
    reset_marker = f"{key_prefix}-reset-pending"
    suffixes = ("seed", "max-new-tokens", "temperature", "top-p", "top-k", "repetition")
    if st.session_state.pop(reset_marker, False):
        for suffix in suffixes:
            st.session_state.pop(f"{key_prefix}-{suffix}", None)
    values = _qwen_defaults(config)
    seed = st.number_input(
        "Semilla",
        min_value=0,
        max_value=4_294_967_295,
        value=int(values["seed"]),
        step=1,
        key=f"{key_prefix}-seed",
        disabled=disabled,
        help="Se aplica dentro de un contexto Torch que restaura el RNG al terminar.",
    )
    max_tokens = st.number_input(
        "Máximo de tokens",
        min_value=64,
        max_value=8192,
        value=int(values["max_new_tokens"]),
        step=64,
        key=f"{key_prefix}-max-new-tokens",
        disabled=disabled,
    )
    columns = st.columns(2)
    temperature = columns[0].number_input(
        "Temperatura",
        min_value=0.1,
        max_value=2.0,
        value=float(values["temperature"]),
        step=0.05,
        key=f"{key_prefix}-temperature",
        disabled=disabled,
    )
    top_p = columns[1].number_input(
        "Top-p",
        min_value=0.1,
        max_value=1.0,
        value=float(values["top_p"]),
        step=0.05,
        key=f"{key_prefix}-top-p",
        disabled=disabled,
    )
    top_k = columns[0].number_input(
        "Top-k",
        min_value=1,
        max_value=200,
        value=int(values["top_k"]),
        step=1,
        key=f"{key_prefix}-top-k",
        disabled=disabled,
    )
    repetition = columns[1].number_input(
        "Penalización de repetición",
        min_value=0.8,
        max_value=2.0,
        value=float(values["repetition_penalty"]),
        step=0.05,
        key=f"{key_prefix}-repetition",
        disabled=disabled,
    )
    reset = st.button(
        "Restablecer opciones",
        key=f"{key_prefix}-reset",
        disabled=disabled,
    )
    if reset:
        st.session_state[reset_marker] = True
    return (
        dict(DEFAULT_GENERATION_OPTIONS)
        if reset
        else {
            "seed": int(seed),
            "max_new_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "repetition_penalty": float(repetition),
        },
        reset,
    )


def _test_voice(
    paths: AppPaths,
    speaker: SpeakerProfile,
    *,
    text: str | None = None,
    state_key: str = "preview_voice",
) -> None:
    config = speaker.tts_config
    destination = paths.temporary / f"voice-test-{uuid4().hex}.wav"
    test_text = text or f"Hola, soy {speaker.name}. Esta es una prueba de voz."
    with st.spinner(f"Probando la voz de {speaker.name}…"):
        if config.provider == "qwen":
            def action() -> object:
                return QwenClient().synthesize(
                    text=test_text,
                    speaker=config.voice_id,
                    language=config.language,
                    generation_options=_qwen_defaults(config),
                    output_path=destination,
                )
        else:
            def action() -> object:
                return synthesize_text(
                    config.voice_id,
                    test_text,
                    destination,
                    paths.root,
                    probe=probe_audio,
                )
        run_with_synthesis_state(
            GLOBAL_SYNTHESIS_COORDINATOR,
            f"voice-test-{config.provider}-{config.voice_id}",
            destination,
            st.session_state.session_token,
            action,
        )
        probe_audio(destination)
    previous = st.session_state.get(state_key)
    if previous:
        previous_path = Path(previous)
        if (
            previous_path.parent == paths.temporary
            and previous_path.name.startswith("voice-test-")
            and previous_path.suffix == ".wav"
        ):
            previous_path.unlink(missing_ok=True)
    st.session_state[state_key] = str(destination)
    st.toast("Prueba de voz lista")


def _queue_speaker_widget_reset(speaker_id: str) -> None:
    pending = set(st.session_state.get("speaker_widget_resets", []))
    pending.add(speaker_id)
    st.session_state.speaker_widget_resets = sorted(pending)


def _apply_speaker_widget_resets(project: DialogueProject) -> None:
    pending = set(st.session_state.pop("speaker_widget_resets", []))
    for speaker_id in pending:
        prefixes = (
            f"speaker-provider-{speaker_id}",
            f"speaker-voice-{speaker_id}",
            f"speaker-language-{speaker_id}",
            f"speaker-qwen-{speaker_id}-",
        )
        for key in list(st.session_state):
            if any(key == prefix or key.startswith(prefix) for prefix in prefixes):
                st.session_state.pop(key, None)
        for utterance in project.utterances:
            if utterance.speaker_id == speaker_id:
                st.session_state.pop(
                    f"utterance-audio-source-{utterance.utterance_id}",
                    None,
                )


def _render_speakers(
    project: DialogueProject,
    paths: AppPaths,
    diagnostics: dict[str, object],
    capabilities: ProjectCapabilities,
) -> None:
    st.markdown("## Hablantes")
    st.caption("Cada voz se aplica a todas las intervenciones de ese hablante.")
    _apply_speaker_widget_resets(project)
    speech_options, speech_labels = _model_options(project, diagnostics)
    current_speech_models = _speechnote_models(diagnostics)
    preserved_speech_models = st.session_state.get("speechnote_voice_catalog", {})
    configured_speech_models = {
        speaker.tts_config.voice_id
        for speaker in project.speakers
        if speaker.tts_config.provider == "speechnote" and speaker.tts_config.voice_id
    }
    st.caption(
        "Speech Note · "
        f"{len(current_speech_models)} disponibles ahora · "
        f"{len(preserved_speech_models)} conservadas · "
        f"{len(configured_speech_models)} configuradas"
    )
    qwen_voices, qwen_languages = _qwen_options(diagnostics)
    for speaker in list(project.speakers):
        config = speaker.tts_config
        color = COLORS.get(speaker.color_key, COLORS["accent"])
        with st.container(border=True, key=f"speaker-card-{speaker.speaker_id}"):
            st.markdown(
                f'<div class="speaker-rule" style="background:{color}"></div>',
                unsafe_allow_html=True,
            )
            columns = st.columns([1.1, 1.1, 0.8])
            name = columns[0].text_input(
                "Nombre",
                speaker.name,
                key=f"speaker-name-{speaker.speaker_id}",
                disabled=not capabilities.can_edit_project,
            )
            if name.strip() and name != speaker.name:
                update_speaker_name(project, speaker.speaker_id, name)
                _reset_artifacts()
            provider = columns[1].selectbox(
                "Motor de voz",
                list(PROVIDER_LABELS),
                index=list(PROVIDER_LABELS).index(config.provider),
                format_func=lambda value: PROVIDER_LABELS[value],
                key=f"speaker-provider-{speaker.speaker_id}",
                disabled=not capabilities.can_edit_project,
            )
            if provider != config.provider:
                if provider == "qwen":
                    replacement = SpeakerTTSConfig(
                        provider="qwen",
                        voice_id=qwen_voices[0],
                        voice_label=QWEN_VOICE_LABELS.get(qwen_voices[0], qwen_voices[0]),
                        language="spanish" if project.language.startswith("es") else "auto",
                        generation_options=dict(DEFAULT_GENERATION_OPTIONS),
                    )
                else:
                    voice_id = speech_options[0] if speech_options else ""
                    replacement = SpeakerTTSConfig(
                        provider="speechnote",
                        voice_id=voice_id,
                        voice_label=speech_labels.get(voice_id, voice_id),
                    )
                update_speaker_tts(project, speaker.speaker_id, replacement)
                _queue_speaker_widget_reset(speaker.speaker_id)
                _reset_artifacts()
                st.rerun()
            color_key = columns[2].selectbox(
                "Color",
                list(COLORS),
                index=list(COLORS).index(speaker.color_key) if speaker.color_key in COLORS else 2,
                format_func=lambda value: value.capitalize(),
                key=f"speaker-color-{speaker.speaker_id}",
                disabled=not capabilities.can_edit_project,
            )
            if color_key != speaker.color_key:
                speaker.color_key = color_key
                project.touch()

            if config.provider == "qwen":
                voice_id = config.voice_id if config.voice_id in qwen_voices else qwen_voices[0]
                voice_key = f"speaker-voice-{speaker.speaker_id}"
                voice = st.selectbox(
                    "Voz",
                    qwen_voices,
                    format_func=lambda value: QWEN_VOICE_LABELS.get(value, value),
                    key=voice_key,
                    disabled=not capabilities.can_edit_project,
                    **_selectbox_model_default(
                        st.session_state, voice_key, qwen_voices, voice_id
                    ),
                )
                language_id = (
                    config.language if config.language in qwen_languages else qwen_languages[0]
                )
                language = st.selectbox(
                    "Idioma",
                    qwen_languages,
                    index=qwen_languages.index(language_id),
                    format_func=lambda value: QWEN_LANGUAGE_LABELS.get(value, value.title()),
                    key=f"speaker-language-{speaker.speaker_id}",
                    disabled=not capabilities.can_edit_project,
                )
                st.caption(
                    "Qwen 0.6B no admite instrucciones emocionales; sólo se envían voz, "
                    "idioma y opciones de sampling confirmadas."
                )
                with st.expander("Opciones avanzadas de generación"):
                    generation_options, reset = _sampling_controls(
                        config,
                        key_prefix=f"speaker-qwen-{speaker.speaker_id}",
                        disabled=not capabilities.can_edit_project,
                    )
                updated = SpeakerTTSConfig(
                    provider="qwen",
                    voice_id=voice,
                    voice_label=QWEN_VOICE_LABELS.get(voice, voice),
                    language=language,
                    generation_options=generation_options,
                )
                qwen_changed = (
                    updated.voice_id != config.voice_id
                    or updated.language != config.language
                    or generation_options != _qwen_defaults(config)
                )
                if qwen_changed:
                    update_speaker_tts(project, speaker.speaker_id, updated)
                    _reset_artifacts()
                    if reset:
                        st.rerun()
            else:
                if speech_options:
                    current = (
                        config.voice_id if config.voice_id in speech_options else speech_options[0]
                    )
                    voice_key = f"speaker-voice-{speaker.speaker_id}"
                    voice = st.selectbox(
                        "Voz",
                        speech_options,
                        format_func=lambda value: speech_labels[value],
                        key=voice_key,
                        disabled=not capabilities.can_edit_project,
                        **_selectbox_model_default(
                            st.session_state, voice_key, speech_options, current
                        ),
                    )
                    if voice != config.voice_id:
                        update_speaker_voice(
                            project, speaker.speaker_id, voice, speech_labels[voice]
                        )
                        _reset_artifacts()
                else:
                    st.text_input(
                        "ID de voz",
                        config.voice_id,
                        disabled=True,
                        help="Abre Speech Note y actualiza el diagnóstico.",
                    )
            actions = st.columns([1, 1, 3])
            provider_available = (
                capabilities.qwen_available
                if config.provider == "qwen"
                else capabilities.speechnote_available
            )
            if actions[0].button(
                "Probar voz",
                key=f"test-voice-{speaker.speaker_id}",
                disabled=(
                    not config.voice_id
                    or not provider_available
                    or capabilities.has_active_synthesis
                ),
            ):
                try:
                    _test_voice(paths, speaker)
                    _clear_diagnostics_cache()
                except (
                    OSError,
                    ValueError,
                    SpeechNoteError,
                    QwenClientError,
                    SynthesisBusyError,
                ) as exc:
                    st.error(str(exc))
            in_use = any(item.speaker_id == speaker.speaker_id for item in project.utterances)
            if actions[1].button(
                "Eliminar",
                key=f"delete-speaker-{speaker.speaker_id}",
                disabled=in_use or len(project.speakers) == 1,
                help="Reasigna sus intervenciones primero." if in_use else None,
            ):
                try:
                    remove_speaker(project, speaker.speaker_id)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    preview = st.session_state.preview_voice
    if preview and Path(preview).is_file():
        st.caption("Última prueba de voz")
        st.audio(preview, format="audio/wav")

    with st.expander("Añadir hablante"):
        name = st.text_input(
            "Nombre",
            placeholder="Narradora",
            key="new-speaker-name",
            disabled=not capabilities.can_edit_project,
        )
        new_provider = st.selectbox(
            "Motor de voz",
            list(PROVIDER_LABELS),
            format_func=lambda value: PROVIDER_LABELS[value],
            key="new-speaker-provider",
            disabled=not capabilities.can_edit_project,
        )
        if new_provider == "qwen":
            new_voice = st.selectbox(
                "Voz Qwen",
                qwen_voices,
                format_func=lambda value: QWEN_VOICE_LABELS.get(value, value),
                key="new-speaker-qwen-voice",
                disabled=not capabilities.can_edit_project,
            )
            new_language = st.selectbox(
                "Idioma Qwen",
                qwen_languages,
                index=(
                    qwen_languages.index("spanish") if "spanish" in qwen_languages else 0
                ),
                format_func=lambda value: QWEN_LANGUAGE_LABELS.get(value, value.title()),
                key="new-speaker-qwen-language",
                disabled=not capabilities.can_edit_project,
            )
            new_tts = SpeakerTTSConfig(
                provider="qwen",
                voice_id=new_voice,
                voice_label=QWEN_VOICE_LABELS.get(new_voice, new_voice),
                language=new_language,
                generation_options=dict(DEFAULT_GENERATION_OPTIONS),
            )
        else:
            new_voice = st.selectbox(
                "Voz Speech Note",
                speech_options or [""],
                format_func=lambda value: speech_labels.get(value, "Sin voces detectadas"),
                key="new-speaker-speechnote-voice",
                disabled=not capabilities.can_edit_project,
            )
            new_tts = SpeakerTTSConfig(
                provider="speechnote",
                voice_id=new_voice,
                voice_label=speech_labels.get(new_voice, new_voice),
            )
        color = st.selectbox(
            "Color",
            list(COLORS),
            index=2,
            format_func=lambda value: value.capitalize(),
            disabled=not capabilities.can_edit_project,
        )
        if st.button(
            "Crear hablante",
            type="primary",
            key="create-speaker",
            disabled=not capabilities.can_edit_project,
        ):
            if not name.strip():
                st.error("Escribe un nombre para el hablante")
            else:
                add_speaker(
                    project,
                    name,
                    new_tts.voice_id,
                    new_tts.voice_label,
                    color,
                    tts=new_tts,
                )
                st.rerun()


def _render_qwen_gallery(
    project: DialogueProject,
    paths: AppPaths,
    diagnostics: dict[str, object],
    capabilities: ProjectCapabilities,
) -> None:
    qwen_voices, qwen_languages = _qwen_options(diagnostics)
    with st.expander("Explorar voces Qwen"):
        st.caption(
            "Compara voces con el mismo texto. Los previews usan una caché separada y no "
            "modifican los audios del diálogo."
        )
        text = st.text_area(
            "Texto de prueba Qwen",
            value="Hola. Esta es una comparación breve de voces en español.",
            key="qwen-gallery-text",
            height=90,
        )
        language = st.selectbox(
            "Idioma de la comparativa",
            qwen_languages,
            index=qwen_languages.index("spanish") if "spanish" in qwen_languages else 0,
            format_func=lambda value: QWEN_LANGUAGE_LABELS.get(value, value.title()),
            key="qwen-gallery-language",
        )
        default_voices = [
            voice for voice in ("serena", "vivian", "ryan") if voice in qwen_voices
        ]
        selected_voices = st.multiselect(
            "Voces para comparar",
            qwen_voices,
            default=default_voices,
            format_func=lambda value: QWEN_VOICE_LABELS.get(value, value),
            key="qwen-gallery-voices",
        )
        gallery_config = SpeakerTTSConfig(
            provider="qwen",
            voice_id=selected_voices[0] if selected_voices else qwen_voices[0],
            language=language,
            generation_options=dict(st.session_state.qwen_gallery_options),
        )
        with st.expander("Opciones de sampling de la comparativa"):
            options, reset = _sampling_controls(
                gallery_config,
                key_prefix="qwen-gallery",
                disabled=capabilities.has_active_synthesis,
            )
        st.session_state.qwen_gallery_options = options
        actions = st.columns(2)
        if actions[0].button(
            "Generar comparativa",
            type="primary",
            disabled=(
                not capabilities.qwen_available
                or capabilities.has_active_synthesis
                or not text.strip()
                or not selected_voices
            ),
            use_container_width=True,
        ):
            with st.spinner("Generando previews Qwen secuencialmente…"):
                records = generate_qwen_previews(
                    paths=paths,
                    text=text,
                    voice_ids=list(selected_voices),
                    language=language,
                    generation_options=options,
                    session_token=st.session_state.session_token,
                    coordinator=GLOBAL_SYNTHESIS_COORDINATOR,
                    client=QwenClient(),
                    execution_mode=(
                        "cpu"
                        if st.session_state.get("qwen_cpu_emergency_confirmed")
                        else "cuda"
                    ),
                    confirm_cpu_fallback=bool(
                        st.session_state.get("qwen_cpu_emergency_confirmed")
                    ),
                )
            st.session_state.qwen_gallery_records = records
            _clear_diagnostics_cache()
            st.rerun()
        if actions[1].button(
            "Limpiar previews",
            disabled=capabilities.has_active_synthesis,
            use_container_width=True,
        ):
            removed = clear_qwen_previews(paths)
            st.session_state.qwen_gallery_records = []
            st.toast(f"Previews eliminados: {removed}")
            st.rerun()
        if reset:
            st.rerun()

        records = st.session_state.qwen_gallery_records
        speaker_ids = [speaker.speaker_id for speaker in project.speakers]
        speaker_names = {speaker.speaker_id: speaker.name for speaker in project.speakers}
        preview_root = (paths.temporary / "qwen-previews").resolve(strict=False)
        for record in records:
            if not isinstance(record, QwenPreview):
                continue
            with st.container(border=True, key=f"qwen-preview-{record.fingerprint}"):
                st.markdown(f"### {QWEN_VOICE_LABELS.get(record.voice_id, record.voice_id)}")
                if record.error:
                    st.error(record.error)
                    continue
                if record.path is None:
                    st.error("El preview no está disponible")
                    continue
                resolved = record.path.resolve(strict=False)
                if preview_root not in resolved.parents or not resolved.is_file():
                    st.error("La ruta del preview ya no es válida")
                    continue
                st.audio(str(resolved), format="audio/wav")
                cache_label = " · caché" if record.cached else ""
                st.caption(
                    f"Duración · {record.duration_seconds or 0:.2f} s  |  "
                    f"Generación · {record.elapsed_seconds or 0:.2f} s{cache_label}"
                )
                columns = st.columns([2, 1])
                target = columns[0].selectbox(
                    "Asignar al personaje",
                    speaker_ids,
                    format_func=lambda value: speaker_names[value],
                    key=f"qwen-preview-target-{record.fingerprint}",
                )
                if columns[1].button(
                    "Asignar esta voz al personaje",
                    key=f"qwen-preview-assign-{record.fingerprint}",
                    use_container_width=True,
                ):
                    update_speaker_tts(
                        project,
                        target,
                        SpeakerTTSConfig(
                            provider="qwen",
                            voice_id=record.voice_id,
                            voice_label=QWEN_VOICE_LABELS.get(
                                record.voice_id, record.voice_id
                            ),
                            language=record.language,
                            generation_options=dict(options),
                        ),
                    )
                    _queue_speaker_widget_reset(target)
                    _reset_artifacts()
                    st.toast("Voz Qwen asignada")
                    st.rerun()


def _run_generation(
    project: DialogueProject,
    store: ProjectStore,
    paths: AppPaths,
    utterance_ids: list[str],
) -> None:
    active = GLOBAL_SYNTHESIS_COORDINATOR.active
    if active is not None:
        active_utterance = next(
            (item for item in project.utterances if item.utterance_id == active.utterance_id),
            None,
        )
        label = f" {active_utterance.order:02d}" if active_utterance else ""
        st.info(f"Sintetizando intervención{label}…")
        return
    directory = _ensure_saved(store)
    progress = st.progress(0, text="Preparando síntesis…")
    failures = 0
    try:
        total = len(utterance_ids)
        for index, utterance_id in enumerate(utterance_ids, start=1):
            utterance = next(
                item for item in project.utterances if item.utterance_id == utterance_id
            )
            voice = project.speaker(utterance.speaker_id)
            tts = effective_tts_config(project, utterance)
            if utterance.audio_source_kind == "human_recording":
                progress.progress(
                    (index - 1) / total,
                    text=(
                        f"Intervención {index} de {total} · {voice.name} · "
                        "reutilizando grabación humana"
                    ),
                )
                try:
                    reuse_human_recording(project, directory, utterance_id)
                except (OSError, RuntimeError, ValueError) as exc:
                    failures += 1
                    st.error(f"Intervención {utterance.order}: {exc}")
                finally:
                    store.save(project, directory)
                progress.progress(
                    index / total,
                    text=f"Intervención {index} de {total} completada",
                )
                continue
            output_paths = prepare_generation_paths(directory, utterance, paths.root)
            progress.progress(
                (index - 1) / total,
                text=(
                    f"Intervención {index} de {total} · {voice.name} · "
                    f"{PROVIDER_LABELS[tts.provider]} / {tts.voice_id} · sintetizando"
                ),
            )
            try:
                run_with_synthesis_state(
                    GLOBAL_SYNTHESIS_COORDINATOR,
                    utterance_id,
                    output_paths.raw,
                    st.session_state.session_token,
                    lambda current_id=utterance_id, current_paths=output_paths: generate_utterance(
                        project,
                        directory,
                        current_id,
                        paths.root,
                        output_paths=current_paths,
                        global_rules=st.session_state.global_pronunciation_rules,
                        allow_pronunciation_fallback=bool(
                            st.session_state.get(
                                f"utterance-pronunciation-fallback-{current_id}",
                                False,
                            )
                        ),
                        qwen_execution_mode=(
                            "cpu"
                            if st.session_state.get("qwen_cpu_emergency_confirmed")
                            else "cuda"
                        ),
                        confirm_cpu_fallback=bool(
                            st.session_state.get("qwen_cpu_emergency_confirmed")
                        ),
                    ),
                )
                if st.session_state.global_pronunciation_rules:
                    GlobalPronunciationStore(paths).save(
                        st.session_state.global_pronunciation_rules
                    )
                if tts.provider == "speechnote":
                    st.session_state.external_actions_enabled = True
            except SynthesisBusyError:
                failures += 1
                st.info(f"Sintetizando intervención {utterance.order:02d}…")
            except (OSError, RuntimeError, ValueError) as exc:
                failures += 1
                if "invocación externa está deshabilitada" in str(exc).lower():
                    st.session_state.external_actions_enabled = False
                st.error(f"Intervención {utterance.order}: {exc}")
            finally:
                store.save(project, directory)
            progress.progress(index / total, text=f"Intervención {index} de {total} completada")
        _reset_artifacts()
        if not failures:
            st.toast("Síntesis completada")
    finally:
        GLOBAL_SYNTHESIS_COORDINATOR.clear_abandoned()
        _clear_diagnostics_cache()


def _generate_one(
    project: DialogueProject,
    store: ProjectStore,
    paths: AppPaths,
    utterance_id: str,
) -> None:
    _run_generation(project, store, paths, [utterance_id])


def _render_utterance_tts_override(
    project: DialogueProject,
    utterance: Utterance,
    diagnostics: dict[str, object],
    *,
    disabled: bool,
) -> None:
    speech_options, speech_labels = _model_options(project, diagnostics)
    qwen_voices, qwen_languages = _qwen_options(diagnostics)
    existing = utterance.tts_override
    enabled = st.checkbox(
        "Usar configuración de voz específica",
        value=existing is not None,
        key=f"utterance-override-enabled-{utterance.utterance_id}",
        disabled=disabled,
    )
    if enabled != (existing is not None):
        if enabled:
            base = project.speaker(utterance.speaker_id).tts_config
            replacement = UtteranceTTSOverride(
                provider=base.provider,
                voice_id=base.voice_id,
                language=base.language,
                generation_options=dict(base.generation_options),
            )
        else:
            replacement = None
        update_utterance_tts_override(project, utterance.utterance_id, replacement)
        _reset_artifacts()
        st.rerun()
    if not enabled or existing is None:
        return

    effective = effective_tts_config(project, utterance)
    provider = st.selectbox(
        "Motor de voz para esta intervención",
        list(PROVIDER_LABELS),
        index=list(PROVIDER_LABELS).index(effective.provider),
        format_func=lambda value: PROVIDER_LABELS[value],
        key=f"utterance-provider-{utterance.utterance_id}",
        disabled=disabled,
    )
    if provider == "qwen":
        current_voice = (
            effective.voice_id if effective.voice_id in qwen_voices else qwen_voices[0]
        )
        voice = st.selectbox(
            "Voz Qwen para esta intervención",
            qwen_voices,
            index=qwen_voices.index(current_voice),
            format_func=lambda value: QWEN_VOICE_LABELS.get(value, value),
            key=f"utterance-qwen-voice-{utterance.utterance_id}",
            disabled=disabled,
        )
        current_language = (
            effective.language if effective.language in qwen_languages else qwen_languages[0]
        )
        language = st.selectbox(
            "Idioma Qwen para esta intervención",
            qwen_languages,
            index=qwen_languages.index(current_language),
            format_func=lambda value: QWEN_LANGUAGE_LABELS.get(value, value.title()),
            key=f"utterance-qwen-language-{utterance.utterance_id}",
            disabled=disabled,
        )
        st.caption("El modelo 0.6B no admite un override de instrucción emocional.")
        with st.expander("Opciones avanzadas del override"):
            options, reset = _sampling_controls(
                effective,
                key_prefix=f"utterance-qwen-{utterance.utterance_id}",
                disabled=disabled,
            )
    else:
        current_voice = (
            effective.voice_id if effective.voice_id in speech_options else ""
        )
        choices = speech_options or [current_voice]
        voice = st.selectbox(
            "Voz Speech Note para esta intervención",
            choices,
            index=choices.index(current_voice) if current_voice in choices else 0,
            format_func=lambda value: speech_labels.get(value, value or "Sin voz detectada"),
            key=f"utterance-speechnote-voice-{utterance.utterance_id}",
            disabled=disabled,
        )
        language = effective.language
        options = {}
        reset = False
    base = project.speaker(utterance.speaker_id).tts_config
    current_options = _qwen_defaults(effective) if provider == "qwen" else {}
    desired_changed = (
        provider != effective.provider
        or voice != effective.voice_id
        or language != effective.language
        or options != current_options
    )
    updated = UtteranceTTSOverride(
        provider=provider if provider != base.provider else None,
        voice_id=voice if voice != base.voice_id else None,
        language=language if language != base.language else None,
        generation_options={
            name: value
            for name, value in options.items()
            if value != _qwen_defaults(base).get(name)
        }
        if provider == "qwen"
        else {},
    )
    if desired_changed:
        update_utterance_tts_override(project, utterance.utterance_id, updated)
        _reset_artifacts()
        if reset:
            st.rerun()


def _cached_individual_mp3(
    paths: AppPaths,
    utterance: Utterance,
    audio: Path | None,
) -> Path | None:
    if audio is None:
        return None
    digest = utterance.sha256
    try:
        candidate = individual_mp3_path(paths.temporary, utterance.utterance_id, digest or "")
    except ValueError:
        candidate = individual_mp3_path(
            paths.temporary,
            utterance.utterance_id,
            sha256_file(audio),
        )
    return candidate if is_mp3_file(candidate) else None


def _render_individual_exports(
    column_wav: object,
    column_mp3: object,
    project: DialogueProject,
    utterance: Utterance,
    speaker: SpeakerProfile,
    audio: Path | None,
    paths: AppPaths,
    diagnostics: dict[str, object],
    capabilities: ProjectCapabilities,
) -> None:
    wav_name = individual_export_filename(
        project.title,
        utterance.order,
        speaker.name,
        "wav",
    )
    mp3_name = individual_export_filename(
        project.title,
        utterance.order,
        speaker.name,
        "mp3",
    )
    wav_key = individual_export_widget_key(utterance.utterance_id, "wav")
    mp3_key = individual_export_widget_key(utterance.utterance_id, "mp3")
    human = utterance.audio_source_kind == "human_recording"
    wav_label = "WAV normalizado" if human else "Crear WAV"
    mp3_download_label = "Descargar MP3 derivado" if human else "Descargar MP3"
    mp3_create_label = "Crear MP3 derivado" if human else "Crear MP3"
    if audio is None:
        column_wav.download_button(  # type: ignore[attr-defined]
            wav_label,
            data=b"",
            file_name=wav_name,
            mime="audio/wav",
            key=wav_key,
            disabled=True,
            use_container_width=True,
        )
    else:
        source = individual_wav_source(audio)
        with source.open("rb") as handle:
            column_wav.download_button(  # type: ignore[attr-defined]
                wav_label,
                data=handle,
                file_name=wav_name,
                mime="audio/wav",
                key=wav_key,
                on_click="ignore",
                use_container_width=True,
            )

    cached_mp3 = _cached_individual_mp3(paths, utterance, audio)
    if cached_mp3 is not None:
        with cached_mp3.open("rb") as handle:
            column_mp3.download_button(  # type: ignore[attr-defined]
                mp3_download_label,
                data=handle,
                file_name=mp3_name,
                mime="audio/mpeg",
                key=mp3_key,
                on_click="ignore",
                use_container_width=True,
            )
        return

    can_create_mp3 = (
        audio is not None
        and bool(diagnostics["ffmpeg"])
        and not capabilities.has_active_synthesis
    )
    if column_mp3.button(  # type: ignore[attr-defined]
        mp3_create_label,
        key=f"intervention-create-mp3-{utterance.utterance_id}",
        disabled=not can_create_mp3,
        use_container_width=True,
    ):
        try:
            assert audio is not None
            _, reused = prepare_individual_mp3(
                audio,
                paths.temporary,
                utterance.utterance_id,
            )
            st.toast("MP3 ya disponible" if reused else "MP3 individual listo para descargar")
            st.rerun()
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(f"No se pudo crear el MP3 individual: {exc}")


def _render_human_recording(
    project: DialogueProject,
    utterance: Utterance,
    store: ProjectStore,
    paths: AppPaths,
    *,
    disabled: bool,
) -> None:
    recording = utterance.human_recording
    if recording is not None:
        size_mib = recording.original_size_bytes / (1024 * 1024)
        st.caption(
            f"Archivo · {recording.original_filename}  |  "
            f"Duración · {recording.duration_seconds:.2f} s  |  "
            f"Formato · {recording.original_codec} ({recording.media_type})"
        )
        st.caption(
            f"Original · {recording.original_sample_rate} Hz, "
            f"{recording.original_channels} canal(es), {size_mib:.2f} MiB  |  "
            "Normalización · lista, WAV PCM mono 48000 Hz  |  "
            f"Importada · {recording.imported_at}"
        )
        project_dir = Path(st.session_state.project_dir) if st.session_state.project_dir else None
        original = (
            _safe_audio(project_dir, recording.original_relative_path)
            if project_dir is not None
            else None
        )
        normalized = (
            _safe_audio(project_dir, recording.normalized_relative_path)
            if project_dir is not None
            else None
        )
        if normalized is not None:
            st.audio(str(normalized), format="audio/wav")
        else:
            st.error(
                f"Falta la grabación humana normalizada de la intervención {utterance.order}."
            )
        downloads = st.columns(2)
        if original is not None:
            with original.open("rb") as handle:
                downloads[0].download_button(
                    "Descargar original humano",
                    data=handle,
                    file_name=recording.original_filename,
                    mime=recording.media_type,
                    key=f"human-original-{utterance.utterance_id}",
                    on_click="ignore",
                    use_container_width=True,
                )
        if normalized is not None:
            with normalized.open("rb") as handle:
                downloads[1].download_button(
                    "Descargar WAV normalizado",
                    data=handle,
                    file_name=f"grabacion-{utterance.order:02d}.wav",
                    mime="audio/wav",
                    key=f"human-normalized-{utterance.utterance_id}",
                    on_click="ignore",
                    use_container_width=True,
                )

    uploaded = st.file_uploader(
        "Subir grabación" if recording is None else "Reemplazar grabación",
        type=[suffix.lstrip(".") for suffix in SUPPORTED_HUMAN_AUDIO_TYPES],
        key=f"human-upload-{utterance.utterance_id}",
        disabled=disabled,
        help="Importa un archivo existente; este control no activa el micrófono.",
    )
    replacement_confirmed = recording is None
    if uploaded is not None and recording is not None:
        replacement_confirmed = st.checkbox(
            "Confirmo que deseo reemplazar la grabación activa",
            key=f"human-replace-confirm-{utterance.utterance_id}",
            disabled=disabled,
        )
    if uploaded is not None and st.button(
        "Importar grabación" if recording is None else "Reemplazar grabación",
        key=f"human-import-{utterance.utterance_id}",
        type="primary",
        disabled=disabled or not replacement_confirmed,
    ):
        try:
            directory = _ensure_saved(store)
            with st.spinner("Validando y normalizando grabación…"):
                import_human_recording_bytes(
                    project,
                    directory,
                    utterance.utterance_id,
                    uploaded.getvalue(),
                    uploaded.name,
                    paths.temporary,
                )
                store.save(project, directory)
            _reset_artifacts()
            _request_project_widget_reset()
            st.toast("Grabación humana lista")
            st.rerun()
        except (OSError, RuntimeError, ValueError, HumanRecordingError) as exc:
            st.error(str(exc))

    if recording is not None:
        confirm_delete = st.checkbox(
            "Confirmo que deseo eliminar los archivos administrados de esta grabación",
            key=f"human-delete-confirm-{utterance.utterance_id}",
            disabled=disabled,
        )
        if st.button(
            "Eliminar grabación",
            key=f"human-delete-{utterance.utterance_id}",
            disabled=disabled or not confirm_delete,
        ):
            try:
                directory = _ensure_saved(store)
                delete_human_recording(
                    project,
                    directory,
                    utterance.utterance_id,
                )
                store.save(project, directory)
                _reset_artifacts()
                _request_project_widget_reset()
                st.toast("Grabación eliminada")
                st.rerun()
            except (OSError, RuntimeError, ValueError, HumanRecordingError) as exc:
                st.error(str(exc))


def _render_utterance_audio_source(
    project: DialogueProject,
    utterance: Utterance,
    store: ProjectStore,
    paths: AppPaths,
    *,
    disabled: bool,
) -> None:
    source_key = f"utterance-audio-source-{utterance.utterance_id}"
    selected = st.selectbox(
        "Origen del audio",
        list(AUDIO_SOURCE_LABELS),
        index=list(AUDIO_SOURCE_LABELS).index(utterance.audio_source_kind),
        format_func=lambda value: AUDIO_SOURCE_LABELS[value],
        key=source_key,
        disabled=disabled,
    )
    if selected != utterance.audio_source_kind:
        needs_confirmation = (
            utterance.audio_source_kind == "human_recording"
            and utterance.human_recording is not None
            and selected != "human_recording"
        )
        if needs_confirmation:
            st.warning("Esta intervención utiliza una grabación humana.")
            action = st.radio(
                "Al cambiar el origen",
                ("conservar", "eliminar", "cancelar"),
                format_func=lambda value: {
                    "conservar": "Cambiar origen y conservar grabación",
                    "eliminar": "Cambiar origen y eliminar grabación",
                    "cancelar": "Cancelar",
                }[value],
                key=f"human-source-action-{utterance.utterance_id}",
                disabled=disabled,
            )
            if st.button(
                "Confirmar cambio de origen",
                key=f"human-source-confirm-{utterance.utterance_id}",
                disabled=disabled,
            ):
                if action == "cancelar":
                    _request_project_widget_reset()
                    st.rerun()
                directory = _ensure_saved(store)
                set_utterance_audio_source(
                    project,
                    directory,
                    utterance.utterance_id,
                    selected,
                    delete_preserved_recording=action == "eliminar",
                )
                store.save(project, directory)
                _reset_artifacts()
                _request_project_widget_reset()
                st.rerun()
        else:
            directory = _ensure_saved(store)
            set_utterance_audio_source(
                project,
                directory,
                utterance.utterance_id,
                selected,
            )
            store.save(project, directory)
            _reset_artifacts()
            _request_project_widget_reset()
            st.rerun()

    if utterance.audio_source_kind == "human_recording":
        st.info(
            "Esta intervención utiliza una grabación humana; "
            "la generación TTS está desactivada."
        )
        _render_human_recording(
            project,
            utterance,
            store,
            paths,
            disabled=disabled,
        )


def _render_utterances(
    project: DialogueProject,
    store: ProjectStore,
    paths: AppPaths,
    diagnostics: dict[str, object],
    capabilities: ProjectCapabilities,
) -> None:
    st.markdown("## Intervenciones")
    st.caption("La síntesis sólo comienza al pulsar un botón de generación.")
    speaker_ids = [speaker.speaker_id for speaker in project.speakers]
    speaker_names = {speaker.speaker_id: speaker.name for speaker in project.speakers}
    directory = Path(st.session_state.project_dir) if st.session_state.project_dir else None
    for index, utterance in enumerate(list(project.utterances)):
        utterance_capabilities, audio = _utterance_capabilities(
            project, utterance, directory, capabilities
        )
        speaker = project.speaker(utterance.speaker_id)
        color = COLORS.get(speaker.color_key, COLORS["accent"])
        with st.container(border=True, key=f"utterance-card-{utterance.utterance_id}"):
            st.markdown(
                f'<div class="speaker-rule" style="background:{color}"></div>'
                '<div class="utterance-head">'
                f'<span class="utterance-number">Intervención {utterance.order:02d}</span>'
                f'<span class="status-chip">{STATUS_LABELS[utterance.status]}</span></div>',
                unsafe_allow_html=True,
            )
            selected_speaker = st.selectbox(
                "Hablante",
                speaker_ids,
                index=speaker_ids.index(utterance.speaker_id),
                format_func=lambda value: speaker_names[value],
                key=f"utterance-speaker-{utterance.utterance_id}",
                disabled=not utterance_capabilities.can_edit,
            )
            text = st.text_area(
                "Texto",
                utterance.text,
                height=112,
                placeholder="Escribe esta intervención…",
                key=f"utterance-text-{utterance.utterance_id}",
                disabled=not utterance_capabilities.can_edit,
            )
            if selected_speaker != utterance.speaker_id or text != utterance.text:
                update_utterance(
                    project,
                    utterance.utterance_id,
                    text=text,
                    speaker_id=selected_speaker,
                )
                _reset_artifacts()
            _render_utterance_audio_source(
                project,
                utterance,
                store,
                paths,
                disabled=not utterance_capabilities.can_edit,
            )
            with st.expander("Override de voz"):
                _render_utterance_tts_override(
                    project,
                    utterance,
                    diagnostics,
                    disabled=(
                        not utterance_capabilities.can_edit
                        or utterance.audio_source_kind == "human_recording"
                    ),
                )
            with st.expander("Pronunciación"):
                render_utterance_pronunciation(
                    project,
                    utterance,
                    paths,
                    disabled=not utterance_capabilities.can_edit,
                )
            if utterance.duration_seconds is not None:
                st.caption(f"Duración · {utterance.duration_seconds:.2f} s")
            if human_recording_text_changed(utterance):
                st.warning(
                    "El texto cambió después de asociar la grabación. "
                    "Revisa que el audio todavía corresponda al guion."
                )
            if capabilities.active_utterance_id == utterance.utterance_id:
                st.info(f"Sintetizando intervención {utterance.order:02d}…")
            elif utterance.status in {"error", "stale"}:
                st.warning(RECOVERABLE_MESSAGE)
            utterance_capabilities, audio = _utterance_capabilities(
                project, utterance, directory, capabilities
            )
            if utterance_capabilities.can_play and audio:
                with st.expander("Escuchar"):
                    st.audio(str(audio), format="audio/wav")
            actions = st.columns([1.25, 1, 1, 0.5, 0.5, 0.9, 0.9])
            generate_label = (
                "Regenerar"
                if utterance.audio_relative_path or utterance.status in {"ready", "stale", "error"}
                else "Generar"
            )
            if actions[0].button(
                generate_label,
                key=f"generate-{utterance.utterance_id}",
                type="primary",
                disabled=not utterance_capabilities.can_synthesize,
            ):
                _generate_one(project, store, paths, utterance.utterance_id)
                st.rerun()
            _render_individual_exports(
                actions[1],
                actions[2],
                project,
                utterance,
                speaker,
                audio,
                paths,
                diagnostics,
                capabilities,
            )
            if audio is None:
                st.caption("Genera primero esta intervención para exportar su audio.")
            elif not bool(diagnostics["ffmpeg"]):
                st.caption("El WAV está disponible; para crear MP3 se necesita FFmpeg.")
            if actions[3].button(
                "↑",
                key=f"up-{utterance.utterance_id}",
                disabled=index == 0 or not utterance_capabilities.can_edit,
                help="Subir",
            ):
                move_utterance(project, utterance.utterance_id, -1)
                _reset_artifacts()
                st.rerun()
            if actions[4].button(
                "↓",
                key=f"down-{utterance.utterance_id}",
                disabled=(
                    index == len(project.utterances) - 1 or not utterance_capabilities.can_edit
                ),
                help="Bajar",
            ):
                move_utterance(project, utterance.utterance_id, 1)
                _reset_artifacts()
                st.rerun()
            if actions[5].button(
                "Duplicar",
                key=f"duplicate-{utterance.utterance_id}",
                disabled=not utterance_capabilities.can_edit,
            ):
                duplicate_utterance(project, utterance.utterance_id)
                _reset_artifacts()
                st.rerun()
            if actions[6].button(
                "Eliminar",
                key=f"delete-{utterance.utterance_id}",
                disabled=not utterance_capabilities.can_edit,
            ):
                delete_utterance(
                    project,
                    utterance.utterance_id,
                    project_dir=directory,
                )
                _reset_artifacts()
                st.rerun()
    if st.button("＋ Añadir intervención", disabled=not capabilities.can_edit_project):
        add_utterance(project)
        st.rerun()


def _render_ambient_track(
    project: DialogueProject,
    store: ProjectStore,
    paths: AppPaths,
    diagnostics: dict[str, object],
    capabilities: ProjectCapabilities,
) -> None:
    st.markdown("## Pista ambiental y efectos")
    st.info("La voz siempre tendrá prioridad sobre el fondo.")
    st.caption(
        "Esta versión admite una pista ambiental continua por proyecto. "
        "Los efectos puntuales quedan reservados para una fase posterior."
    )
    track = project.ambient_track
    disabled = not capabilities.can_edit_project or capabilities.has_active_synthesis
    uploaded = st.file_uploader(
        "Subir pista" if track is None else "Reemplazar pista",
        type=[suffix.lstrip(".") for suffix in SUPPORTED_AMBIENT_AUDIO_TYPES],
        key=f"ambient-upload-{project.project_id}",
        disabled=disabled,
        help="Se conservará el archivo original y se creará un WAV mono a 48000 Hz.",
    )
    replacement_confirmed = track is None
    if uploaded is not None and track is not None:
        replacement_confirmed = st.checkbox(
            "Confirmo que deseo reemplazar la pista ambiental activa",
            key=f"ambient-replace-confirm-{project.project_id}",
            disabled=disabled,
        )
    if uploaded is not None and st.button(
        "Importar pista" if track is None else "Reemplazar pista",
        key=f"ambient-import-{project.project_id}",
        type="primary",
        disabled=disabled or not replacement_confirmed,
    ):
        try:
            directory = _ensure_saved(store)
            with st.spinner("Validando y normalizando pista ambiental…"):
                import_ambient_track_bytes(
                    project,
                    directory,
                    uploaded.getvalue(),
                    uploaded.name,
                    paths.temporary,
                )
                store.save(project, directory)
            _reset_ambient_artifacts()
            _request_project_widget_reset()
            st.toast("Pista ambiental lista")
            st.rerun()
        except (OSError, RuntimeError, ValueError, AmbientTrackError) as exc:
            st.error(str(exc))

    track = project.ambient_track
    if track is None:
        st.caption("Sube WAV, MP3, M4A, AAC, FLAC, OGG u Opus para preparar el fondo.")
        return
    project_dir = Path(st.session_state.project_dir) if st.session_state.project_dir else None
    original = (
        _safe_audio(project_dir, track.original_relative_path)
        if project_dir is not None
        else None
    )
    normalized = (
        _safe_audio(project_dir, track.normalized_relative_path)
        if project_dir is not None
        else None
    )
    size_mib = track.original_size_bytes / (1024 * 1024)
    st.caption(
        f"{track.original_filename} · {track.duration_seconds:.2f} s · "
        f"{track.original_codec} · {size_mib:.2f} MiB"
    )
    playback = st.columns(2)
    if original is not None:
        with playback[0]:
            st.markdown("**Reproducir original**")
            st.audio(str(original), format=track.media_type)
            with original.open("rb") as handle:
                st.download_button(
                    "Pista ambiental original",
                    data=handle,
                    file_name=track.original_filename,
                    mime=track.media_type,
                    key=f"ambient-original-{project.project_id}",
                    on_click="ignore",
                    use_container_width=True,
                )
    else:
        playback[0].error("Falta el archivo ambiental original.")
    if normalized is not None:
        with playback[1]:
            st.markdown("**Reproducir normalizada**")
            st.audio(str(normalized), format="audio/wav")
            with normalized.open("rb") as handle:
                st.download_button(
                    "Pista ambiental normalizada",
                    data=handle,
                    file_name="pista-ambiental-normalizada.wav",
                    mime="audio/wav",
                    key=f"ambient-normalized-{project.project_id}",
                    on_click="ignore",
                    use_container_width=True,
                )
    else:
        playback[1].error("Falta el WAV ambiental normalizado.")

    modes = ("once", "loop", "trim")
    mode_labels = {
        "once": "Una vez",
        "loop": "Repetir hasta terminar la voz",
        "trim": "Recortar",
    }
    with st.form(f"ambient-settings-{project.project_id}"):
        mode = st.selectbox(
            "Modo",
            modes,
            index=modes.index(track.loop_mode),
            format_func=lambda value: mode_labels[value],
            key=f"ambient-mode-{project.project_id}",
            disabled=disabled,
        )
        first_row = st.columns(2)
        offset = first_row[0].number_input(
            "Inicio en segundos",
            min_value=0.0,
            max_value=7200.0,
            value=float(track.start_offset_seconds),
            step=0.1,
            key=f"ambient-offset-{project.project_id}",
            disabled=disabled,
        )
        gain = first_row[1].slider(
            "Volumen del fondo (dB)",
            min_value=float(MIN_AMBIENT_GAIN_DB),
            max_value=float(MAX_AMBIENT_GAIN_DB),
            value=float(track.gain_db),
            step=1.0,
            key=f"ambient-gain-{project.project_id}",
            disabled=disabled,
        )
        ducking = st.checkbox(
            "Ducking de voz",
            value=track.ducking_enabled,
            key=f"ambient-ducking-{project.project_id}",
            disabled=disabled,
        )
        duck_row = st.columns(3)
        reduction = duck_row[0].number_input(
            "Reducción durante voz (dB)",
            min_value=0.0,
            max_value=36.0,
            value=float(track.ducking_reduction_db),
            step=1.0,
            key=f"ambient-reduction-{project.project_id}",
            disabled=disabled or not ducking,
        )
        attack = duck_row[1].number_input(
            "Attack (ms)",
            min_value=0.01,
            max_value=2000.0,
            value=float(track.attack_ms),
            step=5.0,
            key=f"ambient-attack-{project.project_id}",
            disabled=disabled or not ducking,
        )
        release = duck_row[2].number_input(
            "Release (ms)",
            min_value=0.01,
            max_value=9000.0,
            value=float(track.release_ms),
            step=50.0,
            key=f"ambient-release-{project.project_id}",
            disabled=disabled or not ducking,
        )
        fade_row = st.columns(3)
        fade_in = fade_row[0].number_input(
            "Fade in (s)",
            min_value=0.0,
            max_value=30.0,
            value=float(track.fade_in_seconds),
            step=0.1,
            key=f"ambient-fade-in-{project.project_id}",
            disabled=disabled,
        )
        fade_out = fade_row[1].number_input(
            "Fade out (s)",
            min_value=0.0,
            max_value=30.0,
            value=float(track.fade_out_seconds),
            step=0.1,
            key=f"ambient-fade-out-{project.project_id}",
            disabled=disabled,
        )
        crossfade = fade_row[2].number_input(
            "Crossfade de loop (s)",
            min_value=0.0,
            max_value=10.0,
            value=float(track.crossfade_seconds),
            step=0.05,
            key=f"ambient-crossfade-{project.project_id}",
            disabled=disabled or mode != "loop",
        )
        limiter = st.checkbox(
            "Limiter final",
            value=track.limiter_enabled,
            key=f"ambient-limiter-{project.project_id}",
            disabled=disabled,
        )
        settings_saved = st.form_submit_button(
            "Guardar ajustes ambientales",
            disabled=disabled,
            use_container_width=True,
        )
    if settings_saved:
        try:
            update_ambient_track(
                project,
                loop_mode=mode,
                start_offset_seconds=float(offset),
                gain_db=float(gain),
                ducking_enabled=bool(ducking),
                ducking_reduction_db=float(reduction),
                attack_ms=float(attack),
                release_ms=float(release),
                fade_in_seconds=float(fade_in),
                fade_out_seconds=float(fade_out),
                limiter_enabled=bool(limiter),
                crossfade_seconds=float(crossfade),
            )
            directory = _ensure_saved(store)
            store.save(project, directory)
            _reset_ambient_artifacts()
            st.toast("Ajustes ambientales guardados")
            st.rerun()
        except (OSError, RuntimeError, ValueError, AmbientTrackError) as exc:
            st.error(str(exc))

    voice_master = Path(st.session_state.master_wav) if st.session_state.master_wav else None
    voice_exists = bool(voice_master and voice_master.is_file())
    mix_disabled = (
        disabled
        or not voice_exists
        or normalized is None
        or not bool(diagnostics["ffmpeg"])
    )
    actions = st.columns(2)
    if actions[0].button(
        "Generar vista previa (20 s)",
        key=f"ambient-preview-button-{project.project_id}",
        disabled=mix_disabled,
        use_container_width=True,
    ):
        try:
            assert voice_master is not None and project_dir is not None
            preview = paths.temporary / "ambient-previews" / f"{project.project_id}.wav"
            with st.spinner("Mezclando vista previa con FFmpeg…"):
                mix_ambient_with_voice(
                    voice_master,
                    project_dir,
                    project.ambient_track,
                    preview,
                    preview_seconds=20,
                )
            st.session_state.ambient_preview = str(preview)
            st.toast("Vista previa ambiental lista")
            st.rerun()
        except (OSError, RuntimeError, ValueError, AmbientTrackError) as exc:
            st.error(str(exc))
    if actions[1].button(
        "Generar master mezclado",
        key=f"ambient-mix-button-{project.project_id}",
        disabled=mix_disabled,
        use_container_width=True,
    ):
        try:
            assert voice_master is not None and project_dir is not None
            destination = project_dir / "exports" / "master-mixed.wav"
            with st.spinner("Mezclando master completo con FFmpeg…"):
                mix_ambient_with_voice(
                    voice_master,
                    project_dir,
                    project.ambient_track,
                    destination,
                )
            st.session_state.master_mixed_wav = str(destination)
            st.session_state.master_mixed_mp3 = None
            st.session_state.project_zip = None
            st.toast("Master mezclado listo")
            st.rerun()
        except (OSError, RuntimeError, ValueError, AmbientTrackError) as exc:
            st.error(str(exc))
    if not voice_exists:
        st.caption("Construye primero el master de voz para habilitar vista previa y mezcla.")
    preview_path = (
        Path(st.session_state.ambient_preview)
        if st.session_state.ambient_preview
        else None
    )
    if preview_path is not None and preview_path.is_file():
        st.markdown("### Vista previa mezclada")
        st.audio(str(preview_path), format="audio/wav")

    confirm_delete = st.checkbox(
        "Confirmo que deseo eliminar los archivos administrados de esta pista",
        key=f"ambient-delete-confirm-{project.project_id}",
        disabled=disabled,
    )
    if st.button(
        "Eliminar pista",
        key=f"ambient-delete-{project.project_id}",
        disabled=disabled or not confirm_delete,
    ):
        try:
            assert project_dir is not None
            delete_ambient_track(project, project_dir)
            store.save(project, project_dir)
            _reset_ambient_artifacts()
            _request_project_widget_reset()
            st.toast("Pista ambiental eliminada")
            st.rerun()
        except (OSError, RuntimeError, ValueError, AmbientTrackError) as exc:
            st.error(str(exc))


def _render_global_actions(
    project: DialogueProject,
    store: ProjectStore,
    paths: AppPaths,
    diagnostics: dict[str, object],
) -> None:
    project_dir = Path(st.session_state.project_dir) if st.session_state.project_dir else None
    capabilities = _project_capabilities(project, diagnostics, project_dir)
    st.markdown("## Mezcla y exportación")
    pending = [
        item.utterance_id
        for item in project.utterances
        if item.status in {"draft", "stale", "error"}
        and (
            item.audio_source_kind == "human_recording"
            or (
                item.text.strip()
                and effective_tts_config(project, item).voice_id
            )
        )
    ]
    all_nonempty = [
        item.utterance_id
        for item in project.utterances
        if item.audio_source_kind == "human_recording"
        or (item.text.strip() and effective_tts_config(project, item).voice_id)
    ]
    can_generate_all = len(all_nonempty) == len(project.utterances) and bool(all_nonempty)

    def providers_available(utterance_ids: list[str]) -> bool:
        selected = [
            item for item in project.utterances if item.utterance_id in utterance_ids
        ]
        return all(
            True
            if item.audio_source_kind == "human_recording"
            else (
                capabilities.qwen_available
                if effective_tts_config(project, item).provider == "qwen"
                else capabilities.speechnote_available
            )
            for item in selected
        )

    controls = st.columns(4)
    if controls[0].button(
        "Generar pendientes",
        type="primary",
        disabled=(
            not pending
            or capabilities.has_active_synthesis
            or not providers_available(pending)
        ),
        use_container_width=True,
    ):
        _run_generation(project, store, paths, pending)
        st.rerun()
    if controls[1].button(
        "Generar todas",
        disabled=(
            not can_generate_all
            or capabilities.has_active_synthesis
            or not providers_available(all_nonempty)
        ),
        use_container_width=True,
    ):
        _run_generation(project, store, paths, all_nonempty)
        st.rerun()
    if controls[2].button(
        "Construir diálogo",
        disabled=not capabilities.can_build_master,
        use_container_width=True,
    ):
        try:
            directory = _ensure_saved(store)
            destination, _ = build_master(project, directory)
            st.session_state.master_wav = str(destination)
            st.session_state.master_mp3 = None
            _reset_ambient_artifacts()
            st.toast("WAV maestro listo")
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
    master = Path(st.session_state.master_wav) if st.session_state.master_wav else None
    master_exists = bool(master and master.is_file())
    if controls[3].button(
        "Crear MP3",
        disabled=(
            not master_exists
            or not st.session_state.get("enable_mp3", bool(diagnostics["ffmpeg"]))
            or not bool(diagnostics["ffmpeg"])
            or capabilities.has_active_synthesis
        ),
        use_container_width=True,
    ):
        try:
            assert master is not None
            destination = master.with_suffix(".mp3")
            if destination.exists():
                destination = destination.with_name(f"dialogue-{uuid4().hex[:10]}.mp3")
            export_mp3(master, destination)
            st.session_state.master_mp3 = str(destination)
            st.session_state.project_zip = None
            st.toast("MP3 listo")
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(str(exc))

    master = Path(st.session_state.master_wav) if st.session_state.master_wav else None
    mp3 = Path(st.session_state.master_mp3) if st.session_state.master_mp3 else None
    if master and master.is_file():
        st.markdown("### Voz sin fondo")
        with st.expander("Escuchar voz sin fondo", expanded=True):
            st.audio(str(master), format="audio/wav")
        downloads = st.columns(2)
        with master.open("rb") as handle:
            downloads[0].download_button(
                "Descargar voz sin fondo (WAV)",
                data=handle,
                file_name=f"{project.title}.wav",
                mime="audio/wav",
                use_container_width=True,
            )
        if mp3 and mp3.is_file():
            with mp3.open("rb") as handle:
                downloads[1].download_button(
                    "Descargar voz sin fondo (MP3)",
                    data=handle,
                    file_name=f"{project.title}.mp3",
                    mime="audio/mpeg",
                    use_container_width=True,
                )
    mixed = (
        Path(st.session_state.master_mixed_wav)
        if st.session_state.master_mixed_wav
        else None
    )
    mixed_mp3 = (
        Path(st.session_state.master_mixed_mp3)
        if st.session_state.master_mixed_mp3
        else None
    )
    if mixed is not None and mixed.is_file():
        st.markdown("### Versión mezclada")
        st.audio(str(mixed), format="audio/wav")
        mixed_downloads = st.columns(2)
        with mixed.open("rb") as handle:
            mixed_downloads[0].download_button(
                "Descargar versión mezclada (WAV)",
                data=handle,
                file_name=f"{project.title}-mezclado.wav",
                mime="audio/wav",
                use_container_width=True,
            )
        if mixed_mp3 is not None and mixed_mp3.is_file():
            with mixed_mp3.open("rb") as handle:
                mixed_downloads[1].download_button(
                    "Descargar versión mezclada (MP3)",
                    data=handle,
                    file_name=f"{project.title}-mezclado.mp3",
                    mime="audio/mpeg",
                    use_container_width=True,
                )
        elif mixed_downloads[1].button(
            "Crear MP3 mezclado",
            disabled=(
                not bool(diagnostics["ffmpeg"])
                or capabilities.has_active_synthesis
                or project_dir is None
            ),
            use_container_width=True,
        ):
            try:
                assert project_dir is not None
                prepared, reused = prepare_mixed_master_mp3(
                    mixed,
                    project_dir / "exports",
                )
                st.session_state.master_mixed_mp3 = str(prepared)
                st.session_state.project_zip = None
                st.toast("MP3 mezclado reutilizado" if reused else "MP3 mezclado listo")
                st.rerun()
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(str(exc))
    if st.button(
        "Exportar proyecto ZIP",
        disabled=not capabilities.can_export_project,
        use_container_width=True,
    ):
        try:
            directory = _ensure_saved(store)
            destination = directory / "exports" / f"project-{uuid4().hex[:10]}.zip"
            export_project_zip(
                project,
                directory,
                destination,
                master_wav=master if master and master.is_file() else None,
                master_mp3=mp3 if mp3 and mp3.is_file() else None,
                mixed_wav=mixed if mixed and mixed.is_file() else None,
                mixed_mp3=(
                    mixed_mp3 if mixed_mp3 and mixed_mp3.is_file() else None
                ),
            )
            st.session_state.project_zip = str(destination)
            st.toast("Proyecto portable listo")
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
    project_zip = Path(st.session_state.project_zip) if st.session_state.project_zip else None
    if project_zip and project_zip.is_file():
        with project_zip.open("rb") as handle:
            st.download_button(
                "Descargar proyecto ZIP",
                data=handle,
                file_name=f"{project.title}-proyecto.zip",
                mime="application/zip",
                type="primary",
            )


def main() -> None:
    st.set_page_config(
        page_title="SpeechNote Dialogue Studio",
        page_icon="🎙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        paths, store = _init_state()
    except (OSError, RuntimeError, ValueError) as exc:
        st.error(f"No se pudo preparar la carpeta de trabajo: {exc}")
        st.stop()
    diagnostics = system_diagnostics()
    _remember_speechnote_voice_catalog(diagnostics)
    project: DialogueProject = st.session_state.project
    project_dir = Path(st.session_state.project_dir) if st.session_state.project_dir else None
    capabilities = _project_capabilities(project, diagnostics, project_dir)
    _render_sidebar(paths, store, diagnostics, capabilities)
    _render_header(project, capabilities)
    _render_qwen_backend(paths, diagnostics)
    _render_recovery(project, store, capabilities)
    st.divider()
    render_pronunciation(
        project,
        paths,
        capabilities,
        lambda speaker, text: _test_voice(
            paths,
            speaker,
            text=text,
            state_key="pronunciation_preview_audio",
        ),
    )
    st.divider()
    _render_speakers(project, paths, diagnostics, capabilities)
    _render_qwen_gallery(project, paths, diagnostics, capabilities)
    st.divider()
    _render_utterances(project, store, paths, diagnostics, capabilities)
    st.divider()
    _render_ambient_track(project, store, paths, diagnostics, capabilities)
    st.divider()
    _render_global_actions(project, store, paths, diagnostics)
