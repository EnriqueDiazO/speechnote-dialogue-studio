"""Streamlit interface for the local dialogue studio."""

from __future__ import annotations

import html
import json
from collections.abc import Callable, Container
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import streamlit as st

from . import __version__
from .audio import export_mp3, has_ffmpeg, probe_audio, probe_wave, sha256_file
from .audio_cache import TTSCache
from .dialogue_script import (
    CharacterSpeakerAssignment,
    DialogueScriptValidationError,
    DialogueSpeakerMapping,
    ParsedDialogueScript,
    parse_dialogue_script,
    suggest_character_speaker_matches,
)
from .export import (
    export_project_zip,
    individual_export_filename,
    individual_export_widget_key,
    individual_mp3_path,
    individual_wav_source,
    is_mp3_file,
    prepare_individual_mp3,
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
from .lifecycle import UtteranceLifecycle
from .models import (
    DialogueProject,
    SpeakerProfile,
    SpeakerTTSConfig,
    Utterance,
    UtteranceTTSOverride,
    effective_speaker_tts_config,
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
    BatchSynthesisProgress,
    BatchSynthesisResult,
    BatchSynthesisStatus,
    GenerationPaths,
    add_speaker,
    add_utterance,
    add_voice_profile,
    append_dialogue_script,
    assign_speaker_voice_profile,
    build_effective_synthesis_plan,
    build_master,
    current_utterance_lifecycle,
    delete_utterance,
    duplicate_utterance,
    duplicate_voice_profile,
    generate_pending_utterances,
    generate_utterance,
    insert_utterance,
    insert_utterance_after,
    move_utterance,
    pending_synthesis_summary,
    prepare_generation_paths,
    project_metrics,
    remove_speaker,
    remove_voice_profile,
    update_speaker_name,
    update_speaker_tts,
    update_utterance,
    update_utterance_tts_override,
    update_voice_profile,
)
from .speechnote import SpeechNoteError, open_speechnote
from .srt_export import SRTExportUnavailableError, build_srt, srt_export_filename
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
from .tts import (
    ProviderCapabilities,
    ProviderErrorCode,
    ProviderRegistry,
    ProviderState,
    ProviderStatus,
    ProviderSynthesisError,
    QwenProvider,
    SamplingOptions,
    TTSLanguageInfo,
    TTSModelInfo,
    TTSVoiceInfo,
    create_provider_registry,
)
from .voice_profiles import VoiceBinding, VoiceProfile, VoiceTraits
from .voice_resolver import validate_binding_capabilities

COLORS = {
    "professor": "#D1A65A",
    "student": "#C68EB5",
    "accent": "#66B3A7",
    "blue": "#78A7C1",
    "sage": "#8FB58A",
    "clay": "#C58E72",
}
STATUS_LABELS = {
    UtteranceLifecycle.DRAFT: "○ DRAFT",
    UtteranceLifecycle.DIRTY: "● DIRTY",
    UtteranceLifecycle.READY: "● READY",
    UtteranceLifecycle.ERROR: "⚠ ERROR",
    UtteranceLifecycle.HUMAN: "● HUMAN",
    UtteranceLifecycle.MISSING: "⚠ MISSING",
}
HUMAN_RECORDING_LABEL = "Grabación humana"


@dataclass(frozen=True)
class ProjectCapabilities:
    """Independent UI capabilities; TTS health never controls project editing."""

    can_edit_project: bool
    can_synthesize: bool
    can_build_master: bool
    can_export_project: bool
    has_active_synthesis: bool
    active_utterance_id: str | None
    provider_availability: dict[str, bool]
    provider_capabilities: dict[str, ProviderCapabilities]

    def provider_available(self, provider_id: str) -> bool:
        return self.provider_availability.get(provider_id, False)

    def provider_requires_selection(self, provider_id: str) -> bool:
        capabilities = self.provider_capabilities.get(provider_id)
        return bool(
            capabilities
            and (capabilities.model_selection or capabilities.voice_selection)
        )


@dataclass(frozen=True)
class ProviderDiagnostic:
    status: ProviderStatus
    capabilities: ProviderCapabilities
    models: tuple[TTSModelInfo, ...] = ()
    voices: tuple[TTSVoiceInfo, ...] = ()
    languages: tuple[TTSLanguageInfo, ...] = ()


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
        "ffmpeg": has_ffmpeg(),
        "providers": {},
        "provider_order": [],
        "provider_labels": {},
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
    registry = create_provider_registry(AppPaths.discover().root)
    providers: dict[str, ProviderDiagnostic] = {}
    labels: dict[str, str] = {}
    for provider in registry.list():
        labels[provider.provider_id] = provider.display_name
        try:
            status = provider.get_status()
            capabilities = provider.get_capabilities(status.active_model_id)
            models = provider.list_models() if capabilities.model_selection else ()
            voices = (
                provider.list_voices(status.active_model_id)
                if capabilities.voice_selection
                else ()
            )
            languages = (
                provider.list_languages(status.active_model_id)
                if capabilities.language_selection
                else ()
            )
        except (OSError, RuntimeError, ValueError) as exc:
            status = ProviderStatus(
                provider.provider_id,
                False,
                ProviderState.ERROR,
                message=str(exc),
            )
            capabilities = ProviderCapabilities(synthesis=False)
            models = ()
            voices = ()
            languages = ()
        providers[provider.provider_id] = ProviderDiagnostic(
            status,
            capabilities,
            models,
            voices,
            languages,
        )
        if isinstance(provider, QwenProvider):
            data["qwen"] = dict(provider.backend_health)
            data["qwen_capabilities"] = dict(provider.backend_capabilities)
            data["qwen_preflight"] = provider.backend_preflight
            data["qwen_diagnostic"] = provider.get_backend_diagnostic()
    data["providers"] = providers
    data["provider_order"] = [provider.provider_id for provider in registry.list()]
    data["provider_labels"] = labels
    return data


def _provider_diagnostics(
    diagnostics: dict[str, object],
) -> dict[str, ProviderDiagnostic]:
    """Read common diagnostics, with a compatibility bridge for cached O1 data."""

    raw = diagnostics.get("providers")
    if isinstance(raw, dict) and all(
        isinstance(value, ProviderDiagnostic) for value in raw.values()
    ):
        return {str(key): value for key, value in raw.items()}

    legacy: dict[str, ProviderDiagnostic] = {}
    speech_available = diagnostics.get("speechnote_status") == "available" or (
        diagnostics.get("speechnote_status") is None
        and bool(diagnostics.get("installed"))
        and bool(diagnostics.get("open"))
    )
    active = diagnostics.get("active")
    active_id = getattr(active, "model_id", None)
    speech_models = tuple(
        TTSModelInfo(
            str(model.model_id),
            str(getattr(model, "label", getattr(model, "name", model.model_id))),
            "speechnote",
        )
        for model in diagnostics.get("models", [])
        if getattr(model, "model_id", None)
    )
    legacy["speechnote"] = ProviderDiagnostic(
        ProviderStatus(
            "speechnote",
            speech_available,
            ProviderState.AVAILABLE if speech_available else ProviderState.NOT_INSTALLED,
            message=str(diagnostics["error"]) if diagnostics.get("error") else None,
            version=(
                str(diagnostics["speechnote_version"])
                if diagnostics.get("speechnote_version")
                else None
            ),
            active_model_id=str(active_id) if active_id else None,
        ),
        ProviderCapabilities(model_selection=True),
        speech_models,
    )

    raw_qwen_status = diagnostics.get("qwen", {})
    qwen_status = raw_qwen_status if isinstance(raw_qwen_status, dict) else {}
    qwen_available = qwen_status.get("state") == "idle"
    raw_qwen_caps = diagnostics.get("qwen_capabilities", {})
    qwen_caps = raw_qwen_caps if isinstance(raw_qwen_caps, dict) else {}
    voices = tuple(
        TTSVoiceInfo(str(value).lower(), str(value).replace("_", " ").title(), "qwen")
        for value in qwen_caps.get("speakers", FALLBACK_SPEAKERS)
    )
    languages = tuple(
        TTSLanguageInfo(
            str(value).lower(),
            str(value).replace("_", " ").title(),
            "qwen",
        )
        for value in qwen_caps.get("languages", FALLBACK_LANGUAGES)
    )
    legacy["qwen"] = ProviderDiagnostic(
        ProviderStatus(
            "qwen",
            qwen_available,
            ProviderState.AVAILABLE if qwen_available else ProviderState.NOT_RUNNING,
            message=str(qwen_status["last_error"]) if qwen_status.get("last_error") else None,
            active_model_id=str(qwen_status.get("model") or DEFAULT_MODEL),
        ),
        ProviderCapabilities(
            voice_selection=qwen_caps.get("supports_speaker_selection", True) is True,
            language_selection=qwen_caps.get("supports_language_selection", True) is True,
            instruct_control=qwen_caps.get("supports_instruct") is True,
            voice_cloning=qwen_caps.get("supports_voice_cloning") is True,
            seed_control=qwen_caps.get("supports_sampling_controls", True) is True,
            sampling_controls=qwen_caps.get("supports_sampling_controls", True) is True,
            cpu_execution=True,
            requires_gpu=True,
        ),
        (TTSModelInfo(DEFAULT_MODEL, DEFAULT_MODEL, "qwen"),),
        voices,
        languages,
    )
    return legacy


def _provider_labels(diagnostics: dict[str, object]) -> dict[str, str]:
    raw = diagnostics.get("provider_labels")
    labels = (
        {str(key): str(value) for key, value in raw.items()}
        if isinstance(raw, dict)
        else {}
    )
    defaults = {"speechnote": "Speech Note", "qwen": "Qwen3-TTS"}
    return {
        provider_id: labels.get(provider_id, defaults.get(provider_id, provider_id))
        for provider_id in _provider_diagnostics(diagnostics)
    }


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
        "voice-profile-",
        "new-voice-profile-",
        "dialogue-script-",
        "pronunciation-project-",
        "utterance-pronunciation-",
    )
    for key in list(st.session_state):
        if key.startswith(prefixes):
            st.session_state.pop(key, None)
    st.session_state.qwen_gallery_records = []
    st.session_state.dialogue_script_preview = None
    st.session_state.dialogue_script_preview_source = None
    st.session_state.dialogue_script_errors = ()
    st.session_state.dialogue_script_error_source = None
    st.session_state.last_pending_batch_result = None


def _init_state() -> tuple[AppPaths, ProjectStore]:
    paths = AppPaths.discover()
    store = ProjectStore(paths)
    if "project" not in st.session_state:
        st.session_state.project = DialogueProject.new()
        st.session_state.project_dir = None
        st.session_state.master_wav = None
        st.session_state.master_mp3 = None
        st.session_state.project_zip = None
        st.session_state.preview_voice = None
        st.session_state.external_actions_enabled = None
        st.session_state.session_token = uuid4().hex
        st.session_state.recovery_notice = None
        st.session_state.qwen_gallery_records = []
        st.session_state.qwen_gallery_options = dict(DEFAULT_GENERATION_OPTIONS)
        st.session_state.provider_selection_catalogs = {}
        st.session_state.qwen_session_confirmed = False
        st.session_state.qwen_cpu_emergency_confirmed = False
        st.session_state.last_pending_batch_result = None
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
    if "provider_selection_catalogs" not in st.session_state:
        speech_catalog = dict(st.session_state.pop("speechnote_voice_catalog", {}))
        st.session_state.provider_selection_catalogs = (
            {"speechnote": speech_catalog} if speech_catalog else {}
        )
    if "qwen_session_confirmed" not in st.session_state:
        st.session_state.qwen_session_confirmed = False
    if "qwen_cpu_emergency_confirmed" not in st.session_state:
        st.session_state.qwen_cpu_emergency_confirmed = False
    if "last_pending_batch_result" not in st.session_state:
        st.session_state.last_pending_batch_result = None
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
    if "dialogue_script_preview" not in st.session_state:
        st.session_state.dialogue_script_preview = None
    if "dialogue_script_preview_source" not in st.session_state:
        st.session_state.dialogue_script_preview_source = None
    if "dialogue_script_errors" not in st.session_state:
        st.session_state.dialogue_script_errors = ()
    if "dialogue_script_error_source" not in st.session_state:
        st.session_state.dialogue_script_error_source = None
    _apply_project_widget_reset()
    GLOBAL_SYNTHESIS_COORDINATOR.clear_abandoned()
    return paths, store


def _reset_artifacts() -> None:
    st.session_state.master_wav = None
    st.session_state.master_mp3 = None
    st.session_state.project_zip = None


def _ensure_saved(
    store: ProjectStore,
    *,
    sync_directory_name: bool = False,
) -> Path:
    project: DialogueProject = st.session_state.project
    current = st.session_state.project_dir
    previous = Path(current) if current else None
    directory = store.save(
        project,
        previous,
        sync_directory_name=sync_directory_name,
    )
    if previous is not None and previous != directory:
        for key in ("master_wav", "master_mp3", "project_zip"):
            value = st.session_state.get(key)
            if not value:
                continue
            try:
                relative = Path(value).relative_to(previous)
            except ValueError:
                continue
            st.session_state[key] = str(directory / relative)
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
    if project_dir is None:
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


def _derived_lifecycle(
    project: DialogueProject,
    utterance: Utterance,
    project_dir: Path | None,
    diagnostics: dict[str, object],
    registry: ProviderRegistry,
) -> UtteranceLifecycle:
    provider_id = effective_tts_config(project, utterance).provider
    detail = _provider_diagnostics(diagnostics).get(provider_id)
    return current_utterance_lifecycle(
        project,
        utterance,
        project_dir,
        registry,
        global_rules=st.session_state.global_pronunciation_rules,
        execution_mode=(
            "cpu"
            if st.session_state.get("qwen_cpu_emergency_confirmed")
            else "cuda"
        ),
        capabilities=detail.capabilities if detail is not None else None,
    )


def _utterance_capabilities(
    project: DialogueProject,
    utterance: Utterance,
    project_dir: Path | None,
    capabilities: ProjectCapabilities,
) -> tuple[UtteranceCapabilities, Path | None]:
    audio = _valid_ready_audio(project_dir, utterance)
    tts = effective_tts_config(project, utterance)
    provider_available = capabilities.provider_available(tts.provider)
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
                and (
                    bool(tts.voice_id)
                    or not capabilities.provider_requires_selection(tts.provider)
                )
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
    provider_availability = {
        provider_id: detail.status.available
        for provider_id, detail in _provider_diagnostics(diagnostics).items()
    }
    raw_preflight = diagnostics.get("qwen_preflight")
    preflight = raw_preflight if isinstance(raw_preflight, dict) else None
    preflight_allowed = preflight is None or preflight.get("allowed") is True
    confirmation_required = preflight is not None and preflight_allowed
    confirmed = bool(st.session_state.get("qwen_session_confirmed"))
    raw_qwen_status = diagnostics.get("qwen", {})
    qwen_status = raw_qwen_status if isinstance(raw_qwen_status, dict) else {}
    raw_policy = qwen_status.get("policy", {}) if isinstance(qwen_status, dict) else {}
    cpu_allowed = bool(
        isinstance(raw_policy, dict)
        and raw_policy.get("allow_cpu_fallback") is True
        and st.session_state.get("qwen_cpu_emergency_confirmed")
    )
    for provider_id, detail in _provider_diagnostics(diagnostics).items():
        if detail.capabilities.requires_gpu and provider_availability[provider_id]:
            provider_availability[provider_id] = cpu_allowed or (
                preflight_allowed and (confirmed or not confirmation_required)
            )
    playable = [
        _valid_ready_audio(project_dir, utterance) is not None
        and (
            (
                utterance.audio_source_kind == "human_recording"
                and utterance.human_recording is not None
            )
            or (
                utterance.status == "ready"
                and utterance.synthesis_provenance is not None
            )
        )
        for utterance in project.utterances
    ]
    return ProjectCapabilities(
        can_edit_project=True,
        can_synthesize=any(provider_availability.values()) and not has_active_synthesis,
        can_build_master=(bool(playable) and all(playable) and not has_active_synthesis),
        can_export_project=bool(project.utterances),
        has_active_synthesis=has_active_synthesis,
        active_utterance_id=active.utterance_id if active else None,
        provider_availability=provider_availability,
        provider_capabilities={
            provider_id: detail.capabilities
            for provider_id, detail in _provider_diagnostics(diagnostics).items()
        },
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
        provider_details = _provider_diagnostics(diagnostics)
        provider_labels = _provider_labels(diagnostics)
        for provider_id, detail in provider_details.items():
            available = capabilities.provider_available(provider_id)
            version = f" · versión {detail.status.version}" if detail.status.version else ""
            _system_line(
                provider_labels[provider_id],
                available,
                ("Disponible" if available else "No disponible") + version,
            )
            if detail.status.active_model_id:
                model_labels = {model.model_id: model.name for model in detail.models}
                active_id = detail.status.active_model_id
                active_label = model_labels.get(active_id)
                st.caption(
                    f"{provider_labels[provider_id]} · modelo activo · "
                    + (f"{active_label} ({active_id})" if active_label else active_id)
                )
            if detail.status.message and not available:
                st.caption(detail.status.message)
        _system_line("FFmpeg", bool(diagnostics["ffmpeg"]))
        st.caption(f"Música · {paths.music_dir}")
        if st.button("Actualizar proveedores TTS", use_container_width=True):
            _clear_diagnostics_cache()
            st.rerun()
        if st.button("Abrir Speech Note", use_container_width=True):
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
                _ensure_saved(store, sync_directory_name=True)
                st.toast("Proyecto guardado")
                st.rerun()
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


def _detected_provider_selections(
    diagnostics: dict[str, object], provider_id: str
) -> dict[str, str]:
    detail = _provider_diagnostics(diagnostics)[provider_id]
    if detail.capabilities.model_selection:
        return {model.model_id: model.name for model in detail.models}
    if detail.capabilities.voice_selection:
        return {voice.voice_id: voice.name for voice in detail.voices}
    return {}


def _remember_provider_catalogs(diagnostics: dict[str, object]) -> None:
    catalogs = {
        str(provider_id): dict(values)
        for provider_id, values in st.session_state.get(
            "provider_selection_catalogs", {}
        ).items()
        if isinstance(values, dict)
    }
    for provider_id in _provider_diagnostics(diagnostics):
        current = _detected_provider_selections(diagnostics, provider_id)
        if current:
            catalogs.setdefault(provider_id, {}).update(current)
    st.session_state.provider_selection_catalogs = catalogs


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
    if not report.items and not partials:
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
    if not report.items:
        return
    st.warning(
        f"Se detectaron {report.affected_count} síntesis interrumpidas. "
        "El proyecto sigue siendo editable."
    )
    proposed_labels = {
        "mark_ready": "Recuperar WAV válido como listo",
        "mark_stale_preserve": "Conservar WAV sin provenance como desactualizado",
        "mark_stale": "Marcar como pendiente de regeneración",
        "preserve_partial": "Conservar como .partial y marcar pendiente",
    }
    audio_labels = {
        "valid": "válido",
        "valid_unverified": "válido sin provenance verificable",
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
            store.save(project, directory, sync_directory_name=False)
            st.session_state.recovery_notice = (
                f"Recuperación completada: {recovered.recovered_ready} WAV válidos y "
                f"{recovered.converted_recoverable} pendientes."
            )
        st.rerun()


def _provider_selection_options(
    project: DialogueProject,
    diagnostics: dict[str, object],
    provider_id: str,
) -> tuple[list[str], dict[str, str]]:
    current = _detected_provider_selections(diagnostics, provider_id)
    raw_catalogs = st.session_state.get("provider_selection_catalogs", {})
    catalogs = raw_catalogs if isinstance(raw_catalogs, dict) else {}
    raw_catalog = catalogs.get(provider_id, {})
    catalog = raw_catalog if isinstance(raw_catalog, dict) else {}
    labels = {selection_id: str(label) for selection_id, label in catalog.items()}
    labels.update(current)
    for speaker in project.speakers:
        config = speaker.tts_config
        if config.provider == provider_id and config.voice_id and config.voice_id not in labels:
            labels[config.voice_id] = config.voice_label or config.voice_id
    for profile in project.voice_profiles:
        binding = profile.binding
        if binding is None or binding.provider_id != provider_id:
            continue
        selection_id = binding.model_id or binding.voice_id
        if selection_id and selection_id not in labels:
            labels[selection_id] = selection_id
    displayed = {
        voice_id: (
            label if voice_id in current else f"{label} · guardada; no detectada ahora"
        )
        for voice_id, label in labels.items()
    }
    return list(labels), displayed


def _provider_language_options(
    project: DialogueProject,
    diagnostics: dict[str, object],
    provider_id: str,
) -> list[str]:
    detail = _provider_diagnostics(diagnostics)[provider_id]
    languages = [language.language_id for language in detail.languages]
    for speaker in project.speakers:
        config = speaker.tts_config
        if config.provider == provider_id and config.language not in languages:
            languages.append(config.language)
    for profile in project.voice_profiles:
        binding = profile.binding
        if (
            binding is not None
            and binding.provider_id == provider_id
            and binding.language is not None
            and binding.language not in languages
        ):
            languages.append(binding.language)
    return languages


def _provider_ids(
    project: DialogueProject, diagnostics: dict[str, object]
) -> list[str]:
    details = _provider_diagnostics(diagnostics)
    raw_order = diagnostics.get("provider_order")
    order = [str(value) for value in raw_order] if isinstance(raw_order, (list, tuple)) else []
    provider_ids = [provider_id for provider_id in order if provider_id in details]
    provider_ids.extend(
        provider_id for provider_id in details if provider_id not in provider_ids
    )
    for speaker in project.speakers:
        provider_id = speaker.tts_config.provider
        if provider_id not in provider_ids:
            provider_ids.append(provider_id)
    for profile in project.voice_profiles:
        if profile.binding and profile.binding.provider_id not in provider_ids:
            provider_ids.append(profile.binding.provider_id)
    return provider_ids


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
def _qwen_options(diagnostics: dict[str, object]) -> tuple[list[str], list[str]]:
    details = _provider_diagnostics(diagnostics)
    detail = details.get("qwen")
    speakers = [voice.voice_id for voice in detail.voices] if detail else []
    languages = [language.language_id for language in detail.languages] if detail else []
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


def _sampling_options(config: SpeakerTTSConfig) -> SamplingOptions:
    values = _qwen_defaults(config)
    return SamplingOptions(
        seed=int(values["seed"]),
        max_new_tokens=int(values["max_new_tokens"]),
        temperature=float(values["temperature"]),
        top_p=float(values["top_p"]),
        top_k=int(values["top_k"]),
        repetition_penalty=float(values["repetition_penalty"]),
    )


def _default_provider_config(
    project: DialogueProject,
    diagnostics: dict[str, object],
    provider_id: str,
) -> SpeakerTTSConfig:
    detail = _provider_diagnostics(diagnostics)[provider_id]
    selections, labels = _provider_selection_options(project, diagnostics, provider_id)
    languages = _provider_language_options(project, diagnostics, provider_id)
    if project.language.startswith("es") and "spanish" in languages:
        language = "spanish"
    elif "auto" in languages:
        language = "auto"
    else:
        language = languages[0] if languages else "auto"
    return SpeakerTTSConfig(
        provider=provider_id,
        voice_id=selections[0] if selections else "",
        voice_label=labels.get(selections[0], selections[0]) if selections else "",
        language=language,
        generation_options=(
            dict(DEFAULT_GENERATION_OPTIONS)
            if detail.capabilities.seed_control or detail.capabilities.sampling_controls
            else {}
        ),
    )


TRAIT_LABELS = {
    "pace": "Ritmo",
    "pitch": "Tono",
    "warmth": "Calidez",
    "energy": "Energía",
    "clarity": "Claridad",
    "authority": "Autoridad",
    "expressiveness": "Expresividad",
}


def _profile_binding_editor(
    project: DialogueProject,
    diagnostics: dict[str, object],
    binding: VoiceBinding | None,
    *,
    key_prefix: str,
    disabled: bool,
) -> VoiceBinding:
    details = _provider_diagnostics(diagnostics)
    labels = _provider_labels(diagnostics)
    provider_ids = _provider_ids(project, diagnostics)
    provider_id = binding.provider_id if binding is not None else provider_ids[0]
    provider_key = f"{key_prefix}-provider"
    provider_id = st.selectbox(
        "Proveedor del binding",
        provider_ids,
        index=provider_ids.index(provider_id),
        format_func=lambda value: labels.get(value, f"{value} · no registrado"),
        key=provider_key,
        disabled=disabled,
    )
    detail = details.get(provider_id)
    if detail is None:
        st.warning("El proveedor guardado no está registrado en esta instalación.")
        return binding or VoiceBinding(provider_id)

    provider_caps = detail.capabilities
    model_id: str | None = None
    voice_id: str | None = None
    language: str | None = None
    speed: float | None = None
    pitch: float | None = None
    emotion: str | None = None
    instruction_text: str | None = None
    sampling: SamplingOptions | None = None

    if provider_caps.model_selection:
        model_ids = [item.model_id for item in detail.models]
        current_model = (
            binding.model_id
            if binding is not None and binding.provider_id == provider_id
            else None
        )
        if current_model and current_model not in model_ids:
            model_ids.append(current_model)
        choices = model_ids or [""]
        model_key = f"{key_prefix}-{provider_id}-model"
        model_id = st.selectbox(
            "Modelo",
            choices,
            format_func=lambda value: next(
                (item.name for item in detail.models if item.model_id == value),
                value or "Sin modelos detectados",
            ),
            key=model_key,
            disabled=disabled,
            **_selectbox_model_default(
                st.session_state,
                model_key,
                choices,
                current_model if current_model in choices else choices[0],
            ),
        ) or None
    if provider_caps.voice_selection:
        voice_ids = [item.voice_id for item in detail.voices]
        current_voice = (
            binding.voice_id
            if binding is not None and binding.provider_id == provider_id
            else None
        )
        if current_voice and current_voice not in voice_ids:
            voice_ids.append(current_voice)
        choices = voice_ids or [""]
        voice_key = f"{key_prefix}-{provider_id}-voice"
        voice_id = st.selectbox(
            "Voz",
            choices,
            format_func=lambda value: next(
                (item.name for item in detail.voices if item.voice_id == value),
                value or "Sin voces detectadas",
            ),
            key=voice_key,
            disabled=disabled,
            **_selectbox_model_default(
                st.session_state,
                voice_key,
                choices,
                current_voice if current_voice in choices else choices[0],
            ),
        ) or None
    if provider_caps.language_selection:
        language_ids = [item.language_id for item in detail.languages]
        current_language = (
            binding.language
            if binding is not None and binding.provider_id == provider_id
            else None
        )
        if current_language and current_language not in language_ids:
            language_ids.append(current_language)
        choices = language_ids or [""]
        language_key = f"{key_prefix}-{provider_id}-language"
        language = st.selectbox(
            "Idioma",
            choices,
            format_func=lambda value: QWEN_LANGUAGE_LABELS.get(
                value, value.title() if value else "Sin idiomas detectados"
            ),
            key=language_key,
            disabled=disabled,
            **_selectbox_model_default(
                st.session_state,
                language_key,
                choices,
                current_language if current_language in choices else choices[0],
            ),
        ) or None
    if provider_caps.speed_control:
        speed = float(
            st.number_input(
                "Velocidad",
                min_value=0.1,
                max_value=4.0,
                value=binding.speed if binding and binding.speed is not None else 1.0,
                step=0.05,
                key=f"{key_prefix}-{provider_id}-speed",
                disabled=disabled,
            )
        )
    if provider_caps.pitch_control:
        pitch = float(
            st.number_input(
                "Tono del binding",
                min_value=-24.0,
                max_value=24.0,
                value=binding.pitch if binding and binding.pitch is not None else 0.0,
                step=0.5,
                key=f"{key_prefix}-{provider_id}-pitch",
                disabled=disabled,
            )
        )
    if provider_caps.emotion_control:
        emotion = st.text_input(
            "Emoción",
            value=binding.emotion if binding and binding.emotion else "",
            key=f"{key_prefix}-{provider_id}-emotion",
            disabled=disabled,
        ).strip() or None
    if provider_caps.instruct_control:
        instruction_text = st.text_input(
            "Instrucción de voz",
            value=(binding.instruction_text if binding else None) or "",
            key=f"{key_prefix}-{provider_id}-instruction",
            disabled=disabled,
        ).strip() or None
    if provider_caps.seed_control or provider_caps.sampling_controls:
        binding_config = SpeakerTTSConfig(
            provider=provider_id,
            generation_options=(
                binding.sampling.to_dict()
                if binding is not None and binding.sampling is not None
                else {}
            ),
        )
        with st.expander("Sampling del binding"):
            options, _ = _sampling_controls(
                binding_config,
                key_prefix=f"{key_prefix}-{provider_id}-sampling",
                disabled=disabled,
            )
        unchanged_existing_sampling = (
            binding is not None
            and binding.provider_id == provider_id
            and options == _qwen_defaults(binding_config)
        )
        sampling = (
            binding.sampling
            if unchanged_existing_sampling
            else _sampling_options(replace(binding_config, generation_options=options))
        )

    return VoiceBinding(
        provider_id,
        model_id=model_id,
        voice_id=voice_id,
        language=language,
        speed=speed,
        pitch=pitch,
        emotion=emotion,
        instruction_text=instruction_text,
        sampling=sampling,
    )


def _voice_profile_editor(
    project: DialogueProject,
    diagnostics: dict[str, object],
    profile: VoiceProfile | None,
    *,
    key_prefix: str,
    disabled: bool,
) -> VoiceProfile:
    name = st.text_input(
        "Nombre del perfil",
        value=profile.name if profile else "",
        key=f"{key_prefix}-name",
        disabled=disabled,
    )
    description = st.text_area(
        "Descripción sonora",
        value=profile.description if profile else "",
        key=f"{key_prefix}-description",
        height=80,
        disabled=disabled,
    )
    locale = st.text_input(
        "Locale preferido",
        value=(profile.locale if profile else None) or "",
        placeholder="es-MX",
        key=f"{key_prefix}-locale",
        disabled=disabled,
    ).strip() or None
    tags_text = st.text_input(
        "Tags (separados por comas)",
        value=", ".join(profile.tags) if profile else "",
        key=f"{key_prefix}-tags",
        disabled=disabled,
    )
    trait_names = list(VoiceTraits.__dataclass_fields__)
    active_traits = st.multiselect(
        "Traits definidos",
        trait_names,
        default=(
            [name for name in trait_names if getattr(profile.traits, name) is not None]
            if profile
            else []
        ),
        format_func=lambda value: TRAIT_LABELS[value],
        key=f"{key_prefix}-active-traits",
        disabled=disabled,
        help="0.0 = mínimo, 0.5 = neutral, 1.0 = máximo. Ausente = sin preferencia.",
    )
    trait_values: dict[str, float | None] = {name: None for name in trait_names}
    columns = st.columns(2)
    for index, trait_name in enumerate(active_traits):
        current = getattr(profile.traits, trait_name) if profile else None
        trait_values[trait_name] = columns[index % 2].slider(
            TRAIT_LABELS[trait_name],
            min_value=0.0,
            max_value=1.0,
            value=float(current if current is not None else 0.5),
            step=0.05,
            key=f"{key_prefix}-trait-{trait_name}",
            disabled=disabled,
        )
    provider_ids = _provider_ids(project, diagnostics)
    preferred = st.multiselect(
        "Proveedores preferidos",
        provider_ids,
        default=list(profile.preferred_provider_ids) if profile else [],
        format_func=lambda value: _provider_labels(diagnostics).get(value, value),
        key=f"{key_prefix}-preferred-providers",
        disabled=disabled,
    )
    st.markdown("**Binding explícito**")
    binding = _profile_binding_editor(
        project,
        diagnostics,
        profile.binding if profile else None,
        key_prefix=f"{key_prefix}-binding",
        disabled=disabled,
    )
    if profile is None:
        return VoiceProfile.create(
            name,
            description=description,
            locale=locale,
            traits=VoiceTraits(**trait_values),
            tags=tuple(tag.strip() for tag in tags_text.split(",") if tag.strip()),
            preferred_provider_ids=tuple(preferred),
            binding=binding,
        )
    return replace(
        profile,
        name=name.strip(),
        description=description.strip(),
        locale=locale,
        traits=VoiceTraits(**trait_values),
        tags=tuple(tag.strip() for tag in tags_text.split(",") if tag.strip()),
        preferred_provider_ids=tuple(preferred),
        binding=binding,
    )


def _profile_binding_errors(
    profile: VoiceProfile,
    diagnostics: dict[str, object],
) -> tuple[str, ...]:
    binding = profile.binding
    if binding is None:
        return ("El perfil necesita un binding explícito",)
    detail = _provider_diagnostics(diagnostics).get(binding.provider_id)
    if detail is None:
        return (f"Proveedor desconocido: {binding.provider_id}",)
    return validate_binding_capabilities(
        binding,
        detail.capabilities,
        model_ids=tuple(item.model_id for item in detail.models),
        voice_ids=tuple(item.voice_id for item in detail.voices),
        language_ids=tuple(item.language_id for item in detail.languages),
    ).errors


SCRIPT_CREATE_SPEAKER = "__create_script_speaker__"


def _render_dialogue_script_import(
    project: DialogueProject,
    capabilities: ProjectCapabilities,
) -> None:
    st.markdown("## Importar guion de diálogo")
    st.caption(
        "Pega un guion con etiquetas PERSONAJE: en líneas independientes. "
        "La vista previa no modifica el proyecto ni genera audio."
    )
    source = st.text_area(
        "Guion etiquetado",
        key="dialogue-script-input",
        height=220,
        placeholder=(
            "# Título opcional\n\nPROFESOR:\nBuenos días.\n\n"
            "ANA:\nProfesor, tengo una pregunta."
        ),
        disabled=not capabilities.can_edit_project,
    )
    if st.button(
        "Preparar vista previa",
        key="dialogue-script-parse",
        disabled=not capabilities.can_edit_project,
    ):
        try:
            parsed = parse_dialogue_script(source)
        except DialogueScriptValidationError as exc:
            st.session_state.dialogue_script_preview = None
            st.session_state.dialogue_script_preview_source = None
            st.session_state.dialogue_script_errors = exc.issues
            st.session_state.dialogue_script_error_source = source
        else:
            st.session_state.dialogue_script_preview = parsed
            st.session_state.dialogue_script_preview_source = source
            st.session_state.dialogue_script_errors = ()
            st.session_state.dialogue_script_error_source = None
            for key in list(st.session_state):
                if key.startswith("dialogue-script-map-") or key.startswith(
                    "dialogue-script-new-name-"
                ):
                    st.session_state.pop(key, None)

    errors = st.session_state.dialogue_script_errors
    if source == st.session_state.dialogue_script_error_source:
        for issue in errors:
            st.error(f"Línea {issue.line_number}: {issue.reason}")

    preview = st.session_state.dialogue_script_preview
    if source != st.session_state.dialogue_script_preview_source:
        if preview is not None and source.strip():
            st.info("El guion cambió. Prepara de nuevo la vista previa antes de importar.")
        return
    if not isinstance(preview, ParsedDialogueScript):
        return

    summary = st.columns(3)
    summary[0].metric("Título", preview.title or "Sin título")
    summary[1].metric("Personajes", len(preview.characters))
    summary[2].metric("Intervenciones", len(preview.turns))
    st.markdown("**Vista previa**")
    for index, turn in enumerate(preview.turns[:8], start=1):
        compact = " ".join(turn.text.split())
        snippet = compact if len(compact) <= 150 else compact[:147] + "…"
        st.text(f"{index}. {turn.character}\n   {snippet}")
    if len(preview.turns) > 8:
        st.caption(f"… y {len(preview.turns) - 8} intervenciones más.")

    suggestions = {
        item.character: item
        for item in suggest_character_speaker_matches(preview, project.speakers)
    }
    speaker_names = {speaker.speaker_id: speaker.name for speaker in project.speakers}
    options: list[str | None] = [None, *speaker_names, SCRIPT_CREATE_SPEAKER]
    assignments: list[CharacterSpeakerAssignment] = []
    unresolved: list[str] = []
    st.markdown("**Personaje → speaker del proyecto**")
    for index, character in enumerate(preview.characters):
        columns = st.columns([1, 2])
        columns[0].text_input(
            "Personaje del guion",
            value=character,
            key=f"dialogue-script-character-{index}",
            disabled=True,
            label_visibility="visible",
        )
        mapping_key = f"dialogue-script-map-{index}"
        suggestion = suggestions[character]
        if mapping_key not in st.session_state:
            st.session_state[mapping_key] = suggestion.speaker_id
        selected = columns[1].selectbox(
            "Speaker del proyecto",
            options,
            format_func=lambda value: (
                "Sin asignar"
                if value is None
                else "Crear speaker nuevo"
                if value == SCRIPT_CREATE_SPEAKER
                else speaker_names[value]
            ),
            key=mapping_key,
            disabled=not capabilities.can_edit_project,
        )
        if selected is None:
            unresolved.append(character)
        elif selected == SCRIPT_CREATE_SPEAKER:
            new_name = st.text_input(
                f"Nombre del nuevo speaker para {character}",
                value=character,
                key=f"dialogue-script-new-name-{index}",
                disabled=not capabilities.can_edit_project,
            ).strip()
            if not new_name:
                unresolved.append(character)
            assignments.append(
                CharacterSpeakerAssignment.create(character, new_name)
            )
        else:
            assignments.append(
                CharacterSpeakerAssignment.existing(character, selected)
            )

    if unresolved:
        st.warning(
            "Asigna o crea un speaker para: " + ", ".join(unresolved)
        )
    else:
        st.markdown("**Confirmación**")
        for assignment in assignments:
            target = (
                f'crear "{assignment.new_speaker_name}"'
                if assignment.create_new
                else speaker_names[assignment.speaker_id]  # type: ignore[index]
            )
            st.caption(f"{assignment.character} → {target}")
    if st.button(
        f"Importar {len(preview.turns)} intervenciones",
        type="primary",
        key="dialogue-script-confirm",
        disabled=not capabilities.can_edit_project or bool(unresolved),
    ):
        try:
            result = append_dialogue_script(
                project,
                preview,
                DialogueSpeakerMapping(tuple(assignments)),
            )
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state.dialogue_script_preview = None
            st.session_state.dialogue_script_preview_source = None
            st.session_state.dialogue_script_errors = ()
            st.session_state.dialogue_script_error_source = None
            _reset_artifacts()
            _request_project_widget_reset()
            created = (
                f" y {len(result.created_speaker_ids)} speakers nuevos"
                if result.created_speaker_ids
                else ""
            )
            st.toast(f"Se importaron {len(result.utterance_ids)} intervenciones{created}")
            st.rerun()


def _render_voice_profiles(
    project: DialogueProject,
    diagnostics: dict[str, object],
    capabilities: ProjectCapabilities,
) -> None:
    st.markdown("## Perfiles de voz")
    st.caption(
        "La intención sonora se guarda aparte del proveedor y del modelo concretos."
    )
    for profile in list(project.voice_profiles):
        with st.expander(profile.name or "Perfil sin nombre"):
            candidate = _voice_profile_editor(
                project,
                diagnostics,
                profile,
                key_prefix=f"voice-profile-{profile.profile_id}",
                disabled=not capabilities.can_edit_project,
            )
            assigned = [
                speaker.name
                for speaker in project.speakers
                if speaker.voice_profile_id == profile.profile_id
            ]
            actions = st.columns(3)
            if actions[0].button(
                "Guardar perfil",
                key=f"voice-profile-save-{profile.profile_id}",
                disabled=not capabilities.can_edit_project,
            ):
                try:
                    candidate.validate()
                    errors = _profile_binding_errors(candidate, diagnostics)
                    if errors:
                        raise ValueError("; ".join(errors))
                    update_voice_profile(project, profile.profile_id, candidate)
                    _reset_artifacts()
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
            if actions[1].button(
                "Duplicar",
                key=f"voice-profile-duplicate-{profile.profile_id}",
                disabled=not capabilities.can_edit_project,
            ):
                duplicate_voice_profile(project, profile.profile_id)
                _reset_artifacts()
                st.rerun()
            if actions[2].button(
                "Eliminar",
                key=f"voice-profile-delete-{profile.profile_id}",
                disabled=not capabilities.can_edit_project or bool(assigned),
                help=(
                    "Asignado a: " + ", ".join(assigned)
                    if assigned
                    else None
                ),
            ):
                try:
                    remove_voice_profile(project, profile.profile_id)
                    _reset_artifacts()
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    with st.expander("Crear perfil de voz"):
        candidate = _voice_profile_editor(
            project,
            diagnostics,
            None,
            key_prefix="new-voice-profile",
            disabled=not capabilities.can_edit_project,
        )
        if st.button(
            "Crear perfil",
            type="primary",
            key="new-voice-profile-create",
            disabled=not capabilities.can_edit_project,
        ):
            try:
                candidate.validate()
                errors = _profile_binding_errors(candidate, diagnostics)
                if errors:
                    raise ValueError("; ".join(errors))
                add_voice_profile(project, candidate)
                _reset_artifacts()
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))


def _test_voice(
    paths: AppPaths,
    project: DialogueProject,
    speaker: SpeakerProfile,
    *,
    text: str | None = None,
    state_key: str = "preview_voice",
) -> None:
    destination = paths.temporary / f"voice-test-{uuid4().hex}.wav"
    test_text = text or f"Hola, soy {speaker.name}. Esta es una prueba de voz."
    with st.spinner(f"Probando la voz de {speaker.name}…"):
        registry = create_provider_registry(paths.root)
        preview = Utterance.create(1, speaker.speaker_id, test_text)
        preview.use_pronunciation_engine = False
        plan = build_effective_synthesis_plan(
            project,
            preview,
            destination,
            registry,
            execution_mode=(
                "cpu"
                if st.session_state.get("qwen_cpu_emergency_confirmed")
                else "default"
            ),
            confirm_cpu_fallback=bool(
                st.session_state.get("qwen_cpu_emergency_confirmed")
            ),
        )
        provider = plan.provider
        request = plan.request

        def action() -> object:
            result = provider.synthesize(request)
            if not result.ok:
                if result.error_code is ProviderErrorCode.PROVIDER_BUSY:
                    raise SynthesisBusyError(
                        result.message or "El proveedor TTS está ocupado"
                    )
                raise ProviderSynthesisError(result)
            return result

        run_with_synthesis_state(
            GLOBAL_SYNTHESIS_COORDINATOR,
            f"voice-test-{provider.provider_id}-{request.model_id or request.voice_id}",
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
        provider_id = project.speaker(speaker_id).tts_config.provider
        prefixes = (
            f"speaker-provider-{speaker_id}",
            f"speaker-voice-{speaker_id}",
            f"speaker-language-{speaker_id}",
            f"speaker-instruction-{speaker_id}",
            f"speaker-{provider_id}-{speaker_id}-",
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
    details = _provider_diagnostics(diagnostics)
    labels = _provider_labels(diagnostics)
    provider_ids = _provider_ids(project, diagnostics)
    for provider_id, detail in details.items():
        selection_count = len(
            detail.models
            if detail.capabilities.model_selection
            else detail.voices
            if detail.capabilities.voice_selection
            else ()
        )
        st.caption(f"{labels[provider_id]} · {selection_count} selecciones detectadas")
    for speaker in list(project.speakers):
        config = speaker.tts_config
        using_profile = speaker.voice_profile_id is not None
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
                provider_ids,
                index=provider_ids.index(config.provider),
                format_func=lambda value: labels.get(value, f"{value} · no registrado"),
                key=f"speaker-provider-{speaker.speaker_id}",
                disabled=not capabilities.can_edit_project or using_profile,
            )
            if provider != config.provider:
                replacement = _default_provider_config(project, diagnostics, provider)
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

            profile_options: list[str | None] = [None, *(
                profile.profile_id for profile in project.voice_profiles
            )]
            selected_profile = st.selectbox(
                "Perfil de voz",
                profile_options,
                index=profile_options.index(speaker.voice_profile_id),
                format_func=lambda value: (
                    "Ninguno · configuración directa"
                    if value is None
                    else project.voice_profile(value).name
                ),
                key=f"speaker-profile-{speaker.speaker_id}",
                disabled=not capabilities.can_edit_project,
            )
            if selected_profile != speaker.voice_profile_id:
                assign_speaker_voice_profile(
                    project,
                    speaker.speaker_id,
                    selected_profile,
                )
                _queue_speaker_widget_reset(speaker.speaker_id)
                _reset_artifacts()
                st.rerun()
            if using_profile:
                st.caption(
                    "La configuración directa se conserva como respaldo y queda desactivada "
                    "mientras exista un perfil asignado."
                )

            detail = details.get(config.provider)
            if detail is None:
                st.warning(
                    f"El proveedor {config.provider} no está registrado en esta instalación."
                )
            else:
                provider_caps = detail.capabilities
                selections, selection_labels = _provider_selection_options(
                    project, diagnostics, config.provider
                )
                voice = config.voice_id
                voice_label = config.voice_label
                language = config.language
                generation_options = dict(config.generation_options)
                instruction_text = config.instruction_text
                reset = False

                if provider_caps.model_selection or provider_caps.voice_selection:
                    choices = selections or [config.voice_id]
                    current = config.voice_id if config.voice_id in choices else choices[0]
                    selection_label = (
                        "Modelo" if provider_caps.model_selection else "Voz"
                    )
                    voice_key = f"speaker-voice-{speaker.speaker_id}"
                    voice = st.selectbox(
                        selection_label,
                        choices,
                        format_func=lambda value, current_labels=selection_labels: (
                            current_labels.get(
                                value, value or "Sin selecciones detectadas"
                            )
                        ),
                        key=voice_key,
                        disabled=not capabilities.can_edit_project or using_profile,
                        **_selectbox_model_default(
                            st.session_state, voice_key, choices, current
                        ),
                    )
                    if voice != config.voice_id:
                        voice_label = selection_labels.get(voice, voice)
                else:
                    st.caption("Este proveedor no requiere elegir modelo ni voz.")

                if provider_caps.language_selection:
                    languages = _provider_language_options(
                        project, diagnostics, config.provider
                    )
                    choices = languages or [config.language]
                    current_language = (
                        config.language if config.language in choices else choices[0]
                    )
                    language = st.selectbox(
                        "Idioma",
                        choices,
                        index=choices.index(current_language),
                        format_func=lambda value: QWEN_LANGUAGE_LABELS.get(
                            value, value.title()
                        ),
                        key=f"speaker-language-{speaker.speaker_id}",
                        disabled=not capabilities.can_edit_project or using_profile,
                    )

                if provider_caps.instruct_control:
                    instruction_text = st.text_input(
                        "Instrucción de voz",
                        value=config.instruction_text or "",
                        key=f"speaker-instruction-{speaker.speaker_id}",
                        disabled=not capabilities.can_edit_project or using_profile,
                    ).strip() or None
                elif config.instruction_text:
                    st.warning("La configuración guardada usa una instrucción no soportada.")

                if provider_caps.seed_control or provider_caps.sampling_controls:
                    with st.expander("Opciones avanzadas de generación"):
                        generation_options, reset = _sampling_controls(
                            config,
                            key_prefix=f"speaker-{config.provider}-{speaker.speaker_id}",
                            disabled=not capabilities.can_edit_project or using_profile,
                        )

                updated = SpeakerTTSConfig(
                    provider=config.provider,
                    voice_id=voice,
                    voice_label=voice_label,
                    language=language,
                    generation_options=generation_options,
                    instruction_text=instruction_text,
                )
                sampling_changed = bool(
                    (provider_caps.seed_control or provider_caps.sampling_controls)
                    and generation_options != _qwen_defaults(config)
                )
                if (
                    updated.voice_id != config.voice_id
                    or updated.language != config.language
                    or updated.instruction_text != config.instruction_text
                    or sampling_changed
                ):
                    update_speaker_tts(project, speaker.speaker_id, updated)
                    _reset_artifacts()
                    if reset:
                        st.rerun()

            try:
                effective_config = effective_speaker_tts_config(project, speaker)
                effective_detail = details.get(effective_config.provider)
            except ValueError:
                effective_config = config
                effective_detail = None
            if using_profile:
                active_profile = project.voice_profile(speaker.voice_profile_id)
                active_binding = active_profile.binding
                st.markdown("**Voz resuelta**")
                if active_binding is None:
                    st.warning("El perfil no tiene un binding explícito resoluble.")
                else:
                    resolved_label = labels.get(
                        active_binding.provider_id, active_binding.provider_id
                    )
                    resolved_selection = active_binding.model_id or active_binding.voice_id
                    st.caption(
                        f"Proveedor: {resolved_label} · "
                        f"Modelo/voz: {resolved_selection or 'no requerido'} · "
                        "Origen: binding explícito del perfil"
                    )
                    errors = _profile_binding_errors(active_profile, diagnostics)
                    if errors:
                        st.warning("; ".join(errors))

            actions = st.columns([1, 1, 3])
            provider_available = capabilities.provider_available(
                effective_config.provider
            )
            if actions[0].button(
                "Probar voz",
                key=f"test-voice-{speaker.speaker_id}",
                disabled=(
                    effective_detail is None
                    or not provider_available
                    or capabilities.has_active_synthesis
                    or bool(
                        effective_detail
                        and (
                            effective_detail.capabilities.model_selection
                            or effective_detail.capabilities.voice_selection
                        )
                        and not effective_config.voice_id
                    )
                ),
            ):
                try:
                    _test_voice(paths, project, speaker)
                    _clear_diagnostics_cache()
                except (
                    OSError,
                    ValueError,
                    ProviderSynthesisError,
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
        registered_provider_ids = [
            provider_id for provider_id in provider_ids if provider_id in details
        ]
        name = st.text_input(
            "Nombre",
            placeholder="Narradora",
            key="new-speaker-name",
            disabled=not capabilities.can_edit_project,
        )
        new_provider = st.selectbox(
            "Motor de voz",
            registered_provider_ids,
            format_func=lambda value: labels.get(value, value),
            key="new-speaker-provider",
            disabled=not capabilities.can_edit_project,
        )
        new_tts = _default_provider_config(project, diagnostics, new_provider)
        new_detail = details[new_provider]
        new_selections, new_selection_labels = _provider_selection_options(
            project, diagnostics, new_provider
        )
        if new_detail.capabilities.model_selection or new_detail.capabilities.voice_selection:
            new_voice = st.selectbox(
                "Modelo" if new_detail.capabilities.model_selection else "Voz",
                new_selections or [new_tts.voice_id],
                format_func=lambda value: new_selection_labels.get(
                    value, value or "Sin selecciones detectadas"
                ),
                key=f"new-speaker-{new_provider}-voice",
                disabled=not capabilities.can_edit_project,
            )
            new_tts.voice_id = new_voice
            new_tts.voice_label = new_selection_labels.get(new_voice, new_voice)
        if new_detail.capabilities.language_selection:
            new_languages = _provider_language_options(project, diagnostics, new_provider)
            new_language = st.selectbox(
                "Idioma",
                new_languages or [new_tts.language],
                index=(
                    new_languages.index(new_tts.language)
                    if new_tts.language in new_languages
                    else 0
                ),
                format_func=lambda value: QWEN_LANGUAGE_LABELS.get(value, value.title()),
                key=f"new-speaker-{new_provider}-language",
                disabled=not capabilities.can_edit_project,
            )
            new_tts.language = new_language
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
                not capabilities.provider_available("qwen")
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
    *,
    force_regenerate_ids: set[str] | None = None,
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
    provider_registry = create_provider_registry(paths.root)
    forced = force_regenerate_ids or set()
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
                    store.save(project, directory, sync_directory_name=False)
                progress.progress(
                    index / total,
                    text=f"Intervención {index} de {total} completada",
                )
                continue
            output_paths = prepare_generation_paths(directory, utterance, paths.root)
            provider = provider_registry.get(tts.provider)
            progress.progress(
                (index - 1) / total,
                text=(
                    f"Intervención {index} de {total} · {voice.name} · "
                    f"{provider.display_name} / {tts.voice_id} · sintetizando"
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
                        provider_registry=provider_registry,
                        output_paths=current_paths,
                        global_rules=st.session_state.global_pronunciation_rules,
                        allow_pronunciation_fallback=bool(
                            st.session_state.get(
                                f"utterance-pronunciation-fallback-{current_id}",
                                False,
                            )
                        ),
                        execution_mode=(
                            "cpu"
                            if st.session_state.get("qwen_cpu_emergency_confirmed")
                            else "cuda"
                        ),
                        confirm_cpu_fallback=bool(
                            st.session_state.get("qwen_cpu_emergency_confirmed")
                        ),
                        cache=TTSCache(paths.tts_cache),
                        force_regenerate=current_id in forced,
                    ),
                )
                if st.session_state.global_pronunciation_rules:
                    GlobalPronunciationStore(paths).save(
                        st.session_state.global_pronunciation_rules
                    )
            except SynthesisBusyError:
                failures += 1
                st.info(f"Sintetizando intervención {utterance.order:02d}…")
            except ProviderSynthesisError as exc:
                failures += 1
                st.error(
                    f"Intervención {utterance.order} · {provider.display_name}: {exc}"
                )
            except (OSError, RuntimeError, ValueError) as exc:
                failures += 1
                st.error(f"Intervención {utterance.order}: {exc}")
            finally:
                store.save(project, directory, sync_directory_name=False)
            progress.progress(index / total, text=f"Intervención {index} de {total} completada")
        _reset_artifacts()
        if not failures:
            st.toast("Síntesis completada")
    finally:
        GLOBAL_SYNTHESIS_COORDINATOR.clear_abandoned()
        _clear_diagnostics_cache()


def _run_pending_generation(
    project: DialogueProject,
    store: ProjectStore,
    paths: AppPaths,
) -> None:
    active = GLOBAL_SYNTHESIS_COORDINATOR.active
    if active is not None:
        st.info("Ya hay una síntesis activa.")
        return
    directory = _ensure_saved(store)
    progress = st.progress(0, text="Preparando generación pendiente…")
    registry = create_provider_registry(paths.root)

    def show_progress(event: BatchSynthesisProgress) -> None:
        if event.status is None:
            progress.progress(
                (event.index - 1) / event.total,
                text=(
                    f"{event.index} / {event.total} · Speaker: {event.speaker_name} · "
                    "Estado: Generando…"
                ),
            )
            return
        labels = {
            BatchSynthesisStatus.GENERATED: "Generada",
            BatchSynthesisStatus.CACHE_HIT: "Reutilizada desde caché",
            BatchSynthesisStatus.CURRENT_REUSE: "Audio actual reutilizado",
            BatchSynthesisStatus.FAILED: "Fallida",
        }
        progress.progress(
            event.index / event.total,
            text=(
                f"{event.index} / {event.total} · Speaker: {event.speaker_name} · "
                f"Estado: {labels[event.status]}"
            ),
        )
        if event.status is BatchSynthesisStatus.FAILED:
            utterance = next(
                item
                for item in project.utterances
                if item.utterance_id == event.utterance_id
            )
            st.error(
                f"Intervención {utterance.order} · {event.speaker_name}: "
                f"{event.error_message or 'No se pudo generar'}"
            )

    def persist_progress(current_project: DialogueProject, _utterance: Utterance) -> None:
        store.save(current_project, directory, sync_directory_name=False)
        if st.session_state.global_pronunciation_rules:
            GlobalPronunciationStore(paths).save(
                st.session_state.global_pronunciation_rules
            )

    def run_coordinated(
        utterance: Utterance,
        output_paths: GenerationPaths,
        action: Callable[[], Utterance],
    ) -> Utterance:
        completed = run_with_synthesis_state(
            GLOBAL_SYNTHESIS_COORDINATOR,
            utterance.utterance_id,
            output_paths.raw,
            st.session_state.session_token,
            action,
        )
        assert isinstance(completed, Utterance)
        return completed

    try:
        result = generate_pending_utterances(
            project,
            directory,
            paths.root,
            provider_registry=registry,
            global_rules=st.session_state.global_pronunciation_rules,
            allow_pronunciation_fallback=lambda utterance: bool(
                st.session_state.get(
                    f"utterance-pronunciation-fallback-{utterance.utterance_id}",
                    False,
                )
            ),
            execution_mode=(
                "cpu"
                if st.session_state.get("qwen_cpu_emergency_confirmed")
                else "cuda"
            ),
            confirm_cpu_fallback=bool(
                st.session_state.get("qwen_cpu_emergency_confirmed")
            ),
            cache=TTSCache(paths.tts_cache),
            on_progress=show_progress,
            persist=persist_progress,
            operation_runner=run_coordinated,
        )
        st.session_state.last_pending_batch_result = result
        _reset_artifacts()
        if result.failed:
            st.warning(
                f"Generación terminada: {result.failed} intervención(es) fallida(s)."
            )
        else:
            st.toast("Generación pendiente completada")
    finally:
        GLOBAL_SYNTHESIS_COORDINATOR.clear_abandoned()
        _clear_diagnostics_cache()


def _generate_one(
    project: DialogueProject,
    store: ProjectStore,
    paths: AppPaths,
    utterance_id: str,
    *,
    force_regenerate: bool = False,
) -> None:
    _run_generation(
        project,
        store,
        paths,
        [utterance_id],
        force_regenerate_ids={utterance_id} if force_regenerate else None,
    )


def _render_utterance_tts_override(
    project: DialogueProject,
    utterance: Utterance,
    diagnostics: dict[str, object],
    *,
    disabled: bool,
) -> None:
    details = _provider_diagnostics(diagnostics)
    labels = _provider_labels(diagnostics)
    provider_ids = _provider_ids(project, diagnostics)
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
        provider_ids,
        index=provider_ids.index(effective.provider),
        format_func=lambda value: labels.get(value, f"{value} · no registrado"),
        key=f"utterance-provider-{utterance.utterance_id}",
        disabled=disabled,
    )
    detail = details.get(provider)
    if detail is None:
        st.warning(f"El proveedor {provider} no está registrado en esta instalación.")
        return
    config = (
        effective
        if provider == effective.provider
        else _default_provider_config(project, diagnostics, provider)
    )
    provider_caps = detail.capabilities
    selections, selection_labels = _provider_selection_options(
        project, diagnostics, provider
    )
    voice = config.voice_id
    language = config.language
    instruction_text = config.instruction_text
    options = dict(config.generation_options)
    reset = False
    if provider_caps.model_selection or provider_caps.voice_selection:
        choices = selections or [config.voice_id]
        current_voice = config.voice_id if config.voice_id in choices else choices[0]
        voice = st.selectbox(
            (
                "Modelo para esta intervención"
                if provider_caps.model_selection
                else "Voz para esta intervención"
            ),
            choices,
            index=choices.index(current_voice),
            format_func=lambda value: selection_labels.get(value, value),
            key=f"utterance-{provider}-voice-{utterance.utterance_id}",
            disabled=disabled,
        )
    if provider_caps.language_selection:
        languages = _provider_language_options(project, diagnostics, provider)
        choices = languages or [config.language]
        current_language = (
            config.language if config.language in choices else choices[0]
        )
        language = st.selectbox(
            "Idioma para esta intervención",
            choices,
            index=choices.index(current_language),
            format_func=lambda value: QWEN_LANGUAGE_LABELS.get(value, value.title()),
            key=f"utterance-{provider}-language-{utterance.utterance_id}",
            disabled=disabled,
        )
    if provider_caps.instruct_control:
        instruction_text = st.text_input(
            "Instrucción para esta intervención",
            value=config.instruction_text or "",
            key=f"utterance-{provider}-instruction-{utterance.utterance_id}",
            disabled=disabled,
        ).strip() or None
    elif config.instruction_text:
        st.warning("La configuración guardada usa una instrucción no soportada.")
    if provider_caps.seed_control or provider_caps.sampling_controls:
        with st.expander("Opciones avanzadas del override"):
            options, reset = _sampling_controls(
                config,
                key_prefix=f"utterance-{provider}-{utterance.utterance_id}",
                disabled=disabled,
            )
    base = project.speaker(utterance.speaker_id).tts_config
    has_sampling = provider_caps.seed_control or provider_caps.sampling_controls
    current_options = _qwen_defaults(effective) if has_sampling else {}
    desired_changed = (
        provider != effective.provider
        or voice != effective.voice_id
        or language != effective.language
        or options != current_options
        or instruction_text != effective.instruction_text
    )
    updated = UtteranceTTSOverride(
        provider=provider if provider != base.provider else None,
        voice_id=voice if voice != base.voice_id else None,
        language=language if language != base.language else None,
        generation_options=(
            {
                name: value
                for name, value in options.items()
                if value != _qwen_defaults(base).get(name)
            }
            if has_sampling
            else {}
        ),
        instruction_text=(
            instruction_text if instruction_text != base.instruction_text else None
        ),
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
                store.save(project, directory, sync_directory_name=False)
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
                store.save(project, directory, sync_directory_name=False)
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
    diagnostics: dict[str, object],
    *,
    disabled: bool,
) -> None:
    source_key = f"utterance-audio-source-{utterance.utterance_id}"
    provider_id = effective_tts_config(project, utterance).provider
    source_options = [provider_id, "human_recording"]
    if utterance.audio_source_kind not in source_options:
        source_options.insert(0, utterance.audio_source_kind)
    labels = _provider_labels(diagnostics)
    selected = st.selectbox(
        "Origen del audio",
        source_options,
        index=source_options.index(utterance.audio_source_kind),
        format_func=lambda value: (
            HUMAN_RECORDING_LABEL
            if value == "human_recording"
            else labels.get(value, value)
        ),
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
                store.save(project, directory, sync_directory_name=False)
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
            store.save(project, directory, sync_directory_name=False)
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
    if st.button(
        "＋ Insertar al inicio",
        key="insert-utterance-at-start",
        disabled=not capabilities.can_edit_project,
        help="Crea una intervención nueva antes de la primera.",
    ):
        insert_utterance(project, 0)
        _reset_artifacts()
        st.rerun()
    speaker_ids = [speaker.speaker_id for speaker in project.speakers]
    speaker_names = {speaker.speaker_id: speaker.name for speaker in project.speakers}
    directory = Path(st.session_state.project_dir) if st.session_state.project_dir else None
    identity_registry = create_provider_registry(paths.root)
    for index, utterance in enumerate(list(project.utterances)):
        lifecycle = _derived_lifecycle(
            project,
            utterance,
            directory,
            diagnostics,
            identity_registry,
        )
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
                f'<span class="status-chip">{STATUS_LABELS[lifecycle]}</span></div>',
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
                diagnostics,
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
            elif lifecycle in {
                UtteranceLifecycle.DIRTY,
                UtteranceLifecycle.ERROR,
                UtteranceLifecycle.MISSING,
            }:
                message = (
                    utterance.last_synthesis_attempt.error_message
                    if utterance.last_synthesis_attempt is not None
                    and utterance.last_synthesis_attempt.status == "error"
                    else RECOVERABLE_MESSAGE
                )
                st.warning(message)
            elif (
                utterance.last_synthesis_attempt is not None
                and utterance.last_synthesis_attempt.status == "error"
            ):
                st.warning(utterance.last_synthesis_attempt.error_message or RECOVERABLE_MESSAGE)
            if (
                utterance.last_synthesis_attempt is not None
                and utterance.last_synthesis_attempt.status == "success"
                and utterance.last_synthesis_attempt.cache_status == "hit"
            ):
                st.caption("Reutilizado desde caché")
            utterance_capabilities, audio = _utterance_capabilities(
                project, utterance, directory, capabilities
            )
            if utterance_capabilities.can_play and audio:
                with st.expander("Escuchar"):
                    st.audio(str(audio), format="audio/wav")
            actions = st.columns([1.25, 1, 1, 0.5, 0.5, 0.9, 0.9])
            generate_label = (
                "Forzar regeneración"
                if lifecycle is UtteranceLifecycle.READY
                else "Regenerar"
                if lifecycle
                in {
                    UtteranceLifecycle.DIRTY,
                    UtteranceLifecycle.ERROR,
                    UtteranceLifecycle.MISSING,
                }
                else "Generar"
            )
            if actions[0].button(
                generate_label,
                key=f"generate-{utterance.utterance_id}",
                type="primary",
                disabled=not utterance_capabilities.can_synthesize,
            ):
                _generate_one(
                    project,
                    store,
                    paths,
                    utterance.utterance_id,
                    force_regenerate=lifecycle is UtteranceLifecycle.READY,
                )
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
            if st.button(
                "＋ Insertar después",
                key=f"insert-after-{utterance.utterance_id}",
                disabled=not utterance_capabilities.can_edit,
                help="Crea una intervención nueva inmediatamente después de ésta.",
            ):
                insert_utterance_after(project, utterance.utterance_id)
                _reset_artifacts()
                st.rerun()
    if st.button("＋ Añadir intervención", disabled=not capabilities.can_edit_project):
        add_utterance(project)
        st.rerun()


def _render_global_actions(
    project: DialogueProject,
    store: ProjectStore,
    paths: AppPaths,
    diagnostics: dict[str, object],
) -> None:
    project_dir = Path(st.session_state.project_dir) if st.session_state.project_dir else None
    capabilities = _project_capabilities(project, diagnostics, project_dir)
    st.markdown("## Mezcla y exportación")
    summary = pending_synthesis_summary(
        project,
        project_dir,
        create_provider_registry(paths.root),
        global_rules=st.session_state.global_pronunciation_rules,
        execution_mode=(
            "cpu"
            if st.session_state.get("qwen_cpu_emergency_confirmed")
            else "cuda"
        ),
    )
    summary_columns = st.columns(6)
    for column, label, value in zip(
        summary_columns,
        ("READY", "DRAFT", "DIRTY", "HUMAN", "ERROR", "MISSING"),
        (
            summary.ready,
            summary.draft,
            summary.dirty,
            summary.human,
            summary.error,
            summary.missing,
        ),
        strict=True,
    ):
        column.metric(label, value)
    st.caption(f"Pendientes de generar: {summary.pending} (DRAFT + DIRTY)")
    if summary.pending == 0:
        st.info("No hay intervenciones pendientes.")

    previous_result = st.session_state.get("last_pending_batch_result")
    if isinstance(previous_result, BatchSynthesisResult):
        if previous_result.failed:
            st.warning("Generación terminada con intervenciones fallidas.")
        else:
            st.success("Generación terminada.")
        result_columns = st.columns(6)
        for column, label, value in zip(
            result_columns,
            (
                "Procesadas",
                "Generadas",
                "Desde caché",
                "Fallidas",
                "Omitidas READY",
                "Omitidas HUMAN",
            ),
            (
                previous_result.processed,
                previous_result.generated,
                previous_result.cache_hits,
                previous_result.failed,
                previous_result.lifecycle.ready,
                previous_result.lifecycle.human,
            ),
            strict=True,
        ):
            column.metric(label, value)
        if previous_result.lifecycle.error or previous_result.lifecycle.missing:
            st.caption(
                f"Omitidas ERROR: {previous_result.lifecycle.error} · "
                f"Omitidas MISSING: {previous_result.lifecycle.missing}"
            )
        failures = [
            item
            for item in previous_result.items
            if item.status is BatchSynthesisStatus.FAILED
        ]
        if failures:
            with st.expander("Ver fallos de la última generación"):
                for item in failures:
                    speaker = project.speaker(item.speaker_id)
                    st.error(
                        f"Intervención {item.order} · {speaker.name}: "
                        f"{item.error_message or item.error_code or 'Error de síntesis'}"
                    )

    all_nonempty = [
        item.utterance_id
        for item in project.utterances
        if item.audio_source_kind == "human_recording"
        or (
            item.text.strip()
            and (
                effective_tts_config(project, item).voice_id
                or not capabilities.provider_requires_selection(
                    effective_tts_config(project, item).provider
                )
            )
        )
    ]
    can_generate_all = len(all_nonempty) == len(project.utterances) and bool(all_nonempty)

    def providers_available(utterance_ids: list[str]) -> bool:
        selected = [
            item for item in project.utterances if item.utterance_id in utterance_ids
        ]
        return all(
            True
            if item.audio_source_kind == "human_recording"
            else capabilities.provider_available(
                effective_tts_config(project, item).provider
            )
            for item in selected
        )

    controls = st.columns(4)
    if controls[0].button(
        "Generar pendientes",
        type="primary",
        disabled=(
            summary.pending == 0
            or capabilities.has_active_synthesis
        ),
        use_container_width=True,
    ):
        _run_pending_generation(project, store, paths)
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
            st.session_state.project_zip = None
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
        st.markdown("### Diálogo maestro")
        with st.expander("Escuchar diálogo", expanded=True):
            st.audio(str(master), format="audio/wav")
        downloads = st.columns(2)
        with master.open("rb") as handle:
            downloads[0].download_button(
                "Exportar WAV",
                data=handle,
                file_name=f"{project.title}.wav",
                mime="audio/wav",
                use_container_width=True,
            )
        if mp3 and mp3.is_file():
            with mp3.open("rb") as handle:
                downloads[1].download_button(
                    "Exportar MP3",
                    data=handle,
                    file_name=f"{project.title}.mp3",
                    mime="audio/mpeg",
                    use_container_width=True,
                )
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

    srt_content = ""
    srt_error: str | None = None
    try:
        srt_content = build_srt(project, project_dir)
    except SRTExportUnavailableError as exc:
        srt_error = str(exc)
    except (OSError, RuntimeError, ValueError) as exc:
        srt_error = f"No se pudo preparar el SRT: {exc}"
    if srt_error:
        st.warning(srt_error)
    elif capabilities.has_active_synthesis:
        st.caption("La exportación SRT estará disponible al terminar la síntesis activa.")
    st.download_button(
        "📄 Exportar subtítulos SRT",
        data=srt_content.encode("utf-8"),
        file_name=srt_export_filename(project.title),
        mime="application/x-subrip",
        key="export-srt-subtitles",
        disabled=bool(srt_error) or capabilities.has_active_synthesis,
        on_click="ignore",
        use_container_width=True,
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
    _remember_provider_catalogs(diagnostics)
    project: DialogueProject = st.session_state.project
    project_dir = Path(st.session_state.project_dir) if st.session_state.project_dir else None
    capabilities = _project_capabilities(project, diagnostics, project_dir)
    _render_sidebar(paths, store, diagnostics, capabilities)
    _render_header(project, capabilities)
    _render_qwen_backend(paths, diagnostics)
    _render_recovery(project, store, capabilities)
    st.divider()
    _render_dialogue_script_import(project, capabilities)
    st.divider()
    render_pronunciation(
        project,
        paths,
        capabilities,
        lambda speaker, text: _test_voice(
            paths,
            project,
            speaker,
            text=text,
            state_key="pronunciation_preview_audio",
        ),
    )
    st.divider()
    _render_voice_profiles(project, diagnostics, capabilities)
    st.divider()
    _render_speakers(project, paths, diagnostics, capabilities)
    _render_qwen_gallery(project, paths, diagnostics, capabilities)
    st.divider()
    _render_utterances(project, store, paths, diagnostics, capabilities)
    st.divider()
    _render_global_actions(project, store, paths, diagnostics)
