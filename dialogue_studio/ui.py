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
from .kitten_client import (
    DEFAULT_KITTEN_MODEL,
    KITTEN_MODELS,
    KittenBackendManager,
    KittenClientError,
)
from .lifecycle import UtteranceLifecycle
from .models import (
    DialogueProject,
    SpeakerProfile,
    SpeakerTTSConfig,
    Utterance,
    UtteranceTTSOverride,
    UtteranceVideo,
    effective_speaker_tts_config,
    effective_tts_config,
)
from .paths import AppPaths, safe_write_path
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
    inspect_utterance_audio,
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
from .video_assets import import_video_bytes, resolve_video_path, video_poster
from .video_models import (
    BACKGROUND_TYPES,
    WAVE_STYLE_LABELS,
    WAVE_STYLES,
    TextOverlaySettings,
    VideoSettings,
    WaveOptions,
    WaveOverride,
)
from .video_render import build_dialogue_video, build_utterance_video, render_utterance_preview
from .video_timeline import resolve_wave, utterance_background_color, visual_version
from .voice_profiles import VoiceBinding, VoiceProfile, VoiceTraits
from .voice_resolver import validate_binding_capabilities
from .wave_visualization import synthetic_preview_gif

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
AUDIO_SOURCE_LABELS = {
    "human_recording": "Grabación humana",
    "qwen": "Qwen3-TTS",
    "kitten": "KittenTTS",
}
KITTEN_UNAVAILABLE_MESSAGE = (
    "KittenTTS no está disponible. Inicia el servicio o ejecuta `make run`."
)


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
        return bool(capabilities and (capabilities.model_selection or capabilities.voice_selection))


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
                provider.list_voices(status.active_model_id) if capabilities.voice_selection else ()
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
    labels = {str(key): str(value) for key, value in raw.items()} if isinstance(raw, dict) else {}
    defaults = {"speechnote": "Speech Note", "qwen": "Qwen3-TTS", "kitten": "KittenTTS"}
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
        "lab-",
        "voice-profile-",
        "new-voice-profile-",
        "dialogue-script-",
        "pronunciation-project-",
        "utterance-pronunciation-",
        "video-",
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
        st.session_state.video_mp4 = None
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
    else:
        current = st.session_state.project
        # Streamlit can reload model modules while keeping live objects and unsaved edits.
        if (
            type(current) is not DialogueProject
            or type(getattr(current, "video_settings", None)) is not VideoSettings
            or not isinstance(
                getattr(current.video_settings, "name_layout", None), TextOverlaySettings
            )
            or any(type(item) is not Utterance for item in current.utterances)
            or any(type(item) is not SpeakerProfile for item in current.speakers)
        ):
            st.session_state.project = DialogueProject.from_dict(current.to_dict())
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
    if "video_mp4" not in st.session_state:
        st.session_state.video_mp4 = None
    if "video_webm" not in st.session_state:
        st.session_state.video_webm = None
    if "video_preview" not in st.session_state:
        st.session_state.video_preview = None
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
    st.session_state.video_mp4 = None
    st.session_state.video_webm = None
    st.session_state.video_preview = None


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
        for key in ("master_wav", "master_mp3", "project_zip", "video_mp4", "video_webm"):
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
    if utterance.lab_take:
        result = inspect_utterance_audio(utterance, project_dir)
        return getattr(result, "path", None)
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
        execution_mode=("cpu" if st.session_state.get("qwen_cpu_emergency_confirmed") else "cuda"),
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
    kitten_selection_valid = True
    if tts.provider == "kitten" and provider_available:
        from .tts.kitten_provider import KittenProvider

        kitten_selection_valid = (
            tts.model_id in KITTEN_MODELS
            and tts.language == "es"
            and tts.voice_id
            in {
                voice.voice_id
                for voice in KittenProvider(AppPaths.discover().root).list_voices(tts.model_id)
            }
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
                and kitten_selection_valid
                and utterance.audio_source_kind != "human_recording"
                and bool(utterance.text.strip())
                and (
                    bool(tts.voice_id) or not capabilities.provider_requires_selection(tts.provider)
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
            or (utterance.status == "ready" and utterance.synthesis_provenance is not None)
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
        with st.expander("KittenTTS · CPU", expanded=False):
            kitten_manager = KittenBackendManager(paths.root)
            kitten_status = provider_details.get("kitten")
            is_ready = bool(kitten_status and kitten_status.status.available)
            state = kitten_status.status.state if kitten_status else ProviderState.NOT_INSTALLED
            st.write(
                {
                    ProviderState.AVAILABLE: "● Modelo cargado · listo",
                    ProviderState.NOT_RUNNING: "○ Servicio detenido",
                    ProviderState.NOT_INSTALLED: "○ KittenTTS no disponible",
                    ProviderState.BUSY: "◐ Cargando o generando",
                    ProviderState.ERROR: "● Error del modelo",
                    ProviderState.MISCONFIGURED: "● Servicio no reconocido",
                    ProviderState.UNAVAILABLE: "○ No disponible",
                }[state]
            )
            if is_ready:
                st.caption("Modelo local cargado para CPU; síntesis sin conexión a la nube.")
                if kitten_manager.owns_process() and st.button(
                    "Detener KittenTTS", key="kitten-stop"
                ):
                    try:
                        kitten_manager.stop()
                    except KittenClientError as exc:
                        st.error("No fue posible detener KittenTTS.")
                        with st.expander("Ver detalles técnicos"):
                            st.code(str(exc))
                    else:
                        _clear_diagnostics_cache()
                        st.rerun()
            elif state in {ProviderState.NOT_RUNNING, ProviderState.NOT_INSTALLED} and st.button(
                "Iniciar KittenTTS", key="kitten-start"
            ):
                with st.spinner("Cargando modelo KittenTTS..."):
                    try:
                        KittenBackendManager(paths.root).start()
                    except KittenClientError as exc:
                        st.error("No fue posible iniciar KittenTTS.")
                        with st.expander("Ver detalles técnicos"):
                            st.code(str(exc))
                    else:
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
                record.project_id: f"{record.title} · {record.project_id[:8]}" for record in records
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
        for provider_id, values in st.session_state.get("provider_selection_catalogs", {}).items()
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
            if cpu_confirmation != bool(st.session_state.get("qwen_cpu_emergency_confirmed")):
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
                state != "offline" or not st.session_state.get("qwen_cpu_emergency_confirmed")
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
        voice_id: (label if voice_id in current else f"{label} · guardada; no detectada ahora")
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


def _provider_ids(project: DialogueProject, diagnostics: dict[str, object]) -> list[str]:
    details = _provider_diagnostics(diagnostics)
    raw_order = diagnostics.get("provider_order")
    order = [str(value) for value in raw_order] if isinstance(raw_order, (list, tuple)) else []
    provider_ids = [provider_id for provider_id in order if provider_id in details]
    provider_ids.extend(provider_id for provider_id in details if provider_id not in provider_ids)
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
    details = _provider_diagnostics(diagnostics)
    if provider_id == "kitten":
        detail = details.get(provider_id)
        voices = [voice.voice_id for voice in detail.voices] if detail else []
        return SpeakerTTSConfig(
            provider="kitten",
            model_id=DEFAULT_KITTEN_MODEL,
            voice_id=voices[0] if voices else "",
            voice_label=voices[0] if voices else "",
            language="es",
            speed=1.0,
        )
    detail = details[provider_id]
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
            binding.model_id if binding is not None and binding.provider_id == provider_id else None
        )
        if current_model and current_model not in model_ids:
            model_ids.append(current_model)
        choices = model_ids or [""]
        model_key = f"{key_prefix}-{provider_id}-model"
        model_id = (
            st.selectbox(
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
            )
            or None
        )
    if provider_caps.voice_selection:
        voice_ids = [item.voice_id for item in detail.voices]
        current_voice = (
            binding.voice_id if binding is not None and binding.provider_id == provider_id else None
        )
        if current_voice and current_voice not in voice_ids:
            voice_ids.append(current_voice)
        choices = voice_ids or [""]
        voice_key = f"{key_prefix}-{provider_id}-voice"
        voice_id = (
            st.selectbox(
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
            )
            or None
        )
    if provider_caps.language_selection:
        language_ids = [item.language_id for item in detail.languages]
        current_language = (
            binding.language if binding is not None and binding.provider_id == provider_id else None
        )
        if current_language and current_language not in language_ids:
            language_ids.append(current_language)
        choices = language_ids or [""]
        language_key = f"{key_prefix}-{provider_id}-language"
        language = (
            st.selectbox(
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
            )
            or None
        )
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
        emotion = (
            st.text_input(
                "Emoción",
                value=binding.emotion if binding and binding.emotion else "",
                key=f"{key_prefix}-{provider_id}-emotion",
                disabled=disabled,
            ).strip()
            or None
        )
    if provider_caps.instruct_control:
        instruction_text = (
            st.text_input(
                "Instrucción de voz",
                value=(binding.instruction_text if binding else None) or "",
                key=f"{key_prefix}-{provider_id}-instruction",
                disabled=disabled,
            ).strip()
            or None
        )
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
    locale = (
        st.text_input(
            "Locale preferido",
            value=(profile.locale if profile else None) or "",
            placeholder="es-MX",
            key=f"{key_prefix}-locale",
            disabled=disabled,
        ).strip()
        or None
    )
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
            "# Título opcional\n\nPROFESOR:\nBuenos días.\n\nANA:\nProfesor, tengo una pregunta."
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
            assignments.append(CharacterSpeakerAssignment.create(character, new_name))
        else:
            assignments.append(CharacterSpeakerAssignment.existing(character, selected))

    if unresolved:
        st.warning("Asigna o crea un speaker para: " + ", ".join(unresolved))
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
    st.caption("La intención sonora se guarda aparte del proveedor y del modelo concretos.")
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
                help=("Asignado a: " + ", ".join(assigned) if assigned else None),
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
                "cpu" if st.session_state.get("qwen_cpu_emergency_confirmed") else "default"
            ),
            confirm_cpu_fallback=bool(st.session_state.get("qwen_cpu_emergency_confirmed")),
        )
        provider = plan.provider
        request = plan.request

        def action() -> object:
            result = provider.synthesize(request)
            if not result.ok:
                if result.error_code is ProviderErrorCode.PROVIDER_BUSY:
                    raise SynthesisBusyError(result.message or "El proveedor TTS está ocupado")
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
    if state_key == "preview_voice":
        st.session_state.preview_voice_provider = provider.provider_id
        st.session_state.preview_voice_model = request.model_id
        st.session_state.preview_voice_selection = request.voice_id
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


def _invalidate_visual_exports(project: DialogueProject) -> None:
    project.touch()
    st.session_state.video_mp4 = None
    st.session_state.video_webm = None
    st.session_state.project_zip = None


def _wave_style_selector(
    label: str,
    style: str | None,
    inherited: str,
    key: str,
    *,
    disabled: bool,
) -> str | None:
    choices = [None, *WAVE_STYLES]
    return st.selectbox(
        label,
        choices,
        index=choices.index(style),
        key=key,
        disabled=disabled,
        format_func=lambda value: inherited if value is None else WAVE_STYLE_LABELS[value],
    )


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_video_poster(path: Path, modified_ns: int) -> bytes:
    return video_poster(path)


def _show_background_poster(directory: Path, relative: str) -> None:
    try:
        resource = resolve_video_path(directory, relative)
        assert resource is not None
        st.image(_cached_video_poster(resource, resource.stat().st_mtime_ns), width=360)
    except (OSError, ValueError) as exc:
        st.warning(f"El fondo no está disponible: {exc}")


def _select_video_file(key: str, *, disabled: bool):
    return st.file_uploader(
        "Subir imagen o video de fondo",
        type=["png", "jpg", "jpeg", "mp4", "mov", "mkv", "webm"],
        key=key,
        disabled=disabled,
    )


def _render_speaker_video(
    project: DialogueProject,
    speaker: SpeakerProfile,
    store: ProjectStore,
    *,
    disabled: bool,
) -> None:
    with st.expander("Presentación en video"):
        st.caption("Dialogue Studio anima la señal del WAV con estos ajustes para el hablante.")
        key = f"video-speaker-{speaker.speaker_id}"
        color = st.color_picker(
            "Color del hablante y de la onda",
            speaker.visual_color,
            key=f"{key}-color",
            disabled=disabled,
        ).upper()
        if color != speaker.visual_color:
            speaker.visual_color = color
            _invalidate_visual_exports(project)
        current = speaker.wave_override or WaveOverride()
        style = _wave_style_selector(
            "Estilo predeterminado de amplitud",
            current.style,
            "Heredar del proyecto",
            f"{key}-style",
            disabled=disabled,
        )
        default = project.video_settings
        candidate = replace(current, style=style)
        if st.checkbox(
            "Ajustar tamaño y posición para este hablante",
            value=any(
                value is not None
                for value in (
                    current.width_percent,
                    current.height_percent,
                    current.x_percent,
                    current.y_percent,
                )
            ),
            key=f"{key}-geometry",
            disabled=disabled,
        ):
            controls = st.columns(4)
            candidate.width_percent = controls[0].slider(
                "Ancho (%)",
                20,
                100,
                current.width_percent or default.wave_width_percent,
                key=f"{key}-width",
                disabled=disabled,
            )
            candidate.height_percent = controls[1].slider(
                "Alto (%)",
                8,
                50,
                current.height_percent or default.wave_height_percent,
                key=f"{key}-height",
                disabled=disabled,
            )
            candidate.x_percent = controls[2].slider(
                "Posición horizontal (%)",
                0,
                100,
                current.x_percent if current.x_percent is not None else default.wave_x_percent,
                key=f"{key}-x",
                disabled=disabled,
            )
            candidate.y_percent = controls[3].slider(
                "Posición vertical (%)",
                0,
                100,
                current.y_percent if current.y_percent is not None else default.wave_y_percent,
                key=f"{key}-y",
                disabled=disabled,
            )
        else:
            candidate = replace(
                candidate, width_percent=None, height_percent=None, x_percent=None, y_percent=None
            )
        if style == "point":
            candidate.point_size = st.slider(
                "Tamaño de puntos (px)",
                1,
                8,
                current.point_size or default.wave_point_size,
                key=f"{key}-point-size",
                disabled=disabled,
            )
        elif style in {"line", "p2p", "cline", "continuous"}:
            candidate.line_width = st.slider(
                "Grosor de línea (px)",
                1,
                6,
                current.line_width or default.wave_line_width,
                key=f"{key}-line-width",
                disabled=disabled,
            )
        elif style in {"bars", "bars_symmetric"}:
            bars = st.columns(2)
            candidate.bar_width = bars[0].slider(
                "Anchura de barras (px)",
                2,
                30,
                current.bar_width or default.wave_bar_width,
                key=f"{key}-bar-width",
                disabled=disabled,
            )
            candidate.bar_gap = bars[1].slider(
                "Separación entre barras (px)",
                0,
                30,
                current.bar_gap if current.bar_gap is not None else default.wave_bar_gap,
                key=f"{key}-bar-gap",
                disabled=disabled,
            )
        override = None if candidate == WaveOverride() else candidate
        if override != speaker.wave_override:
            speaker.wave_override = override
            _invalidate_visual_exports(project)
        solid = None
        if st.checkbox(
            "Elegir color de fondo para este hablante",
            value=speaker.video_background_color is not None,
            key=f"{key}-choose-background",
            disabled=disabled,
        ):
            solid = st.color_picker(
                "Color de fondo del hablante",
                speaker.video_background_color or default.background_color,
                key=f"{key}-background-color",
                disabled=disabled,
            ).upper()
        if solid != speaker.video_background_color:
            speaker.video_background_color = solid
            _invalidate_visual_exports(project)
        panel = st.popover(
            "Fondo personalizado (opcional)", key=f"{key}-background", on_change="rerun"
        )
        if panel.open:
            with panel:
                st.caption(
                    "El color sólido basta para generar el video. Puedes usar un clip como fondo."
                )
                directory = (
                    Path(st.session_state.project_dir) if st.session_state.project_dir else None
                )
                if speaker.default_video_relative_path and directory:
                    _show_background_poster(directory, speaker.default_video_relative_path)
                uploaded = _select_video_file(f"{key}-upload", disabled=disabled)
                if st.button(
                    "Usar como fondo", key=f"{key}-import", disabled=disabled or uploaded is None
                ):
                    try:
                        directory = _ensure_saved(store)
                        assert uploaded is not None
                        relative, _ = import_video_bytes(
                            directory, uploaded.getvalue(), uploaded.name
                        )
                        speaker.default_video_relative_path = relative
                        _invalidate_visual_exports(project)
                        _ensure_saved(store)
                        st.rerun()
                    except (OSError, RuntimeError, ValueError) as exc:
                        st.error(f"No se importó el fondo: {exc}")
                if st.button(
                    "Quitar fondo de video",
                    key=f"{key}-remove",
                    disabled=disabled or speaker.default_video_relative_path is None,
                ):
                    speaker.default_video_relative_path = None
                    _invalidate_visual_exports(project)
                    st.rerun()


def _render_utterance_background(
    project: DialogueProject,
    utterance: Utterance,
    store: ProjectStore,
    key: str,
    *,
    disabled: bool,
) -> None:
    panel = st.popover("Fondo personalizado (opcional)", key=f"{key}-background", on_change="rerun")
    if not panel.open:
        return
    with panel:
        st.caption("El WAV se convierte en video sobre un fondo sólido si no eliges un clip.")
        labels = {
            "speaker": "Heredar el fondo del hablante",
            "custom": "Elegir otro video de fondo",
            "none": "Usar fondo sólido",
        }
        choice = st.selectbox(
            "Fondo de esta intervención",
            list(labels),
            index=list(labels).index(utterance.video_mode),
            format_func=labels.get,
            key=f"{key}-background-mode",
            disabled=disabled,
        )
        if choice == "custom":
            directory = Path(st.session_state.project_dir) if st.session_state.project_dir else None
            if utterance.video_relative_path and directory:
                _show_background_poster(directory, utterance.video_relative_path)
            uploaded = _select_video_file(f"{key}-upload", disabled=disabled)
            if st.button(
                "Usar como fondo", key=f"{key}-import", disabled=disabled or uploaded is None
            ):
                try:
                    directory = _ensure_saved(store)
                    assert uploaded is not None
                    relative, _ = import_video_bytes(directory, uploaded.getvalue(), uploaded.name)
                    utterance.video_relative_path = relative
                    utterance.video_mode = "custom"
                    _invalidate_visual_exports(project)
                    _ensure_saved(store)
                    st.rerun()
                except (OSError, RuntimeError, ValueError) as exc:
                    st.error(f"No se importó el fondo: {exc}")
            if not utterance.video_relative_path:
                st.caption("Elige un archivo para aplicar el fondo personalizado.")
                return
        if choice != utterance.video_mode:
            utterance.video_mode = choice
            _invalidate_visual_exports(project)


@st.cache_data(show_spinner=False, max_entries=128)
def _cached_wav_sha256(path: Path, modified_ns: int, size: int) -> str:
    return sha256_file(path)


def _audio_version(audio: Path) -> str:
    metadata = audio.stat()
    return _cached_wav_sha256(audio, metadata.st_mtime_ns, metadata.st_size)


def _render_utterance_video_options(
    project: DialogueProject,
    utterance: Utterance,
    key: str,
    *,
    disabled: bool,
) -> None:
    current = utterance.wave_override or WaveOverride()
    wave = resolve_wave(project, utterance)
    style = _wave_style_selector(
        "Estilo de visualización",
        current.style,
        "Heredar configuración del hablante",
        f"{key}-style",
        disabled=disabled,
    )
    color = None
    if st.checkbox(
        "Personalizar el color",
        value=current.color is not None,
        key=f"{key}-choose-color",
        disabled=disabled,
    ):
        color = st.color_picker(
            "Color de esta intervención",
            current.color or wave.color,
            key=f"{key}-color",
            disabled=disabled,
        ).upper()
    amplitude = st.slider(
        "Altura máxima de amplitud (%)",
        10,
        100,
        wave.amplitude_percent,
        key=f"{key}-amplitude",
        disabled=disabled,
    )
    candidate = replace(
        current,
        style=style,
        color=color,
        amplitude_percent=(
            amplitude if amplitude != wave.amplitude_percent else current.amplitude_percent
        ),
    )
    override = None if candidate == WaveOverride() else candidate
    if override != utterance.wave_override:
        utterance.wave_override = override
        _invalidate_visual_exports(project)

    options = project.video_settings
    checks = st.columns(2)
    show_name = checks[0].checkbox(
        "Mostrar nombre del hablante",
        options.show_names if utterance.video_show_name is None else utterance.video_show_name,
        key=f"{key}-show-name",
        disabled=disabled,
    )
    show_subtitle = checks[1].checkbox(
        "Mostrar subtítulo",
        options.show_subtitles
        if utterance.video_show_subtitle is None
        else utterance.video_show_subtitle,
        key=f"{key}-show-subtitle",
        disabled=disabled,
    )
    desired_name = None if show_name == options.show_names else show_name
    desired_subtitle = None if show_subtitle == options.show_subtitles else show_subtitle
    solid = None
    if st.checkbox(
        "Personalizar el color sólido del fondo",
        value=utterance.video_background_color is not None,
        key=f"{key}-choose-solid",
        disabled=disabled,
    ):
        solid = st.color_picker(
            "Color sólido del fondo",
            utterance_background_color(project, utterance),
            key=f"{key}-solid",
            disabled=disabled,
        ).upper()
    if (desired_name, desired_subtitle, solid) != (
        utterance.video_show_name,
        utterance.video_show_subtitle,
        utterance.video_background_color,
    ):
        utterance.video_show_name = desired_name
        utterance.video_show_subtitle = desired_subtitle
        utterance.video_background_color = solid
        _invalidate_visual_exports(project)


def _transparent_preview(clip: bytes | str, key: str, *, loop: bool = False) -> None:
    backdrop = st.selectbox(
        "Fondo de previsualización",
        ("Cuadros grises", "Color de prueba"),
        key=f"{key}-backdrop",
    )
    if backdrop == "Color de prueba":
        color = st.color_picker("Color de prueba", "#6054B8", key=f"{key}-test-color")
        background = f"background-color:{color};"
    else:
        background = (
            "background:conic-gradient(#D8D8D8 25%,#B6B6B6 0 50%,"
            "#D8D8D8 0 75%,#B6B6B6 0) 0 0 / 24px 24px;"
        )
    st.markdown(f"<style>.st-key-{key} video{{{background}}}</style>", unsafe_allow_html=True)
    with st.container(key=key):
        st.video(clip, format="video/webm", muted=loop, loop=loop, width=640)


def _video_download(path: Path, label: str, key: str) -> None:
    with path.open("rb") as handle:
        st.download_button(
            label,
            handle,
            file_name=path.name,
            mime=f"video/{path.suffix[1:]}",
            key=key,
            on_click="ignore",
        )


def _render_utterance_video(
    project: DialogueProject,
    utterance: Utterance,
    store: ProjectStore,
    audio: Path | None,
    *,
    disabled: bool,
    ffmpeg_available: bool,
) -> None:
    key = f"video-utterance-{utterance.utterance_id}"
    directory = Path(st.session_state.project_dir) if st.session_state.project_dir else None
    version = _audio_version(audio) if audio else None
    previous = utterance.video
    ready = bool(audio and ffmpeg_available and not disabled)
    current_visuals = visual_version(project, utterance)
    previous_path = None
    if previous and directory:
        try:
            candidate = safe_write_path(directory, previous.relative_path)
            if candidate.is_file():
                previous_path = candidate
        except ValueError:
            pass
    previous_current = bool(
        previous
        and previous_path
        and version == previous.source_audio_version
        and current_visuals == previous.visual_version
    )
    if previous is None:
        st.caption("Video · no generado")
    elif previous_path is None:
        st.warning("El MP4 guardado no está disponible. Puedes generar otra versión.")
    elif version != previous.source_audio_version:
        st.warning("Video desactualizado. El WAV vigente ya no coincide con el que usó este MP4.")
    elif not previous_current:
        st.warning("Video desactualizado. Cambiaste la presentación del MP4.")
    else:
        st.caption("Video · generado desde el WAV vigente")

    if audio is None:
        st.caption("Primero genera y revisa el audio de esta intervención.")
    elif not ffmpeg_available:
        st.caption("FFmpeg y FFprobe son necesarios para previsualizar y exportar.")
    if st.button("Generar video de esta intervención", key=f"{key}-open", disabled=not ready):
        st.session_state[f"{key}-open-panel"] = True
    open_panel = st.session_state.get(f"{key}-open-panel", False)
    if not (open_panel or previous or utterance.video_webm):
        return

    with st.container(border=True, key=f"{key}-panel"):
        st.markdown("#### Video de la intervención")
        st.caption("La visualización usa la amplitud del WAV seleccionado.")
        _render_utterance_video_options(project, utterance, key, disabled=disabled)
        background_type = project.video_settings.effective_background_type
        if background_type == "custom":
            _render_utterance_background(project, utterance, store, key, disabled=disabled)
        current_visuals = visual_version(project, utterance)
        transparent_preview = background_type == "transparent"
        signature = (
            utterance.utterance_id,
            version,
            visual_version(project, utterance, transparent=transparent_preview),
        )
        actions = st.columns(3)
        if actions[0].button(
            "Previsualizar onda del WAV", key=f"{key}-preview", disabled=not ready
        ):
            try:
                assert directory is not None
                with st.spinner("Dibujando la amplitud del WAV…"):
                    clip = render_utterance_preview(
                        project, directory, utterance.utterance_id, transparent=transparent_preview
                    )
                st.session_state.video_preview = (signature, clip)
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"No se pudo preparar la vista previa: {exc}")
        for column, transparent, label, suffix in (
            (actions[1], False, "MP4", ""),
            (actions[2], True, "WebM transparente", "-webm"),
        ):
            if not column.button(
                f"Generar {label}", key=f"{key}-build{suffix}", disabled=not ready
            ):
                continue
            try:
                assert audio is not None and version is not None
                directory = _ensure_saved(store)
                with st.spinner(f"Generando {label} a partir del WAV…"):
                    path = build_utterance_video(
                        project,
                        directory,
                        utterance.utterance_id,
                        transparent=transparent,
                        include_audio=not transparent or project.video_settings.include_webm_audio,
                    )
                if sha256_file(audio) != version:
                    raise ValueError(
                        "El WAV cambió durante la exportación. Vuelve a revisar el audio."
                    )
                wave = resolve_wave(project, utterance)
                export = UtteranceVideo(
                    path.relative_to(directory).as_posix(),
                    version,
                    visual_version(project, utterance, transparent=transparent),
                    wave.style,
                    wave.color,
                )
                if transparent:
                    utterance.video_webm = export
                else:
                    utterance.video = export
                _ensure_saved(store)
                st.rerun()
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"No se pudo generar {label}: {exc}")
        preview = st.session_state.video_preview
        if preview and preview[0] == signature and ready:
            st.caption(
                "La vista previa usa hasta tres segundos de las muestras del WAV seleccionado."
            )
            if transparent_preview:
                _transparent_preview(preview[1], f"{key}-preview-alpha", loop=True)
            else:
                st.video(preview[1], autoplay=True, muted=True, loop=True, width=640)
        if previous_path:
            current = (
                previous_current
                and previous is not None
                and current_visuals == previous.visual_version
            )
            st.video(str(previous_path), width=640)
            _video_download(
                previous_path,
                "Descargar MP4" if current else "Descargar MP4 anterior",
                f"{key}-download",
            )
        saved_overlay = utterance.video_webm
        if saved_overlay and directory:
            try:
                overlay_path = safe_write_path(directory, saved_overlay.relative_path)
                if not overlay_path.is_file():
                    raise FileNotFoundError("El WebM guardado no está disponible.")
            except (OSError, ValueError) as exc:
                st.warning(str(exc))
            else:
                if (
                    version != saved_overlay.source_audio_version
                    or saved_overlay.visual_version != visual_version(
                        project, utterance, transparent=True
                    )
                ):
                    st.warning("WebM desactualizado. Puedes generar una versión nueva.")
                _transparent_preview(str(overlay_path), f"{key}-export-alpha")
                _video_download(
                    overlay_path, "Descargar WebM transparente para OBS", f"{key}-download-webm"
                )


def _render_speakers(
    project: DialogueProject,
    paths: AppPaths,
    store: ProjectStore,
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
        color = speaker.visual_color
        with st.container(border=True, key=f"speaker-card-{speaker.speaker_id}"):
            st.markdown(
                f'<div class="speaker-rule" style="background:{color}"></div>',
                unsafe_allow_html=True,
            )
            columns = st.columns(2)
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
                "Motor de síntesis",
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
            _render_speaker_video(
                project, speaker, store, disabled=not capabilities.can_edit_project
            )

            profile_options: list[str | None] = [
                None,
                *(profile.profile_id for profile in project.voice_profiles),
            ]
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
                model_id = config.model_id
                language = config.language
                speed = config.speed
                generation_options = dict(config.generation_options)
                instruction_text = config.instruction_text
                reset = False

                if config.provider == "kitten":
                    model_choices = [item.model_id for item in detail.models]
                    if config.model_id and config.model_id not in model_choices:
                        model_choices.append(config.model_id)
                    model_choices = model_choices or [DEFAULT_KITTEN_MODEL]
                    model_key = f"speaker-kitten-model-{speaker.speaker_id}"
                    model_id = st.selectbox(
                        "Modelo",
                        model_choices,
                        format_func=lambda value: value.rsplit("/", 1)[-1],
                        key=model_key,
                        disabled=not capabilities.can_edit_project or using_profile,
                        **_selectbox_model_default(
                            st.session_state,
                            model_key,
                            model_choices,
                            config.model_id
                            if config.model_id in model_choices
                            else model_choices[0],
                        ),
                    )
                    from .tts.kitten_provider import KittenProvider

                    voices = KittenProvider(paths.root).list_voices(model_id)
                    voice_choices = [item.voice_id for item in voices]
                    if (
                        config.voice_id
                        and config.voice_id not in voice_choices
                        and model_id == config.model_id
                    ):
                        voice_choices.append(config.voice_id)
                    if not voice_choices:
                        st.info("Carga KittenTTS para consultar las voces españolas disponibles.")
                    voice_choices = voice_choices or [""]
                    voice_key = (
                        f"speaker-kitten-voice-{speaker.speaker_id}-{model_id.rsplit('/', 1)[-1]}"
                    )
                    voice = st.selectbox(
                        "Voz",
                        voice_choices,
                        key=voice_key,
                        disabled=not capabilities.can_edit_project or using_profile or not voices,
                        **_selectbox_model_default(
                            st.session_state,
                            voice_key,
                            voice_choices,
                            config.voice_id
                            if config.voice_id in voice_choices
                            else voice_choices[0],
                        ),
                    )
                    voice_label = voice
                    language = st.selectbox(
                        "Idioma",
                        ["es"],
                        format_func=lambda _value: "Español",
                        key=f"speaker-kitten-language-{speaker.speaker_id}",
                        disabled=True,
                    )
                    speed = st.number_input(
                        "Velocidad",
                        min_value=0.5,
                        max_value=2.0,
                        value=float(config.speed if config.speed is not None else 1.0),
                        step=0.05,
                        format="%.2f",
                        key=f"speaker-kitten-speed-{speaker.speaker_id}",
                        disabled=not capabilities.can_edit_project or using_profile,
                    )
                    st.caption(
                        "● Modelo cargado"
                        if detail.status.available and model_id == detail.status.active_model_id
                        else "○ Modelo no disponible. No se descargará automáticamente."
                    )
                    with st.expander("Opciones avanzadas de KittenTTS"):
                        st.caption(
                            "kittenml 0.9.8 con nano no expone seed, presets expresivos, "
                            "temperatura ni control de prosodia en este backend. "
                            "La normalización a 48 kHz se aplica después al mezclar."
                        )
                        st.caption("El servicio solo escucha en 127.0.0.1; puerto interno 8767.")
                elif provider_caps.model_selection or provider_caps.voice_selection:
                    choices = selections or [config.voice_id]
                    current = config.voice_id if config.voice_id in choices else choices[0]
                    selection_label = "Modelo" if provider_caps.model_selection else "Voz"
                    voice_key = f"speaker-voice-{speaker.speaker_id}"
                    voice = st.selectbox(
                        selection_label,
                        choices,
                        format_func=lambda value, current_labels=selection_labels: (
                            current_labels.get(value, value or "Sin selecciones detectadas")
                        ),
                        key=voice_key,
                        disabled=not capabilities.can_edit_project or using_profile,
                        **_selectbox_model_default(st.session_state, voice_key, choices, current),
                    )
                    if voice != config.voice_id:
                        voice_label = selection_labels.get(voice, voice)
                else:
                    st.caption("Este proveedor no requiere elegir modelo ni voz.")

                if provider_caps.language_selection and config.provider != "kitten":
                    languages = _provider_language_options(project, diagnostics, config.provider)
                    choices = languages or [config.language]
                    current_language = config.language if config.language in choices else choices[0]
                    language = st.selectbox(
                        "Idioma",
                        choices,
                        index=choices.index(current_language),
                        format_func=lambda value: QWEN_LANGUAGE_LABELS.get(value, value.title()),
                        key=f"speaker-language-{speaker.speaker_id}",
                        disabled=not capabilities.can_edit_project or using_profile,
                    )

                if provider_caps.instruct_control:
                    instruction_text = (
                        st.text_input(
                            "Instrucción de voz",
                            value=config.instruction_text or "",
                            key=f"speaker-instruction-{speaker.speaker_id}",
                            disabled=not capabilities.can_edit_project or using_profile,
                        ).strip()
                        or None
                    )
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
                    model_id=model_id,
                    speed=speed,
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
                    updated.model_id != config.model_id
                    or updated.speed != config.speed
                    or updated.voice_id != config.voice_id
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
            provider_available = capabilities.provider_available(effective_config.provider)
            kitten_preview_valid = True
            if effective_config.provider == "kitten":
                from .tts.kitten_provider import KittenProvider

                kitten_preview_valid = (
                    effective_config.model_id in KITTEN_MODELS
                    and effective_config.voice_id
                    in {
                        item.voice_id
                        for item in KittenProvider(paths.root).list_voices(
                            effective_config.model_id
                        )
                    }
                )
            preview_text = (
                st.text_input(
                    "Texto de prueba de voz",
                    value="Esta es una prueba de voz para Dialogue Studio.",
                    key=f"kitten-preview-text-{speaker.speaker_id}",
                )
                if effective_config.provider == "kitten"
                else None
            )
            if actions[0].button(
                "▶ Probar voz" if effective_config.provider == "kitten" else "Probar voz",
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
                    or (effective_config.provider == "kitten" and not preview_text.strip())
                    or not kitten_preview_valid
                ),
            ):
                try:
                    _test_voice(paths, project, speaker, text=preview_text)
                    _clear_diagnostics_cache()
                except (
                    OSError,
                    ValueError,
                    ProviderSynthesisError,
                    SynthesisBusyError,
                ) as exc:
                    if effective_config.provider == "kitten":
                        st.error("No fue posible generar el audio con KittenTTS.")
                        with st.expander("Ver detalles técnicos"):
                            st.code(str(exc))
                    else:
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
        preview_info = probe_audio(Path(preview))
        st.caption(
            f"Motor: {st.session_state.get('preview_voice_provider', 'TTS')} · "
            f"Modelo: {st.session_state.get('preview_voice_model') or 'predeterminado'} · "
            f"Voz: {st.session_state.get('preview_voice_selection') or 'predeterminada'} · "
            f"Duración: {preview_info.duration_seconds:.2f} s · "
            f"Sample rate original: {preview_info.sample_rate / 1000:g} kHz"
        )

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
        if new_provider == "kitten":
            model_ids = [item.model_id for item in new_detail.models]
            new_tts.model_id = st.selectbox(
                "Modelo",
                model_ids or [DEFAULT_KITTEN_MODEL],
                format_func=lambda value: value.rsplit("/", 1)[-1],
                key="new-speaker-kitten-model",
                disabled=not capabilities.can_edit_project,
            )
            from .tts.kitten_provider import KittenProvider

            voices = KittenProvider(paths.root).list_voices(new_tts.model_id)
            voice_ids = [item.voice_id for item in voices]
            if voice_ids:
                new_tts.voice_id = st.selectbox(
                    "Voz española",
                    voice_ids,
                    key="new-speaker-kitten-voice",
                    disabled=not capabilities.can_edit_project,
                )
                new_tts.voice_label = new_tts.voice_id
            else:
                st.info("Carga KittenTTS para elegir una voz española.")
            new_tts.speed = st.number_input(
                "Velocidad",
                min_value=0.5,
                max_value=2.0,
                value=1.0,
                step=0.05,
                format="%.2f",
                key="new-speaker-kitten-speed",
                disabled=not capabilities.can_edit_project,
            )
        elif new_detail.capabilities.model_selection or new_detail.capabilities.voice_selection:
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
                format_func=lambda value: (
                    "Español"
                    if new_provider == "kitten" and value == "es"
                    else QWEN_LANGUAGE_LABELS.get(value, value.title())
                ),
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
        default_voices = [voice for voice in ("serena", "vivian", "ryan") if voice in qwen_voices]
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
                        "cpu" if st.session_state.get("qwen_cpu_emergency_confirmed") else "cuda"
                    ),
                    confirm_cpu_fallback=bool(st.session_state.get("qwen_cpu_emergency_confirmed")),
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
                            voice_label=QWEN_VOICE_LABELS.get(record.voice_id, record.voice_id),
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
                    "Generando audio con KittenTTS..."
                    if tts.provider == "kitten"
                    else f"Intervención {index} de {total} · {voice.name} · "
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
                if tts.provider == "kitten":
                    st.toast("Audio generado correctamente con KittenTTS")
            except SynthesisBusyError:
                failures += 1
                st.info(f"Sintetizando intervención {utterance.order:02d}…")
            except ProviderSynthesisError as exc:
                failures += 1
                if tts.provider == "kitten":
                    st.error("No fue posible generar el audio con KittenTTS.")
                    with st.expander("Ver detalles técnicos"):
                        st.code(str(exc))
                else:
                    st.error(f"Intervención {utterance.order} · {provider.display_name}: {exc}")
            except (OSError, RuntimeError, ValueError) as exc:
                failures += 1
                if tts.provider == "kitten":
                    st.error("No fue posible generar el audio con KittenTTS.")
                    with st.expander("Ver detalles técnicos"):
                        st.code(str(exc))
                else:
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
                item for item in project.utterances if item.utterance_id == event.utterance_id
            )
            st.error(
                f"Intervención {utterance.order} · {event.speaker_name}: "
                f"{event.error_message or 'No se pudo generar'}"
            )

    def persist_progress(current_project: DialogueProject, _utterance: Utterance) -> None:
        store.save(current_project, directory, sync_directory_name=False)
        if st.session_state.global_pronunciation_rules:
            GlobalPronunciationStore(paths).save(st.session_state.global_pronunciation_rules)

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
                "cpu" if st.session_state.get("qwen_cpu_emergency_confirmed") else "cuda"
            ),
            confirm_cpu_fallback=bool(st.session_state.get("qwen_cpu_emergency_confirmed")),
            cache=TTSCache(paths.tts_cache),
            on_progress=show_progress,
            persist=persist_progress,
            operation_runner=run_coordinated,
        )
        st.session_state.last_pending_batch_result = result
        _reset_artifacts()
        if result.failed:
            st.warning(f"Generación terminada: {result.failed} intervención(es) fallida(s).")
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
            base = effective_tts_config(project, utterance)
            replacement = UtteranceTTSOverride(
                model_id=base.model_id,
                voice_id=base.voice_id or None,
                language=base.language,
                speed=base.speed,
                generation_options=dict(base.generation_options),
            )
        else:
            replacement = None
        previous_provider = effective_tts_config(project, utterance).provider
        update_utterance_tts_override(project, utterance.utterance_id, replacement)
        if effective_tts_config(project, utterance).provider != previous_provider:
            _request_project_widget_reset()
        _reset_artifacts()
        st.rerun()
    if not enabled or existing is None:
        return

    effective = effective_tts_config(project, utterance)
    if effective.provider not in provider_ids:
        provider_ids.append(effective.provider)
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
        if provider != "kitten":
            st.warning(f"El proveedor {provider} no está registrado en esta instalación.")
        return
    config = (
        effective
        if provider == effective.provider
        else _default_provider_config(project, diagnostics, provider)
    )
    provider_caps = detail.capabilities
    selections, selection_labels = _provider_selection_options(project, diagnostics, provider)
    voice = config.voice_id
    model_id = config.model_id
    language = config.language
    speed = config.speed
    instruction_text = config.instruction_text
    options = dict(config.generation_options)
    reset = False
    if provider == "kitten":
        model_choices = [item.model_id for item in detail.models]
        if config.model_id and config.model_id not in model_choices:
            model_choices.append(config.model_id)
        model_choices = model_choices or [DEFAULT_KITTEN_MODEL]
        model_id = st.selectbox(
            "Modelo KittenTTS para esta intervención",
            model_choices,
            format_func=lambda value: value.rsplit("/", 1)[-1],
            index=model_choices.index(config.model_id) if config.model_id in model_choices else 0,
            key=f"utterance-kitten-model-{utterance.utterance_id}",
            disabled=disabled,
        )
        from .tts.kitten_provider import KittenProvider

        voices = KittenProvider(AppPaths.discover().root).list_voices(model_id)
        voice_choices = [item.voice_id for item in voices]
        if config.voice_id and config.voice_id not in voice_choices and model_id == config.model_id:
            voice_choices.append(config.voice_id)
        voice_choices = voice_choices or [""]
        voice = st.selectbox(
            "Voz española para esta intervención",
            voice_choices,
            index=voice_choices.index(config.voice_id) if config.voice_id in voice_choices else 0,
            key=f"utterance-kitten-voice-{utterance.utterance_id}-{model_id.rsplit('/', 1)[-1]}",
            disabled=disabled or not voices,
        )
        language = "es"
        selected_speed = st.number_input(
            "Velocidad para esta intervención",
            min_value=0.5,
            max_value=2.0,
            value=float(config.speed if config.speed is not None else 1.0),
            step=0.05,
            format="%.2f",
            key=f"utterance-kitten-speed-{utterance.utterance_id}",
            disabled=disabled,
        )
        if config.speed is not None or selected_speed != 1.0:
            speed = selected_speed
    elif provider_caps.model_selection or provider_caps.voice_selection:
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
    if provider_caps.language_selection and provider != "kitten":
        languages = _provider_language_options(project, diagnostics, provider)
        choices = languages or [config.language]
        current_language = config.language if config.language in choices else choices[0]
        language = st.selectbox(
            "Idioma para esta intervención",
            choices,
            index=choices.index(current_language),
            format_func=lambda value: QWEN_LANGUAGE_LABELS.get(value, value.title()),
            key=f"utterance-{provider}-language-{utterance.utterance_id}",
            disabled=disabled,
        )
    if provider_caps.instruct_control:
        instruction_text = (
            st.text_input(
                "Instrucción para esta intervención",
                value=config.instruction_text or "",
                key=f"utterance-{provider}-instruction-{utterance.utterance_id}",
                disabled=disabled,
            ).strip()
            or None
        )
    elif config.instruction_text:
        st.warning("La configuración guardada usa una instrucción no soportada.")
    if provider_caps.seed_control or provider_caps.sampling_controls:
        with st.expander("Opciones avanzadas del override"):
            options, reset = _sampling_controls(
                config,
                key_prefix=f"utterance-{provider}-{utterance.utterance_id}",
                disabled=disabled,
            )
    speaker = project.speaker(utterance.speaker_id)
    default_provider = effective_speaker_tts_config(project, speaker).provider
    base = effective_speaker_tts_config(project, speaker, provider_id=provider)
    has_sampling = provider_caps.seed_control or provider_caps.sampling_controls
    current_options = _qwen_defaults(effective) if has_sampling else {}
    desired_changed = (
        provider != effective.provider
        or model_id != effective.model_id
        or speed != effective.speed
        or voice != effective.voice_id
        or language != effective.language
        or options != current_options
        or instruction_text != effective.instruction_text
    )
    updated = UtteranceTTSOverride(
        provider=(
            provider if provider != default_provider or provider == existing.provider else None
        ),
        model_id=model_id if model_id != base.model_id else None,
        speed=speed if speed != base.speed else None,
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
        instruction_text=(instruction_text if instruction_text != base.instruction_text else None),
    )
    if desired_changed:
        update_utterance_tts_override(project, utterance.utterance_id, updated)
        _reset_artifacts()
        if provider != effective.provider:
            _request_project_widget_reset()
        if reset or provider != effective.provider:
            st.rerun()


def _cached_individual_mp3(
    paths: AppPaths,
    utterance: Utterance,
    audio: Path | None,
) -> Path | None:
    if audio is None:
        return None
    digest = utterance.lab_take.sha256 if utterance.lab_take else utterance.sha256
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
    wav_label = "WAV normalizado" if human else "Descargar WAV"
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
        audio is not None and bool(diagnostics["ffmpeg"]) and not capabilities.has_active_synthesis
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
            st.error(f"Falta la grabación humana normalizada de la intervención {utterance.order}.")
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
    current = utterance.audio_source_kind
    source_key = f"utterance-audio-source-{utterance.utterance_id}-{current}"
    source_options = list(AUDIO_SOURCE_LABELS)
    legacy_label = _provider_labels(diagnostics).get(current, current)
    selected = st.selectbox(
        "Origen del audio",
        source_options,
        index=source_options.index(current) if current in source_options else None,
        placeholder=f"{legacy_label} (origen guardado)",
        format_func=AUDIO_SOURCE_LABELS.__getitem__,
        key=source_key,
        disabled=disabled,
    )
    if selected is not None and selected != current:
        change_source = True
        delete_recording = False
        if current == "human_recording" and utterance.human_recording is not None:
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
            change_source = st.button(
                "Confirmar cambio de origen",
                key=f"human-source-confirm-{utterance.utterance_id}",
                disabled=disabled,
            )
            if change_source and action == "cancelar":
                _request_project_widget_reset()
                st.rerun()
            delete_recording = action == "eliminar"
        if change_source:
            defaults = None
            if selected != "human_recording":
                speaker = project.speaker(utterance.speaker_id)
                config = effective_speaker_tts_config(project, speaker, provider_id=selected)
                if not config.voice_id:
                    defaults = _default_provider_config(project, diagnostics, selected)
            directory = _ensure_saved(store)
            set_utterance_audio_source(
                project,
                directory,
                utterance.utterance_id,
                selected,
                delete_preserved_recording=delete_recording,
                tts_defaults=defaults,
            )
            store.save(project, directory, sync_directory_name=False)
            _reset_artifacts()
            _request_project_widget_reset()
            st.rerun()

    if current == "kitten":
        detail = _provider_diagnostics(diagnostics).get("kitten")
        if detail is None or (
            not detail.status.available and detail.status.state != ProviderState.BUSY
        ):
            st.warning(KITTEN_UNAVAILABLE_MESSAGE)
    if current == "human_recording":
        st.info(
            "Esta intervención utiliza una grabación humana; la generación TTS está desactivada."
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
        color = speaker.visual_color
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
            if utterance.playback_seconds is not None:
                st.caption(f"Duración · {utterance.playback_seconds:.2f} s")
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
            provenance = utterance.synthesis_provenance
            if (
                lifecycle is UtteranceLifecycle.READY
                and provenance
                and provenance.provider_id == "kitten"
            ):
                raw = (
                    directory / "audio" / "raw" / audio.name
                    if directory is not None and audio is not None
                    else None
                )
                native_rate = (
                    f"{probe_audio(raw).sample_rate / 1000:g} kHz"
                    if raw is not None and raw.is_file()
                    else "no conservado"
                )
                st.caption(
                    "Motor: KittenTTS · "
                    f"Modelo: {(provenance.model_id or '').rsplit('/', 1)[-1]} · "
                    f"Voz: {provenance.voice_id or 'sin dato'} · "
                    f"Duración: {utterance.playback_seconds or 0:.3f} s · "
                    f"Audio original: {native_rate} · "
                    f"WAV para maestro: {provenance.sample_rate / 1000:g} kHz · "
                    "Estado: listo"
                )
            actions = st.columns([1.25, 1, 1, 0.5, 0.5, 0.9, 0.9])
            generate_label = (
                "Regenerar audio"
                if lifecycle is UtteranceLifecycle.READY
                else "Regenerar audio"
                if lifecycle
                in {
                    UtteranceLifecycle.DIRTY,
                    UtteranceLifecycle.ERROR,
                    UtteranceLifecycle.MISSING,
                }
                else "Generar audio"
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
            if utterance_capabilities.can_play and audio:
                with st.expander("Escuchar"):
                    st.audio(str(audio), format="audio/wav")
                    if utterance.status == "ready":
                        digest = _audio_version(audio)
                        if utterance.approved_audio_sha256 == digest:
                            st.caption("WAV aprobado")
                        elif st.button(
                            "Aprobar WAV", key=f"approve-audio-{utterance.utterance_id}"
                        ):
                            utterance.approved_audio_sha256 = digest
                            _ensure_saved(store)
                            st.rerun()
            _render_utterance_video(
                project,
                utterance,
                store,
                _valid_ready_audio(directory, utterance) if utterance.status == "ready" else None,
                disabled=not utterance_capabilities.can_edit,
                ffmpeg_available=bool(diagnostics["ffmpeg"]),
            )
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
        execution_mode=("cpu" if st.session_state.get("qwen_cpu_emergency_confirmed") else "cuda"),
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
            item for item in previous_result.items if item.status is BatchSynthesisStatus.FAILED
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
        selected = [item for item in project.utterances if item.utterance_id in utterance_ids]
        return all(
            True
            if item.audio_source_kind == "human_recording"
            else capabilities.provider_available(effective_tts_config(project, item).provider)
            for item in selected
        )

    controls = st.columns(4)
    if controls[0].button(
        "Generar pendientes",
        type="primary",
        disabled=(summary.pending == 0 or capabilities.has_active_synthesis),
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
    include_video_assets = st.checkbox(
        "Incluir videos de fondo en el próximo ZIP (puede aumentar mucho su tamaño)",
        key="video-zip-include-assets",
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
                include_video_assets=include_video_assets,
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


def _video_contrast(first: str, second: str) -> float:
    def luminance(color: str) -> float:
        channels = [int(color[pos : pos + 2], 16) / 255 for pos in (1, 3, 5)]
        linear = [
            value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
            for value in channels
        ]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    a, b = sorted((luminance(first), luminance(second)), reverse=True)
    return (a + 0.05) / (b + 0.05)


@st.cache_data(show_spinner=False, max_entries=32)
def _cached_style_preview(options: WaveOptions, background: str) -> bytes:
    return synthetic_preview_gif(options, background)


def _text_layout_controls(layout: TextOverlaySettings, key: str) -> TextOverlaySettings:
    columns = st.columns(4)
    return TextOverlaySettings(
        x_percent=columns[0].slider(
            "Posición horizontal (%)", 0, 100, layout.x_percent, key=f"{key}-x"
        ),
        y_percent=columns[1].slider(
            "Posición vertical (%)", 0, 100, layout.y_percent, key=f"{key}-y"
        ),
        size_percent=columns[2].slider(
            "Tamaño (%)", 50, 200, layout.size_percent, key=f"{key}-size"
        ),
        opacity_percent=columns[3].slider(
            "Opacidad (%)", 0, 100, layout.opacity_percent, key=f"{key}-opacity"
        ),
    )


def _render_dialogue_alpha_preview(project: DialogueProject, *, enabled: bool) -> None:
    directory = Path(st.session_state.project_dir) if st.session_state.project_dir else None
    candidates = {
        item.utterance_id: (item, audio)
        for item in project.utterances
        if (audio := _valid_ready_audio(directory, item)) is not None
    }
    if not candidates:
        st.caption("Genera o importa un WAV para probar el fondo transparente.")
        return
    with st.expander("Vista previa del fondo transparente"):
        selected = st.selectbox(
            "Intervención para previsualizar",
            list(candidates),
            format_func=lambda key: (
                f"{candidates[key][0].order:02d} · "
                f"{project.speaker(candidates[key][0].speaker_id).name}"
            ),
            key="video-preview-alpha-utterance",
        )
        item, audio = candidates[selected]
        signature = (
            selected, _audio_version(audio), visual_version(project, item, transparent=True)
        )
        if st.button(
            "Previsualizar transparencia", key="video-preview-alpha", disabled=not enabled
        ):
            try:
                assert directory is not None
                clip = render_utterance_preview(project, directory, selected, transparent=True)
                st.session_state.video_preview = (signature, clip)
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"No se pudo preparar la vista previa: {exc}")
        preview = st.session_state.video_preview
        if preview and preview[0] == signature:
            _transparent_preview(preview[1], "video-dialogue-preview-alpha", loop=True)


def _render_video_section(
    project: DialogueProject, store: ProjectStore, diagnostics: dict[str, object]
) -> None:
    st.markdown("## Video del diálogo")
    st.caption("Genera un MP4 o una superposición WebM a partir del WAV maestro.")
    settings = project.video_settings
    before = vars(settings).copy()
    settings.aspect = st.selectbox(
        "Relación de aspecto",
        ["16:9", "9:16"],
        index=["16:9", "9:16"].index(settings.aspect),
        key="video-aspect",
    )
    resolutions = (
        [(1920, 1080), (1280, 720), (640, 360)]
        if settings.aspect == "16:9"
        else [(1080, 1920), (720, 1280), (360, 640)]
    )
    current_resolution = (settings.width, settings.height)
    resolution = st.selectbox(
        "Resolución",
        resolutions,
        index=resolutions.index(current_resolution) if current_resolution in resolutions else 0,
        format_func=lambda item: f"{item[0]} × {item[1]}",
        key=f"video-resolution-{settings.aspect}",
    )
    settings.width, settings.height = resolution
    settings.fps = st.selectbox(
        "Fotogramas por segundo",
        [24, 25, 30, 60],
        index=[24, 25, 30, 60].index(settings.fps),
        key="video-fps",
    )
    background_type = st.selectbox(
        "Tipo de fondo",
        list(BACKGROUND_TYPES),
        index=list(BACKGROUND_TYPES).index(settings.effective_background_type),
        format_func=BACKGROUND_TYPES.__getitem__,
        key="video-background-type",
    )
    if background_type != settings.effective_background_type:
        settings.background_type = background_type
        settings.show_background_video = background_type == "custom"
    settings.background_color = st.color_picker(
        "Color de fondo del MP4" if background_type == "transparent" else "Color de fondo",
        settings.background_color,
        key="video-background-color",
    ).upper()
    cols = st.columns(3)
    settings.show_wave = cols[0].checkbox(
        "Mostrar onda animada", settings.show_wave, key="video-show-wave"
    )
    settings.show_names = cols[1].checkbox(
        "Mostrar nombres", settings.show_names, key="video-show-names"
    )
    settings.show_subtitles = cols[2].checkbox(
        "Mostrar subtítulos", settings.show_subtitles, key="video-show-subtitles"
    )
    show_names = settings.show_names or any(item.video_show_name for item in project.utterances)
    show_subtitles = settings.show_subtitles or any(
        item.video_show_subtitle for item in project.utterances
    )
    if show_names:
        with st.expander("Posición, tamaño y opacidad del nombre"):
            settings.name_layout = _text_layout_controls(settings.name_layout, "video-name")
    if show_subtitles:
        with st.expander("Posición, tamaño y opacidad de los subtítulos"):
            settings.subtitle_layout = _text_layout_controls(
                settings.subtitle_layout, "video-subtitle"
            )
    if (show_names or show_subtitles) and background_type == "transparent":
        settings.transparent_text_boxes = st.checkbox(
            "Añadir una caja oscura detrás del texto en el WebM",
            value=settings.transparent_text_boxes,
            key="video-transparent-text-boxes",
        )
    if settings.show_wave or show_names or show_subtitles:
        settings.use_speaker_colors = st.checkbox(
            "Usar color de cada hablante",
            settings.use_speaker_colors,
            key="video-use-speaker-colors",
        )
        settings.wave_color = st.color_picker(
            "Color general de los elementos",
            settings.wave_color,
            key="video-wave-color",
            disabled=settings.use_speaker_colors,
        ).upper()
    if settings.show_wave:
        settings.wave_style = st.selectbox(
            "Estilo de visualización del audio",
            list(WAVE_STYLES),
            index=list(WAVE_STYLES).index(settings.wave_style),
            format_func=lambda value: WAVE_STYLE_LABELS[value],
            key="video-wave-style",
        )
        sliders = st.columns(4)
        settings.wave_width_percent = sliders[0].slider(
            "Ancho de onda (%)", 20, 100, settings.wave_width_percent, key="video-wave-width"
        )
        settings.wave_height_percent = sliders[1].slider(
            "Alto de onda (%)", 8, 50, settings.wave_height_percent, key="video-wave-height"
        )
        settings.wave_y_percent = sliders[2].slider(
            "Posición vertical (%)", 0, 100, settings.wave_y_percent, key="video-wave-y"
        )
        settings.wave_x_percent = sliders[3].slider(
            "Posición horizontal (%)", 0, 100, settings.wave_x_percent, key="video-wave-x"
        )
        visual = st.columns(3)
        settings.wave_opacity = visual[0].slider(
            "Opacidad (%)", 20, 100, settings.wave_opacity, key="video-wave-opacity"
        )
        settings.wave_amplitude_percent = visual[1].slider(
            "Altura máxima de amplitud (%)",
            10,
            100,
            settings.wave_amplitude_percent,
            key="video-wave-amplitude",
        )
        settings.wave_amplitude_scale = visual[2].selectbox(
            "Escala de amplitud",
            ["lin", "sqrt", "cbrt", "log"],
            index=["lin", "sqrt", "cbrt", "log"].index(settings.wave_amplitude_scale),
            format_func=lambda value: {
                "lin": "Lineal",
                "sqrt": "Raíz cuadrada",
                "cbrt": "Raíz cúbica",
                "log": "Logarítmica",
            }[value],
            key="video-wave-scale",
        )
        if settings.wave_style == "point":
            settings.wave_point_size = st.slider(
                "Tamaño de puntos (px)",
                1,
                8,
                settings.wave_point_size,
                key="video-point-size",
            )
        elif settings.wave_style in {"line", "p2p", "cline", "continuous"}:
            settings.wave_line_width = st.slider(
                "Grosor de línea (px)",
                1,
                6,
                settings.wave_line_width,
                key="video-line-width",
            )
        elif settings.wave_style in {"bars", "bars_symmetric"}:
            bars = st.columns(2)
            settings.wave_bar_width = bars[0].slider(
                "Anchura de barras (px)",
                2,
                30,
                settings.wave_bar_width,
                key="video-bar-width",
            )
            settings.wave_bar_gap = bars[1].slider(
                "Separación entre barras (px)",
                0,
                30,
                settings.wave_bar_gap,
                key="video-bar-gap",
            )
        preview_color = (
            project.speakers[0].visual_color if settings.use_speaker_colors else settings.wave_color
        )
        options = WaveOptions.from_settings(settings, preview_color)
        preview_panel = st.expander(
            "Comparar los siete estilos · señal sintética local",
            key="video-style-comparison",
            on_change="rerun",
        )
        if preview_panel.open:
            with preview_panel:
                st.caption(
                    "Estas muestras usan la misma señal sintética para comparar los estilos."
                )
                for style in WAVE_STYLES:
                    sample = replace(options, style=style)
                    st.image(
                        _cached_style_preview(sample, settings.background_color),
                        caption=WAVE_STYLE_LABELS[style],
                        width=480,
                    )
    if background_type == "custom":
        policies = st.columns(2)
        settings.video_fit = policies[0].selectbox(
            "Ajuste del video",
            ["contain", "cover"],
            index=["contain", "cover"].index(settings.video_fit),
            format_func=lambda value: (
                "Ajustar sin deformar" if value == "contain" else "Rellenar y recortar"
            ),
            key="video-fit",
        )
        settings.short_video = policies[1].selectbox(
            "Si el video es corto",
            ["loop", "hold"],
            index=["loop", "hold"].index(settings.short_video),
            format_func=lambda value: "Repetir" if value == "loop" else "Mantener último fotograma",
            key="video-short-policy",
        )
    settings.include_webm_audio = st.checkbox(
        "Incluir audio en el WebM", settings.include_webm_audio, key="video-webm-include-audio"
    )
    if vars(settings) != before:
        _invalidate_visual_exports(project)
        st.rerun()
    colors = [speaker.visual_color.upper() for speaker in project.speakers]
    if len(colors) != len(set(colors)):
        st.info("Dos hablantes comparten color; el MP4 se puede generar igualmente.")
    available = bool(diagnostics["ffmpeg"])
    blocked = GLOBAL_SYNTHESIS_COORDINATOR.active is not None
    if background_type == "transparent":
        _render_dialogue_alpha_preview(project, enabled=available and not blocked)
    else:
        for speaker in project.speakers:
            background = speaker.video_background_color or settings.background_color
            if _video_contrast(speaker.visual_color, background) < 3:
                st.warning(
                    f"El color de {speaker.name} tiene poco contraste sobre el fondo elegido."
                )
    master = Path(st.session_state.master_wav) if st.session_state.master_wav else None
    ready = bool(master and master.is_file() and diagnostics["ffmpeg"])
    webm_ready = ready
    if not settings.include_webm_audio:
        directory = Path(st.session_state.project_dir) if st.session_state.project_dir else None
        webm_ready = available and bool(project.utterances) and all(
            _valid_ready_audio(directory, item) is not None for item in project.utterances
        )
    if not available:
        st.caption("FFmpeg y FFprobe son necesarios para exportar el video.")
    elif not ready:
        st.caption("Usa «Construir diálogo» para preparar el WAV maestro de los videos con audio.")
    actions = st.columns(2)
    for column, transparent, label, button, suffix, state_key in (
        (actions[0], False, "MP4", "Generar video del diálogo", "", "video_mp4"),
        (actions[1], True, "WebM", "Generar WebM transparente del diálogo", "-webm", "video_webm"),
    ):
        can_export = webm_ready if transparent else ready
        if not column.button(
            button, key=f"video-build{suffix}", disabled=not can_export or blocked
        ):
            continue
        progress_bar = st.progress(0, text="Preparando video local")
        try:
            directory = _ensure_saved(store)
            destination = build_dialogue_video(
                project,
                directory,
                master,
                transparent=transparent,
                include_audio=not transparent or settings.include_webm_audio,
                progress=lambda done, total, message, bar=progress_bar: bar.progress(
                    done / total, text=message
                ),
            )
            st.session_state[state_key] = str(destination)
            st.success(f"{label} local validado")
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(f"No se pudo construir el video: {exc}")
        finally:
            progress_bar.empty()
    video = Path(st.session_state.video_mp4) if st.session_state.video_mp4 else None
    if video and video.is_file():
        st.video(str(video))
        _video_download(video, "Descargar MP4", "video-download")
    overlay = Path(st.session_state.video_webm) if st.session_state.video_webm else None
    if overlay and overlay.is_file():
        _transparent_preview(str(overlay), "video-dialogue-export-alpha")
        _video_download(overlay, "Descargar WebM transparente para OBS", "video-download-webm")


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
    st.markdown("## Voice Lab")
    if st.toggle("Abrir Voice Lab", key="lab-open"):
        try:
            from .voice_lab.ui import render_lab
        except ImportError as exc:
            st.info(f"Instala el extra de Voice Lab con make voice-lab-install. {exc}")
        else:
            def save_lab_change():
                _ensure_saved(store)
                _reset_artifacts()
                st.rerun()

            with st.container(border=True):
                render_lab(paths, project, project_dir, capabilities, save_lab_change)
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
    _render_speakers(project, paths, store, diagnostics, capabilities)
    _render_qwen_gallery(project, paths, diagnostics, capabilities)
    st.divider()
    _render_utterances(project, store, paths, diagnostics, capabilities)
    st.divider()
    _render_global_actions(project, store, paths, diagnostics)
    st.divider()
    _render_video_section(project, store, diagnostics)
