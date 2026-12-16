"""Application-level dialogue editing operations."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

from .audio import (
    AudioInfo,
    concatenate_waves,
    normalize_audio,
    pause_sample_count,
    probe_audio,
    probe_wave,
    sha256_file,
)
from .audio_cache import CacheEntry, TTSCache
from .dialogue_script import DialogueSpeakerMapping, ParsedDialogueScript
from .human_recordings import delete_human_recording
from .lifecycle import UtteranceLifecycle, derive_utterance_lifecycle
from .models import (
    RECOVERABLE_SYNTHESIS_MESSAGE,
    DialogueProject,
    LastSynthesisAttempt,
    SpeakerProfile,
    SpeakerTTSConfig,
    SynthesisProvenance,
    Utterance,
    UtteranceTTSOverride,
    effective_speaker_tts_config,
    effective_tts_config,
    utc_now,
)
from .paths import safe_write_path
from .pronunciation import (
    PronunciationEngine,
    PronunciationProfile,
    PronunciationResult,
    PronunciationRule,
    PronunciationWarning,
)
from .pronunciation.import_export import record_rule_usage
from .qwen_client import synthesize_qwen_text
from .speechnote import synthesize_text
from .synthesis import SynthesisBusyError
from .synthesis_identity import SynthesisIdentity, identity_for_provider
from .tts import (
    ProviderCapabilities,
    ProviderErrorCode,
    ProviderRegistry,
    ProviderSynthesisError,
    SamplingOptions,
    SynthesisRequest,
    TTSProvider,
    create_provider_registry,
)
from .voice_profiles import VoiceBinding, VoiceProfile
from .voice_resolver import (
    ExplicitVoiceResolver,
    VoiceResolution,
    VoiceResolutionContext,
    VoiceResolutionSource,
    VoiceResolutionStatus,
    VoiceResolver,
    validate_voice_binding,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenerationPaths:
    raw: Path
    normalized: Path


@dataclass(frozen=True)
class EffectiveSynthesisPlan:
    provider: TTSProvider
    request: SynthesisRequest
    identity: SynthesisIdentity
    pronunciation: PronunciationResult
    voice_resolution: VoiceResolution


@dataclass(frozen=True)
class DialogueImportResult:
    utterance_ids: tuple[str, ...]
    created_speaker_ids: tuple[str, ...]
    character_speaker_ids: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class PendingSynthesisSummary:
    """Lifecycle counts used to select an automatic pending-synthesis batch."""

    draft: int = 0
    dirty: int = 0
    ready: int = 0
    human: int = 0
    error: int = 0
    missing: int = 0

    @property
    def pending(self) -> int:
        return self.draft + self.dirty


class BatchSynthesisStatus(str, Enum):
    GENERATED = "generated"
    CACHE_HIT = "cache_hit"
    CURRENT_REUSE = "current_reuse"
    FAILED = "failed"


@dataclass(frozen=True)
class BatchSynthesisProgress:
    """One small, UI-agnostic progress event from a sequential batch."""

    index: int
    total: int
    utterance_id: str
    speaker_id: str
    speaker_name: str
    status: BatchSynthesisStatus | None
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class BatchSynthesisItem:
    utterance_id: str
    speaker_id: str
    order: int
    initial_lifecycle: UtteranceLifecycle
    status: BatchSynthesisStatus
    provider_id: str | None = None
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class BatchSynthesisResult:
    """Structured outcome of one explicit Generate pending invocation."""

    lifecycle: PendingSynthesisSummary
    processed: int
    generated: int
    cache_hits: int
    current_reuses: int
    failed: int
    items: tuple[BatchSynthesisItem, ...]

    @property
    def skipped(self) -> int:
        return (
            self.lifecycle.ready
            + self.lifecycle.human
            + self.lifecycle.error
            + self.lifecycle.missing
        )


class VoiceResolutionError(ValueError):
    """The selected profile or binding cannot produce an executable request."""


def _legacy_voice_binding(
    config: SpeakerTTSConfig,
    capabilities: ProviderCapabilities,
) -> VoiceBinding:
    selection_id = config.voice_id.strip() or None
    return VoiceBinding(
        provider_id=config.provider,
        model_id=(config.model_id or selection_id) if capabilities.model_selection else None,
        voice_id=selection_id if capabilities.voice_selection else None,
        language=config.language if capabilities.language_selection else None,
        speed=config.speed if capabilities.speed_control else None,
        instruction_text=(config.instruction_text if capabilities.instruct_control else None),
        sampling=_sampling_options(config.generation_options),
    )


def _apply_tts_override_to_binding(
    binding: VoiceBinding,
    override: UtteranceTTSOverride | None,
    registry: ProviderRegistry,
) -> VoiceBinding:
    if override is None:
        return binding
    provider_id = override.provider or binding.provider_id
    selection = override.model_id or binding.model_id or override.voice_id or binding.voice_id
    capabilities = registry.get(provider_id).get_capabilities(selection)
    sampling_values = binding.sampling.to_dict() if binding.sampling is not None else {}
    sampling_values.update(override.generation_options)
    return VoiceBinding(
        provider_id=provider_id,
        model_id=(
            override.model_id
            or (override.voice_id if not capabilities.voice_selection else None)
            or binding.model_id
            or selection
        )
        if capabilities.model_selection
        else None,
        voice_id=(override.voice_id or binding.voice_id or selection)
        if capabilities.voice_selection
        else None,
        language=(
            override.language or binding.language if capabilities.language_selection else None
        ),
        speed=(override.speed if override.speed is not None else binding.speed)
        if capabilities.speed_control
        else None,
        pitch=binding.pitch,
        emotion=binding.emotion,
        instruction_text=(
            (
                override.instruction_text
                if override.instruction_text is not None
                else binding.instruction_text
            )
            if capabilities.instruct_control
            else None
        ),
        sampling=_sampling_options(sampling_values),
    )


def resolve_effective_voice_binding(
    project: DialogueProject,
    utterance: Utterance,
    registry: ProviderRegistry,
    *,
    resolver: VoiceResolver | None = None,
    capabilities_override: ProviderCapabilities | None = None,
) -> VoiceResolution:
    """Resolve profile/direct precedence, then apply the existing utterance override."""

    speaker = project.speaker(utterance.speaker_id)
    if speaker.voice_profile_id is None:
        config = speaker.tts_config
        provider = registry.get(config.provider)
        capabilities = capabilities_override or provider.get_capabilities()
        binding = _legacy_voice_binding(config, capabilities)
        resolution = VoiceResolution(
            VoiceResolutionStatus.RESOLVED,
            "",
            binding,
            VoiceResolutionSource.LEGACY_CONFIGURATION,
        )
    else:
        profile = project.voice_profile(speaker.voice_profile_id)
        strategy = resolver or ExplicitVoiceResolver()
        resolution = strategy.resolve(
            profile,
            registry,
            VoiceResolutionContext(
                require_provider_available=False,
                validate_catalogs=False,
            ),
        )
        if not resolution.ok or resolution.binding is None:
            raise VoiceResolutionError(resolution.message or "No se pudo resolver el perfil de voz")
        binding = resolution.binding
    override = utterance.tts_override
    if override is not None and override.provider and override.provider != binding.provider_id:
        config = effective_speaker_tts_config(project, speaker, provider_id=override.provider)
        provider = registry.get(config.provider)
        capabilities = capabilities_override or provider.get_capabilities(
            config.model_id or config.voice_id or None
        )
        binding = _legacy_voice_binding(config, capabilities)
    binding = _apply_tts_override_to_binding(binding, override, registry)
    validation = validate_voice_binding(binding, registry, validate_catalogs=False)
    if not validation.ok:
        raise VoiceResolutionError("; ".join(validation.errors))
    return replace(resolution, binding=binding)


@dataclass(frozen=True)
class DialogueAudioIssue:
    """One intervention whose selected final audio cannot enter the master timeline."""

    intervention_number: int
    reason: str


@dataclass(frozen=True)
class ResolvedDialogueAudio:
    """The exact normalized WAV selected for one intervention in the final dialogue."""

    utterance: Utterance
    path: Path
    frame_count: int
    sample_rate: int


@dataclass(frozen=True)
class TimedDialogueAudio:
    segment: ResolvedDialogueAudio
    start_sample: int
    end_sample: int


def time_dialogue_audio(
    segments: tuple[ResolvedDialogueAudio, ...],
    pause_ms: int,
) -> tuple[TimedDialogueAudio, ...]:
    """Place the selected segments on the same sample clock as the master WAV."""
    rates = {segment.sample_rate for segment in segments}
    if len(rates) != 1:
        raise ValueError("Todos los segmentos del diálogo deben usar la misma frecuencia")
    rate = rates.pop()
    cursor = 0
    timeline: list[TimedDialogueAudio] = []
    for segment in segments:
        end = cursor + segment.frame_count
        timeline.append(TimedDialogueAudio(segment, cursor, end))
        cursor = end + pause_sample_count(rate, segment.utterance.gap_ms(pause_ms))
    return tuple(timeline)


class DialogueAudioUnavailableError(ValueError):
    """Raised when a complete final-audio timeline cannot be resolved."""

    def __init__(self, issues: tuple[DialogueAudioIssue, ...]) -> None:
        self.issues = issues
        numbers = ", ".join(str(item.intervention_number) for item in issues)
        super().__init__(f"Falta audio utilizable en las intervenciones: {numbers}")


_UNSET = object()


class PronunciationTransformationError(RuntimeError):
    """A recoverable preprocessing failure requiring an explicit written-text fallback."""


def update_utterance(
    project: DialogueProject,
    utterance_id: str,
    *,
    text: str | None = None,
    speaker_id: str | None = None,
) -> None:
    utterance = next(item for item in project.utterances if item.utterance_id == utterance_id)
    changed = False
    if text is not None and text != utterance.text:
        utterance.text = text
        changed = True
    if speaker_id is not None and speaker_id != utterance.speaker_id:
        project.speaker(speaker_id)
        utterance.speaker_id = speaker_id
        if utterance.audio_source_kind != "human_recording":
            utterance.audio_source_kind = effective_tts_config(project, utterance).provider
        changed = True
    if changed:
        utterance.mark_stale()
        project.touch()


def update_speaker_voice(
    project: DialogueProject, speaker_id: str, model_id: str, model_label: str
) -> None:
    speaker = project.speaker(speaker_id)
    if speaker.model_id == model_id and speaker.model_label == model_label:
        return
    speaker.model_id = model_id
    speaker.model_label = model_label
    speaker.tts = SpeakerTTSConfig(
        provider="speechnote",
        voice_id=model_id,
        voice_label=model_label,
        language="auto",
    )
    for utterance in project.utterances:
        if utterance.speaker_id == speaker_id and speaker.voice_profile_id is None:
            utterance.mark_stale()
            if utterance.audio_source_kind != "human_recording":
                utterance.audio_source_kind = effective_tts_config(project, utterance).provider
    project.touch()


def update_speaker_tts(
    project: DialogueProject,
    speaker_id: str,
    config: SpeakerTTSConfig,
) -> None:
    config.validate()
    speaker = project.speaker(speaker_id)
    if speaker.tts_config == config:
        return
    speaker.tts = deepcopy(config)
    # Keep legacy fields useful to older readers without treating them as provider state.
    speaker.model_id = config.model_id or config.voice_id
    speaker.model_label = config.voice_label
    for utterance in project.utterances:
        if utterance.speaker_id == speaker_id and speaker.voice_profile_id is None:
            utterance.mark_stale()
            if utterance.audio_source_kind != "human_recording":
                utterance.audio_source_kind = effective_tts_config(project, utterance).provider
    project.touch()


def update_speaker_name(project: DialogueProject, speaker_id: str, name: str) -> None:
    clean = name.strip()
    if not clean:
        raise ValueError("Cada hablante necesita un nombre")
    speaker = project.speaker(speaker_id)
    if speaker.name == clean:
        return
    speaker.name = clean
    project.touch()


def add_voice_profile(project: DialogueProject, profile: VoiceProfile) -> VoiceProfile:
    profile.validate()
    if any(item.profile_id == profile.profile_id for item in project.voice_profiles):
        raise ValueError("Ya existe un perfil de voz con ese profile_id")
    project.voice_profiles.append(profile)
    project.touch()
    return profile


def update_voice_profile(
    project: DialogueProject,
    profile_id: str,
    replacement: VoiceProfile,
) -> None:
    if replacement.profile_id != profile_id:
        raise ValueError("No se puede cambiar el profile_id al editar")
    replacement.validate()
    index = next(
        (
            index
            for index, profile in enumerate(project.voice_profiles)
            if profile.profile_id == profile_id
        ),
        None,
    )
    if index is None:
        raise ValueError("No se encontró el perfil de voz")
    previous = project.voice_profiles[index]
    if previous == replacement:
        return
    project.voice_profiles[index] = replacement
    if _binding_effect_signature(previous.binding) != _binding_effect_signature(
        replacement.binding
    ):
        provider_id = replacement.binding.provider_id if replacement.binding else None
        assigned_speakers = {
            speaker.speaker_id
            for speaker in project.speakers
            if speaker.voice_profile_id == profile_id
        }
        for utterance in project.utterances:
            if utterance.speaker_id in assigned_speakers:
                utterance.mark_stale()
                if provider_id and utterance.audio_source_kind != "human_recording":
                    utterance.audio_source_kind = effective_tts_config(project, utterance).provider
    project.touch()


def _binding_effect_signature(binding: VoiceBinding | None) -> tuple[object, ...]:
    if binding is None:
        return (None,)
    return (
        binding.provider_id,
        binding.model_id,
        binding.voice_id,
        binding.language,
        binding.speed,
        binding.pitch,
        binding.emotion,
        binding.instruction_text,
        tuple(sorted(binding.sampling.to_dict().items())) if binding.sampling else (),
    )


def duplicate_voice_profile(
    project: DialogueProject,
    profile_id: str,
) -> VoiceProfile:
    source = project.voice_profile(profile_id)
    duplicate = VoiceProfile.create(
        f"{source.name} copia",
        description=source.description,
        locale=source.locale,
        traits=source.traits,
        tags=source.tags,
        preferred_provider_ids=source.preferred_provider_ids,
        binding=source.binding,
    )
    return add_voice_profile(project, replace(duplicate, lab=source.lab))


def remove_voice_profile(project: DialogueProject, profile_id: str) -> None:
    if any(speaker.voice_profile_id == profile_id for speaker in project.speakers):
        raise ValueError("Desasigna el perfil de todos los hablantes antes de eliminarlo")
    profile = project.voice_profile(profile_id)
    project.voice_profiles.remove(profile)
    project.touch()


def _speaker_binding_signature(
    project: DialogueProject,
    speaker: SpeakerProfile,
) -> tuple[object, ...]:
    if speaker.voice_profile_id is None:
        config = speaker.tts_config
        # Speech Note's single selector occupies model_id in the provider contract.
        selection = ((config.voice_id, None) if config.provider == "speechnote"
                     else (config.model_id, config.voice_id))
        return (
            config.provider,
            selection,
            "auto" if config.provider == "speechnote" else config.language,
            tuple(sorted(config.generation_options.items())),
            config.instruction_text,
            config.speed,
            None,
            None,
        )
    binding = project.voice_profile(speaker.voice_profile_id).binding
    if binding is None:
        return ("unresolved", speaker.voice_profile_id)
    return (
        binding.provider_id,
        (binding.model_id, binding.voice_id),
        binding.language or "auto",
        tuple(sorted(binding.sampling.to_dict().items())) if binding.sampling else (),
        binding.instruction_text,
        binding.speed,
        binding.pitch,
        binding.emotion,
    )


def assign_speaker_voice_profile(
    project: DialogueProject,
    speaker_id: str,
    profile_id: str | None,
) -> None:
    speaker = project.speaker(speaker_id)
    if profile_id is not None:
        project.voice_profile(profile_id)
    before = _speaker_binding_signature(project, speaker)
    if speaker.voice_profile_id == profile_id:
        return
    speaker.voice_profile_id = profile_id
    after = _speaker_binding_signature(project, speaker)
    if before != after:
        binding = project.voice_profile(profile_id).binding if profile_id is not None else None
        provider_id = binding.provider_id if binding is not None else speaker.tts_config.provider
        for utterance in project.utterances:
            if utterance.speaker_id == speaker_id:
                utterance.mark_stale()
                if utterance.audio_source_kind != "human_recording":
                    override = utterance.tts_override
                    utterance.audio_source_kind = (
                        override.provider if override and override.provider else provider_id
                    )
    project.touch()


def update_utterance_tts_override(
    project: DialogueProject,
    utterance_id: str,
    override: UtteranceTTSOverride | None,
) -> None:
    if override is not None:
        override.validate()
        if override.is_empty:
            override = None
    utterance = next(item for item in project.utterances if item.utterance_id == utterance_id)
    if utterance.tts_override == override:
        return
    utterance.tts_override = deepcopy(override)
    utterance.mark_stale()
    if utterance.audio_source_kind != "human_recording":
        utterance.audio_source_kind = effective_tts_config(project, utterance).provider
    project.touch()


def effective_pronunciation_result(
    project: DialogueProject,
    utterance: Utterance,
    *,
    global_rules: list[PronunciationRule] | tuple[PronunciationRule, ...] = (),
    engine: PronunciationEngine | None = None,
) -> PronunciationResult:
    profile = project.pronunciation_profile
    if not utterance.use_pronunciation_engine:
        profile = replace(profile, enabled=False)
    processor = engine or PronunciationEngine()
    return processor.transform(
        utterance.text,
        profile=profile,
        rules=[*global_rules, *project.pronunciation_rules, *utterance.utterance_rules],
        manual_override=utterance.manual_spoken_text_override,
    )


def persist_pronunciation_result(
    utterance: Utterance,
    result: PronunciationResult,
) -> None:
    utterance.spoken_text = result.spoken_text
    utterance.written_text_hash = result.source_hash
    utterance.spoken_text_hash = hashlib.sha256(result.spoken_text.encode("utf-8")).hexdigest()
    utterance.pronunciation_rules_hash = result.rules_hash
    utterance.pronunciation_engine_version = result.engine_version
    utterance.applied_pronunciation_rule_ids = [item.rule_id for item in result.applied_rules]
    utterance.pronunciation_warnings = [asdict(item) for item in result.warnings]


def _pronunciation_effect_signature(result: PronunciationResult) -> tuple[object, ...]:
    return (
        result.spoken_text,
        tuple(item.rule_id for item in result.applied_rules),
        tuple((item.code, item.fragment) for item in result.warnings),
        result.unsupported_fragments,
    )


def update_project_pronunciation_rules(
    project: DialogueProject,
    rules: list[PronunciationRule],
    *,
    global_rules: list[PronunciationRule] | tuple[PronunciationRule, ...] = (),
) -> list[str]:
    for rule in rules:
        rule.validate()
        if rule.scope != "project":
            raise ValueError("Las reglas del proyecto necesitan alcance project")
    before = {
        utterance.utterance_id: _pronunciation_effect_signature(
            effective_pronunciation_result(project, utterance, global_rules=global_rules)
        )
        for utterance in project.utterances
    }
    project.pronunciation_rules = deepcopy(rules)
    affected: list[str] = []
    for utterance in project.utterances:
        after = _pronunciation_effect_signature(
            effective_pronunciation_result(project, utterance, global_rules=global_rules)
        )
        if before[utterance.utterance_id] != after:
            utterance.mark_stale()
            affected.append(utterance.utterance_id)
    project.touch()
    return affected


def mark_global_pronunciation_change(
    project: DialogueProject,
    *,
    old_rules: list[PronunciationRule] | tuple[PronunciationRule, ...],
    new_rules: list[PronunciationRule] | tuple[PronunciationRule, ...],
) -> list[str]:
    affected: list[str] = []
    for utterance in project.utterances:
        before = effective_pronunciation_result(project, utterance, global_rules=old_rules)
        after = effective_pronunciation_result(project, utterance, global_rules=new_rules)
        if _pronunciation_effect_signature(before) != _pronunciation_effect_signature(after):
            utterance.mark_stale()
            affected.append(utterance.utterance_id)
    if affected:
        project.touch()
    return affected


def update_pronunciation_profile(
    project: DialogueProject,
    profile: PronunciationProfile,
) -> None:
    profile.validate()
    if project.pronunciation_profile == profile:
        return
    project.pronunciation_profile = profile
    for utterance in project.utterances:
        utterance.mark_stale()
    project.touch()


def update_utterance_pronunciation(
    project: DialogueProject,
    utterance_id: str,
    *,
    enabled: bool | None = None,
    manual_override: str | None | object = _UNSET,
    rules: list[PronunciationRule] | None = None,
    global_rules: list[PronunciationRule] | tuple[PronunciationRule, ...] = (),
) -> None:
    utterance = next(item for item in project.utterances if item.utterance_id == utterance_id)
    before = _pronunciation_effect_signature(
        effective_pronunciation_result(project, utterance, global_rules=global_rules)
    )
    if enabled is not None:
        utterance.use_pronunciation_engine = enabled
    if manual_override is not _UNSET:
        utterance.manual_spoken_text_override = (
            str(manual_override).strip() if manual_override else None
        )
    if rules is not None:
        for rule in rules:
            rule.validate()
            if rule.scope != "utterance":
                raise ValueError("Las reglas de intervención necesitan alcance utterance")
        utterance.utterance_rules = deepcopy(rules)
    after = _pronunciation_effect_signature(
        effective_pronunciation_result(project, utterance, global_rules=global_rules)
    )
    if before != after:
        utterance.mark_stale()
    project.touch()


def audio_input_fingerprint(
    project: DialogueProject,
    utterance: Utterance,
    *,
    global_rules: list[PronunciationRule] | tuple[PronunciationRule, ...] = (),
    pronunciation_engine: PronunciationEngine | None = None,
    pronunciation_result: PronunciationResult | None = None,
) -> str:
    """Legacy compatibility fingerprint; new synthesis uses ``SynthesisIdentity``."""
    if utterance.audio_source_kind == "human_recording":
        if utterance.human_recording is None:
            raise ValueError("La intervención humana todavía no tiene una grabación")
        return utterance.human_recording.normalized_sha256
    speaker = project.speaker(utterance.speaker_id)
    config = effective_tts_config(project, utterance)
    pronunciation = pronunciation_result or effective_pronunciation_result(
        project,
        utterance,
        global_rules=global_rules,
        engine=pronunciation_engine,
    )
    payload = {
        "written_text": utterance.text,
        "spoken_text": pronunciation.spoken_text,
        "pronunciation_profile": pronunciation.profile.to_dict(),
        "pronunciation_rules_hash": pronunciation.rules_hash,
        "manual_spoken_text_override": utterance.manual_spoken_text_override,
        "speaker_id": speaker.speaker_id,
        "speaker_name": speaker.name,
        "provider": config.provider,
        "voice_id": config.voice_id,
        "language": config.language,
        "instruction_text": config.instruction_text,
        "generation_options": config.generation_options,
    }
    if config.model_id is not None:
        payload["model_id"] = config.model_id
    if config.speed is not None:
        payload["speed"] = config.speed
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def add_speaker(
    project: DialogueProject,
    name: str,
    model_id: str = "",
    model_label: str = "",
    color_key: str = "accent",
    *,
    tts: SpeakerTTSConfig | None = None,
) -> SpeakerProfile:
    speaker = SpeakerProfile.create(name, model_id, model_label, color_key, tts=tts)
    project.speakers.append(speaker)
    project.touch()
    return speaker


def remove_speaker(
    project: DialogueProject, speaker_id: str, *, confirm_in_use: bool = False
) -> None:
    if len(project.speakers) == 1:
        raise ValueError("El proyecto necesita al menos un hablante")
    in_use = any(item.speaker_id == speaker_id for item in project.utterances)
    if in_use and not confirm_in_use:
        raise ValueError("El hablante está en uso; confirma antes de eliminarlo")
    if in_use:
        raise ValueError("Reasigna sus intervenciones antes de eliminar el hablante")
    project.speakers = [item for item in project.speakers if item.speaker_id != speaker_id]
    project.touch()


def _create_default_utterance(
    project: DialogueProject,
    order: int,
    speaker_id: str | None = None,
    text: str = "",
) -> Utterance:
    selected = speaker_id or project.speakers[0].speaker_id
    speaker = project.speaker(selected)
    utterance = Utterance.create(order, selected, text)
    binding = (
        project.voice_profile(speaker.voice_profile_id).binding
        if speaker.voice_profile_id is not None
        else None
    )
    utterance.audio_source_kind = (
        binding.provider_id if binding is not None else speaker.tts_config.provider
    )
    return utterance


def insert_utterance(
    project: DialogueProject,
    position: int,
    speaker_id: str | None = None,
    text: str = "",
) -> Utterance:
    """Insert a default utterance at a zero-based position without recreating its neighbors."""

    if isinstance(position, bool) or not isinstance(position, int):
        raise TypeError("La posición de inserción debe ser un entero")
    if position < 0 or position > len(project.utterances):
        raise ValueError("La posición de inserción está fuera del diálogo")
    utterance = _create_default_utterance(project, position + 1, speaker_id, text)
    project.utterances.insert(position, utterance)
    project.normalize_order()
    return utterance


def insert_utterance_after(
    project: DialogueProject,
    utterance_id: str,
    speaker_id: str | None = None,
    text: str = "",
) -> Utterance:
    """Insert a default utterance immediately after a stable utterance identity."""

    index = next(
        (
            index
            for index, utterance in enumerate(project.utterances)
            if utterance.utterance_id == utterance_id
        ),
        None,
    )
    if index is None:
        raise ValueError("No se encontró la intervención de referencia")
    return insert_utterance(project, index + 1, speaker_id, text)


def add_utterance(
    project: DialogueProject, speaker_id: str | None = None, text: str = ""
) -> Utterance:
    """Append a default utterance to preserve the linear-authoring workflow."""

    return insert_utterance(project, len(project.utterances), speaker_id, text)


def append_dialogue_script(
    project: DialogueProject,
    script: ParsedDialogueScript,
    mapping: DialogueSpeakerMapping,
) -> DialogueImportResult:
    """Atomically append parsed turns after resolving every character to a speaker."""

    assignments = {item.character: item for item in mapping.assignments}
    if len(assignments) != len(mapping.assignments):
        raise ValueError("El mapping contiene personajes duplicados")
    expected = set(script.characters)
    missing = [character for character in script.characters if character not in assignments]
    extra = sorted(set(assignments) - expected)
    if missing:
        raise ValueError("Falta asignar: " + ", ".join(missing))
    if extra:
        raise ValueError("El mapping contiene personajes ajenos al guion: " + ", ".join(extra))

    candidate = deepcopy(project)
    resolved: dict[str, str] = {}
    created_speaker_ids: list[str] = []
    for character in script.characters:
        assignment = assignments[character]
        if assignment.create_new:
            if assignment.speaker_id is not None:
                raise ValueError(f"{character} no puede crear y seleccionar un speaker a la vez")
            name = (assignment.new_speaker_name or "").strip()
            if not name:
                raise ValueError(f"El nuevo speaker de {character} necesita un nombre")
            speaker = add_speaker(candidate, name)
            created_speaker_ids.append(speaker.speaker_id)
        else:
            if assignment.speaker_id is None:
                raise ValueError(f"El personaje {character} sigue sin asignar")
            speaker = candidate.speaker(assignment.speaker_id)
        resolved[character] = speaker.speaker_id

    initial_speaker_count = len(project.speakers)
    initial_utterance_count = len(project.utterances)
    utterance_ids: list[str] = []
    for turn in script.turns:
        utterance = _create_default_utterance(
            candidate,
            len(candidate.utterances) + 1,
            resolved[turn.character],
            turn.text,
        )
        candidate.utterances.append(utterance)
        utterance_ids.append(utterance.utterance_id)
    candidate.touch()
    candidate.validate()

    project.speakers.extend(candidate.speakers[initial_speaker_count:])
    project.utterances.extend(candidate.utterances[initial_utterance_count:])
    project.touch()
    return DialogueImportResult(
        tuple(utterance_ids),
        tuple(created_speaker_ids),
        tuple((character, resolved[character]) for character in script.characters),
    )


def move_utterance(project: DialogueProject, utterance_id: str, offset: int) -> None:
    index = next(
        i for i, item in enumerate(project.utterances) if item.utterance_id == utterance_id
    )
    destination = index + offset
    if destination < 0 or destination >= len(project.utterances):
        return
    project.utterances[index], project.utterances[destination] = (
        project.utterances[destination],
        project.utterances[index],
    )
    project.normalize_order()


def duplicate_utterance(project: DialogueProject, utterance_id: str) -> Utterance:
    index = next(
        i for i, item in enumerate(project.utterances) if item.utterance_id == utterance_id
    )
    source = project.utterances[index]
    duplicate = deepcopy(source)
    duplicate.utterance_id = Utterance.create(1, source.speaker_id).utterance_id
    duplicate.lab_take = None
    duplicate.audio_relative_path = None
    duplicate.duration_seconds = None
    duplicate.sha256 = None
    duplicate.audio_fingerprint = None
    duplicate.synthesis_provenance = None
    duplicate.last_synthesis_attempt = None
    duplicate.approved_audio_sha256 = None
    duplicate.video = None
    duplicate.video_webm = None
    duplicate.human_recording = None
    duplicate.audio_source_kind = effective_tts_config(project, source).provider
    duplicate.spoken_text = None
    duplicate.written_text_hash = None
    duplicate.spoken_text_hash = None
    duplicate.pronunciation_rules_hash = None
    duplicate.pronunciation_engine_version = None
    duplicate.applied_pronunciation_rule_ids = []
    duplicate.pronunciation_warnings = []
    duplicate.status = "draft"
    duplicate.error_message = None
    duplicate.created_at = utc_now()
    duplicate.updated_at = duplicate.created_at
    project.utterances.insert(index + 1, duplicate)
    project.normalize_order()
    return duplicate


def delete_utterance(
    project: DialogueProject,
    utterance_id: str,
    *,
    project_dir: Path | None = None,
) -> None:
    utterance = next(
        (item for item in project.utterances if item.utterance_id == utterance_id),
        None,
    )
    if utterance is not None and utterance.human_recording is not None:
        if project_dir is None:
            raise ValueError("Se necesita la carpeta del proyecto para eliminar la grabación")
        delete_human_recording(project, project_dir, utterance_id)
    project.utterances = [item for item in project.utterances if item.utterance_id != utterance_id]
    project.normalize_order()


def build_effective_synthesis_plan(
    project: DialogueProject,
    utterance: Utterance,
    output_path: Path,
    provider_registry: ProviderRegistry,
    *,
    global_rules: list[PronunciationRule] | tuple[PronunciationRule, ...] = (),
    pronunciation_engine: PronunciationEngine | None = None,
    allow_pronunciation_fallback: bool = False,
    execution_mode: str = "default",
    qwen_execution_mode: str | None = None,
    confirm_cpu_fallback: bool = False,
    capabilities_override: ProviderCapabilities | None = None,
    voice_resolver: VoiceResolver | None = None,
) -> EffectiveSynthesisPlan:
    """Resolve the exact request sent to a provider before computing identity."""

    if utterance.audio_source_kind == "human_recording":
        raise ValueError(
            "Esta intervención utiliza una grabación humana y no puede sintetizarse con TTS"
        )
    speaker = project.speaker(utterance.speaker_id)
    if not utterance.text.strip():
        raise ValueError("No se puede sintetizar una intervención vacía")
    try:
        pronunciation = effective_pronunciation_result(
            project,
            utterance,
            global_rules=global_rules,
            engine=pronunciation_engine,
        )
    except Exception as exc:
        if not allow_pronunciation_fallback:
            raise PronunciationTransformationError(
                "No se pudo transformar la pronunciación. Revisa las reglas o activa "
                "explícitamente el fallback al texto escrito."
            ) from exc
        fallback_profile = replace(project.pronunciation_profile, enabled=False)
        pronunciation = PronunciationEngine().transform(
            utterance.text,
            profile=fallback_profile,
        )
        pronunciation = replace(
            pronunciation,
            warnings=(
                *pronunciation.warnings,
                PronunciationWarning(
                    code="explicit_written_text_fallback",
                    message=(
                        "Falló la transformación y se usó el texto escrito por "
                        "confirmación explícita."
                    ),
                ),
            ),
        )
    if not pronunciation.spoken_text.strip():
        raise PronunciationTransformationError("El texto hablado resultante está vacío")
    voice_resolution = resolve_effective_voice_binding(
        project,
        utterance,
        provider_registry,
        resolver=voice_resolver,
        capabilities_override=capabilities_override,
    )
    assert voice_resolution.binding is not None
    binding = voice_resolution.binding
    provider = provider_registry.get(binding.provider_id)
    capabilities = capabilities_override or provider.get_capabilities(binding.model_id)
    if capabilities.model_selection and not binding.model_id:
        raise ValueError(f"{speaker.name} no tiene un modelo asignado")
    if capabilities.voice_selection and not binding.voice_id:
        raise ValueError(f"{speaker.name} no tiene una voz o modelo asignado")
    requested_execution_mode = qwen_execution_mode or execution_mode
    effective_execution_mode = requested_execution_mode
    if capabilities.requires_gpu and effective_execution_mode == "default":
        effective_execution_mode = "cuda"
    request = SynthesisRequest(
        text=pronunciation.spoken_text,
        output_path=output_path,
        model_id=binding.model_id,
        voice_id=binding.voice_id,
        language=binding.language,
        speed=binding.speed,
        pitch=binding.pitch,
        emotion=binding.emotion,
        instruction_text=binding.instruction_text,
        sampling=binding.sampling,
        execution_mode=(
            effective_execution_mode  # type: ignore[arg-type]
            if capabilities.requires_gpu or capabilities.cpu_execution
            else "default"
        ),
        confirm_cpu_fallback=confirm_cpu_fallback,
    )
    return EffectiveSynthesisPlan(
        provider,
        request,
        identity_for_provider(provider, request),
        pronunciation,
        voice_resolution,
    )


def current_synthesis_identity(
    project: DialogueProject,
    utterance: Utterance,
    provider_registry: ProviderRegistry,
    *,
    global_rules: list[PronunciationRule] | tuple[PronunciationRule, ...] = (),
    pronunciation_engine: PronunciationEngine | None = None,
    execution_mode: str = "default",
    capabilities: ProviderCapabilities | None = None,
    voice_resolver: VoiceResolver | None = None,
) -> SynthesisIdentity:
    return build_effective_synthesis_plan(
        project,
        utterance,
        Path("identity-output.wav"),
        provider_registry,
        global_rules=global_rules,
        pronunciation_engine=pronunciation_engine,
        execution_mode=execution_mode,
        capabilities_override=capabilities,
        voice_resolver=voice_resolver,
    ).identity


def current_utterance_lifecycle(
    project: DialogueProject,
    utterance: Utterance,
    project_dir: Path | None,
    provider_registry: ProviderRegistry,
    *,
    global_rules: list[PronunciationRule] | tuple[PronunciationRule, ...] = (),
    pronunciation_engine: PronunciationEngine | None = None,
    execution_mode: str = "default",
    capabilities: ProviderCapabilities | None = None,
    voice_resolver: VoiceResolver | None = None,
) -> UtteranceLifecycle:
    """Derive lifecycle, resolving synthesis identity only for a usable TTS artifact."""

    lifecycle = derive_utterance_lifecycle(utterance, project_dir)
    if lifecycle is not UtteranceLifecycle.DIRTY:
        return lifecycle
    provenance = utterance.synthesis_provenance
    if provenance is None or utterance.sha256 != provenance.audio_sha256:
        return lifecycle
    try:
        identity = current_synthesis_identity(
            project,
            utterance,
            provider_registry,
            global_rules=global_rules,
            pronunciation_engine=pronunciation_engine,
            execution_mode=execution_mode,
            capabilities=capabilities,
            voice_resolver=voice_resolver,
        )
    except Exception:
        # An invalid current configuration makes an old artifact DIRTY. The real
        # synthesis call will return the structured configuration/provider error.
        return lifecycle
    return derive_utterance_lifecycle(utterance, project_dir, identity.key)


def pending_synthesis_summary(
    project: DialogueProject,
    project_dir: Path | None,
    provider_registry: ProviderRegistry,
    *,
    global_rules: list[PronunciationRule] | tuple[PronunciationRule, ...] = (),
    pronunciation_engine: PronunciationEngine | None = None,
    execution_mode: str = "default",
    voice_resolver: VoiceResolver | None = None,
) -> PendingSynthesisSummary:
    """Count derived states without performing synthesis."""

    counts = {state: 0 for state in UtteranceLifecycle}
    for utterance in project.utterances:
        lifecycle = current_utterance_lifecycle(
            project,
            utterance,
            project_dir,
            provider_registry,
            global_rules=global_rules,
            pronunciation_engine=pronunciation_engine,
            execution_mode=execution_mode,
            voice_resolver=voice_resolver,
        )
        counts[lifecycle] += 1
    return PendingSynthesisSummary(
        draft=counts[UtteranceLifecycle.DRAFT],
        dirty=counts[UtteranceLifecycle.DIRTY],
        ready=counts[UtteranceLifecycle.READY],
        human=counts[UtteranceLifecycle.HUMAN],
        error=counts[UtteranceLifecycle.ERROR],
        missing=counts[UtteranceLifecycle.MISSING],
    )


def _default_registry(
    controlled_root: Path,
    synthesizer: Callable[..., object],
    qwen_synthesizer: Callable[..., object],
) -> ProviderRegistry:
    def legacy_speechnote_adapter(
        text: str,
        output_path: Path,
        root: Path,
        *,
        model_id: str,
    ) -> object:
        return synthesizer(model_id, text, output_path, root, probe=probe_audio)

    return create_provider_registry(
        controlled_root,
        speechnote_synthesizer=legacy_speechnote_adapter,
        qwen_synthesizer=qwen_synthesizer,
    )


def _current_artifact_matches(
    utterance: Utterance,
    project_dir: Path,
    identity: SynthesisIdentity,
) -> bool:
    provenance = utterance.synthesis_provenance
    if (
        provenance is None
        or provenance.synthesis_key != identity.key
        or not utterance.audio_relative_path
    ):
        return False
    try:
        path = safe_write_path(project_dir, utterance.audio_relative_path)
        info = probe_wave(path)
        digest = sha256_file(path)
    except (OSError, RuntimeError, ValueError):
        return False
    return (
        path.is_file()
        and info.is_master_format
        and info.duration_seconds > 0
        and digest == provenance.audio_sha256
        and utterance.sha256 == digest
    )


def _provenance(plan: EffectiveSynthesisPlan, entry: CacheEntry) -> SynthesisProvenance:
    request = plan.request
    options = plan.identity.payload["provider_options"]
    assert isinstance(options, dict)
    effective_model = getattr(plan.provider, "get_effective_model_id", None)
    model_id = effective_model(request) if effective_model is not None else request.model_id
    return SynthesisProvenance(
        source_kind="synthesized",
        provider_id=plan.provider.provider_id,
        model_id=model_id,
        voice_id=request.voice_id,
        language=request.language,
        speed=request.speed,
        pitch=request.pitch,
        emotion=request.emotion,
        instruction_text=request.instruction_text,
        sampling_options=request.sampling.to_dict() if request.sampling else {},
        provider_options=options,
        effective_text_sha256=plan.identity.effective_text_sha256,
        synthesis_key=plan.identity.key,
        identity_version=plan.identity.version,
        generated_at=entry.generated_at,
        audio_sha256=entry.audio_sha256,
        audio_codec=entry.codec,
        sample_rate=entry.sample_rate,
        channels=entry.channels,
        duration_seconds=entry.duration_seconds,
    )


def _commit_synthesis_success(
    project: DialogueProject,
    project_dir: Path,
    utterance: Utterance,
    paths: GenerationPaths,
    plan: EffectiveSynthesisPlan,
    entry: CacheEntry,
    cache_status: str,
    global_rules: list[PronunciationRule] | tuple[PronunciationRule, ...],
) -> None:
    utterance.lab_take = None
    utterance.audio_relative_path = paths.normalized.relative_to(project_dir).as_posix()
    utterance.audio_source_kind = plan.provider.provider_id
    utterance.duration_seconds = entry.duration_seconds
    utterance.sha256 = entry.audio_sha256
    persist_pronunciation_result(utterance, plan.pronunciation)
    utterance.synthesis_provenance = _provenance(plan, entry)
    utterance.audio_fingerprint = plan.identity.key
    attempted_at = utc_now()
    utterance.last_synthesis_attempt = LastSynthesisAttempt(
        "success", attempted_at, plan.identity.key, cache_status
    )
    applied_ids = {item.rule_id for item in plan.pronunciation.applied_rules}
    project.pronunciation_rules = list(record_rule_usage(project.pronunciation_rules, applied_ids))
    utterance.utterance_rules = list(record_rule_usage(utterance.utterance_rules, applied_ids))
    if isinstance(global_rules, list):
        global_rules[:] = record_rule_usage(global_rules, applied_ids)
    utterance.status = "ready"
    utterance.error_message = None
    utterance.updated_at = attempted_at
    project.touch()


def generate_utterance(
    project: DialogueProject,
    project_dir: Path,
    utterance_id: str,
    controlled_root: Path,
    *,
    synthesizer: Callable[..., object] = synthesize_text,
    qwen_synthesizer: Callable[..., object] = synthesize_qwen_text,
    provider_registry: ProviderRegistry | None = None,
    normalizer: Callable[..., AudioInfo] = normalize_audio,
    output_paths: GenerationPaths | None = None,
    global_rules: list[PronunciationRule] | tuple[PronunciationRule, ...] = (),
    pronunciation_engine: PronunciationEngine | None = None,
    allow_pronunciation_fallback: bool = False,
    execution_mode: str = "default",
    qwen_execution_mode: str | None = None,
    confirm_cpu_fallback: bool = False,
    cache: TTSCache | None = None,
    force_regenerate: bool = False,
    voice_resolver: VoiceResolver | None = None,
) -> Utterance:
    utterance = next(item for item in project.utterances if item.utterance_id == utterance_id)
    if utterance.audio_source_kind == "human_recording":
        raise ValueError(
            "Esta intervención utiliza una grabación humana y no puede sintetizarse con TTS"
        )
    paths = output_paths or prepare_generation_paths(project_dir, utterance, controlled_root)
    registry = provider_registry or _default_registry(
        controlled_root, synthesizer, qwen_synthesizer
    )
    plan = build_effective_synthesis_plan(
        project,
        utterance,
        paths.raw,
        registry,
        global_rules=global_rules,
        pronunciation_engine=pronunciation_engine,
        allow_pronunciation_fallback=allow_pronunciation_fallback,
        execution_mode=execution_mode,
        qwen_execution_mode=qwen_execution_mode,
        confirm_cpu_fallback=confirm_cpu_fallback,
        voice_resolver=voice_resolver,
    )
    active_cache = cache or TTSCache(controlled_root / "cache" / "tts")
    current_artifact_matches = _current_artifact_matches(utterance, project_dir, plan.identity)
    if not force_regenerate and current_artifact_matches:
        attempted_at = utc_now()
        utterance.status = "ready"
        utterance.error_message = None
        utterance.last_synthesis_attempt = LastSynthesisAttempt(
            "success", attempted_at, plan.identity.key, "current"
        )
        utterance.updated_at = attempted_at
        project.touch()
        LOGGER.info(
            "current_artifact_reuse provider_id=%s key=%s",
            plan.provider.provider_id,
            plan.identity.key[:12],
        )
        return utterance
    if not force_regenerate:
        try:
            cached = active_cache.lookup(plan.identity.key)
            if cached is not None:
                info = active_cache.materialize(cached, paths.normalized)
                materialized = replace(
                    cached,
                    audio_path=paths.normalized,
                    duration_seconds=info.duration_seconds,
                )
                _commit_synthesis_success(
                    project,
                    project_dir,
                    utterance,
                    paths,
                    plan,
                    materialized,
                    "hit",
                    global_rules,
                )
                return utterance
        except (OSError, RuntimeError, ValueError) as exc:
            LOGGER.warning(
                "cache_corrupt provider_id=%s key=%s error=%s",
                plan.provider.provider_id,
                plan.identity.key[:12],
                type(exc).__name__,
            )
    else:
        LOGGER.info(
            "force_regenerate provider_id=%s key=%s",
            plan.provider.provider_id,
            plan.identity.key[:12],
        )
    previous_had_artifact = bool(utterance.audio_relative_path)
    utterance.status = "generating"
    utterance.error_message = None
    utterance.updated_at = utc_now()
    try:
        result = plan.provider.synthesize(plan.request)
        if not result.ok:
            if result.error_code is ProviderErrorCode.PROVIDER_BUSY:
                raise SynthesisBusyError(result.message or "El proveedor TTS está ocupado")
            raise ProviderSynthesisError(result)
        normalizer(paths.raw, paths.normalized)
        info = probe_wave(paths.normalized)
        if not info.is_master_format or info.duration_seconds <= 0:
            raise ValueError("El pipeline no produjo un WAV maestro válido")
        digest = sha256_file(paths.normalized)
        generated_at = utc_now()
        entry = CacheEntry(
            plan.identity.key,
            paths.normalized,
            digest,
            generated_at,
            info.codec,
            info.sample_rate,
            info.channels,
            info.duration_seconds,
        )
        try:
            entry = active_cache.store(
                plan.identity.key,
                paths.normalized,
                generated_at=generated_at,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            # Cache is an optimization; the validated project artifact still succeeds.
            LOGGER.warning(
                "cache_store_failed provider_id=%s key=%s error=%s",
                plan.provider.provider_id,
                plan.identity.key[:12],
                type(exc).__name__,
            )
    except (KeyboardInterrupt, SystemExit):
        utterance.status = (
            "ready" if current_artifact_matches else "stale" if previous_had_artifact else "error"
        )
        utterance.error_message = RECOVERABLE_SYNTHESIS_MESSAGE
        utterance.last_synthesis_attempt = LastSynthesisAttempt(
            "error",
            utc_now(),
            plan.identity.key,
            "force" if force_regenerate else "miss",
            error_code="interrupted",
            error_message=RECOVERABLE_SYNTHESIS_MESSAGE,
        )
        utterance.updated_at = utc_now()
        project.touch()
        raise
    except Exception as exc:
        utterance.status = (
            "ready" if current_artifact_matches else "stale" if previous_had_artifact else "error"
        )
        utterance.error_message = str(exc)
        error_code = (
            exc.result.error_code.value
            if isinstance(exc, ProviderSynthesisError) and exc.result.error_code is not None
            else "provider_busy"
            if isinstance(exc, SynthesisBusyError)
            else type(exc).__name__
        )
        utterance.last_synthesis_attempt = LastSynthesisAttempt(
            "error",
            utc_now(),
            plan.identity.key,
            "force" if force_regenerate else "miss",
            error_code=error_code,
            error_message=str(exc),
        )
        utterance.updated_at = utc_now()
        project.touch()
        raise
    _commit_synthesis_success(
        project,
        project_dir,
        utterance,
        paths,
        plan,
        entry,
        "force" if force_regenerate else "miss",
        global_rules,
    )
    return utterance


def _sampling_options(values: dict[str, int | float]) -> SamplingOptions | None:
    if not values:
        return None
    supported = {
        "seed",
        "max_new_tokens",
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
    }
    unknown = sorted(set(values) - supported)
    if unknown:
        raise ValueError("Opciones TTS desconocidas: " + ", ".join(unknown))
    return SamplingOptions(
        seed=int(values["seed"]) if "seed" in values else None,
        max_new_tokens=(int(values["max_new_tokens"]) if "max_new_tokens" in values else None),
        temperature=(float(values["temperature"]) if "temperature" in values else None),
        top_p=float(values["top_p"]) if "top_p" in values else None,
        top_k=int(values["top_k"]) if "top_k" in values else None,
        repetition_penalty=(
            float(values["repetition_penalty"]) if "repetition_penalty" in values else None
        ),
    )


def prepare_generation_paths(
    project_dir: Path,
    utterance: Utterance,
    controlled_root: Path,
) -> GenerationPaths:
    token = uuid4().hex[:10]
    filename = f"{utterance.order:03d}-{utterance.utterance_id}-{token}.wav"
    raw = project_dir / "audio" / "raw" / filename
    normalized = project_dir / "audio" / "normalized" / filename
    return GenerationPaths(
        raw=safe_write_path(controlled_root, raw.relative_to(controlled_root)),
        normalized=safe_write_path(controlled_root, normalized.relative_to(controlled_root)),
    )


def generate_pending_utterances(
    project: DialogueProject,
    project_dir: Path,
    controlled_root: Path,
    *,
    synthesizer: Callable[..., object] = synthesize_text,
    qwen_synthesizer: Callable[..., object] = synthesize_qwen_text,
    provider_registry: ProviderRegistry | None = None,
    normalizer: Callable[..., AudioInfo] = normalize_audio,
    global_rules: list[PronunciationRule] | tuple[PronunciationRule, ...] = (),
    pronunciation_engine: PronunciationEngine | None = None,
    allow_pronunciation_fallback: bool | Callable[[Utterance], bool] = False,
    execution_mode: str = "default",
    qwen_execution_mode: str | None = None,
    confirm_cpu_fallback: bool = False,
    cache: TTSCache | None = None,
    voice_resolver: VoiceResolver | None = None,
    on_progress: Callable[[BatchSynthesisProgress], None] | None = None,
    persist: Callable[[DialogueProject, Utterance], None] | None = None,
    operation_runner: Callable[[Utterance, GenerationPaths, Callable[[], Utterance]], Utterance]
    | None = None,
) -> BatchSynthesisResult:
    """Generate the initial DRAFT/DIRTY set in dialogue order, one item at a time."""

    registry = provider_registry or _default_registry(
        controlled_root, synthesizer, qwen_synthesizer
    )
    active_cache = cache or TTSCache(controlled_root / "cache" / "tts")
    evaluated = [
        (
            utterance.utterance_id,
            current_utterance_lifecycle(
                project,
                utterance,
                project_dir,
                registry,
                global_rules=global_rules,
                pronunciation_engine=pronunciation_engine,
                execution_mode=execution_mode,
                voice_resolver=voice_resolver,
            ),
        )
        for utterance in project.utterances
    ]
    counts = {state: 0 for state in UtteranceLifecycle}
    for _, lifecycle in evaluated:
        counts[lifecycle] += 1
    summary = PendingSynthesisSummary(
        draft=counts[UtteranceLifecycle.DRAFT],
        dirty=counts[UtteranceLifecycle.DIRTY],
        ready=counts[UtteranceLifecycle.READY],
        human=counts[UtteranceLifecycle.HUMAN],
        error=counts[UtteranceLifecycle.ERROR],
        missing=counts[UtteranceLifecycle.MISSING],
    )
    selected = [
        (utterance_id, lifecycle)
        for utterance_id, lifecycle in evaluated
        if lifecycle in {UtteranceLifecycle.DRAFT, UtteranceLifecycle.DIRTY}
    ]
    LOGGER.info(
        "batch_start pending=%s draft=%s dirty=%s",
        len(selected),
        summary.draft,
        summary.dirty,
    )
    items: list[BatchSynthesisItem] = []
    generated = 0
    cache_hits = 0
    current_reuses = 0
    failed = 0
    total = len(selected)
    try:
        for index, (utterance_id, initial_lifecycle) in enumerate(selected, start=1):
            utterance = next(
                item for item in project.utterances if item.utterance_id == utterance_id
            )
            speaker = project.speaker(utterance.speaker_id)
            start = BatchSynthesisProgress(
                index,
                total,
                utterance_id,
                speaker.speaker_id,
                speaker.name,
                None,
            )
            if on_progress is not None:
                on_progress(start)
            LOGGER.info(
                "utterance_start utterance_id=%s speaker_id=%s",
                utterance_id,
                speaker.speaker_id,
            )
            try:
                paths = prepare_generation_paths(project_dir, utterance, controlled_root)
                fallback = (
                    allow_pronunciation_fallback(utterance)
                    if callable(allow_pronunciation_fallback)
                    else allow_pronunciation_fallback
                )

                def generate_current(
                    current_id: str = utterance_id,
                    current_paths: GenerationPaths = paths,
                    current_fallback: bool = fallback,
                ) -> Utterance:
                    return generate_utterance(
                        project,
                        project_dir,
                        current_id,
                        controlled_root,
                        synthesizer=synthesizer,
                        qwen_synthesizer=qwen_synthesizer,
                        provider_registry=registry,
                        normalizer=normalizer,
                        output_paths=current_paths,
                        global_rules=global_rules,
                        pronunciation_engine=pronunciation_engine,
                        allow_pronunciation_fallback=current_fallback,
                        execution_mode=execution_mode,
                        qwen_execution_mode=qwen_execution_mode,
                        confirm_cpu_fallback=confirm_cpu_fallback,
                        cache=active_cache,
                        force_regenerate=False,
                        voice_resolver=voice_resolver,
                    )

                completed = (
                    operation_runner(utterance, paths, generate_current)
                    if operation_runner is not None
                    else generate_current()
                )
                attempt = completed.last_synthesis_attempt
                cache_status = attempt.cache_status if attempt is not None else "miss"
                provider_id = (
                    completed.synthesis_provenance.provider_id
                    if completed.synthesis_provenance is not None
                    else completed.audio_source_kind
                )
                if cache_status == "hit":
                    status = BatchSynthesisStatus.CACHE_HIT
                    cache_hits += 1
                    event_name = "utterance_cache_hit"
                elif cache_status == "current":
                    # Defensive accounting: initial READY items are never selected.
                    status = BatchSynthesisStatus.CURRENT_REUSE
                    current_reuses += 1
                    event_name = "utterance_success"
                else:
                    status = BatchSynthesisStatus.GENERATED
                    generated += 1
                    event_name = "utterance_success"
                item = BatchSynthesisItem(
                    utterance_id,
                    speaker.speaker_id,
                    utterance.order,
                    initial_lifecycle,
                    status,
                    provider_id,
                )
                LOGGER.info(
                    "%s utterance_id=%s speaker_id=%s provider_id=%s",
                    event_name,
                    utterance_id,
                    speaker.speaker_id,
                    provider_id,
                )
            except Exception as exc:
                failed += 1
                attempt = utterance.last_synthesis_attempt
                error_code = (
                    attempt.error_code
                    if attempt is not None and attempt.status == "error"
                    else type(exc).__name__
                )
                item = BatchSynthesisItem(
                    utterance_id,
                    speaker.speaker_id,
                    utterance.order,
                    initial_lifecycle,
                    BatchSynthesisStatus.FAILED,
                    utterance.audio_source_kind,
                    error_code,
                    str(exc),
                )
                LOGGER.warning(
                    "utterance_failure utterance_id=%s speaker_id=%s provider_id=%s error_code=%s",
                    utterance_id,
                    speaker.speaker_id,
                    utterance.audio_source_kind,
                    error_code,
                )
            finally:
                if persist is not None:
                    persist(project, utterance)
            items.append(item)
            if on_progress is not None:
                on_progress(
                    BatchSynthesisProgress(
                        index,
                        total,
                        utterance_id,
                        speaker.speaker_id,
                        speaker.name,
                        item.status,
                        item.error_code,
                        item.error_message,
                    )
                )
    finally:
        LOGGER.info(
            "batch_end processed=%s generated=%s cache_hits=%s failed=%s",
            len(items),
            generated,
            cache_hits,
            failed,
        )
    return BatchSynthesisResult(
        summary,
        len(items),
        generated,
        cache_hits,
        current_reuses,
        failed,
        tuple(items),
    )


def inspect_utterance_audio(
    utterance: Utterance,
    project_dir: Path | None,
) -> ResolvedDialogueAudio | DialogueAudioIssue:
    """Resolve the selected normalized WAV using the same rules for every export."""
    human = utterance.audio_source_kind == "human_recording"
    if utterance.status != "ready" or (
        human
        and (
            utterance.human_recording is None
            or utterance.audio_relative_path != utterance.human_recording.normalized_relative_path
        )
    ):
        reason = (
            "grabación humana normalizada no disponible"
            if human
            else "audio pendiente o desactualizado"
        )
        return DialogueAudioIssue(utterance.order, reason)
    if not utterance.audio_relative_path:
        return DialogueAudioIssue(utterance.order, "no tiene audio seleccionado")
    if project_dir is None:
        return DialogueAudioIssue(utterance.order, "el proyecto aún no está guardado")
    try:
        path = safe_write_path(project_dir, utterance.audio_relative_path)
    except ValueError:
        return DialogueAudioIssue(utterance.order, "la ruta del audio seleccionado no es segura")
    if not path.is_file():
        reason = (
            "falta la grabación humana normalizada"
            if human
            else "falta el archivo de audio seleccionado"
        )
        return DialogueAudioIssue(utterance.order, reason)
    try:
        if take := utterance.lab_take:
            if sha256_file(path) != take.source_sha256:
                return DialogueAudioIssue(utterance.order, "cambió la fuente de Voice Lab")
            path = safe_write_path(project_dir, take.relative_path)
            if not path.is_file() or sha256_file(path) != take.sha256:
                return DialogueAudioIssue(utterance.order, "variante de Voice Lab inválida")
        info = probe_wave(path)
        if take and info.frame_count != take.frames:
            return DialogueAudioIssue(utterance.order, "duración de Voice Lab incoherente")
    except (OSError, RuntimeError, ValueError):
        return DialogueAudioIssue(utterance.order, "el audio seleccionado no es válido")
    if not info.is_master_format or not info.frame_count or info.frame_count <= 0:
        return DialogueAudioIssue(
            utterance.order, "el audio seleccionado no es un WAV maestro válido"
        )
    return ResolvedDialogueAudio(utterance, path, info.frame_count, info.sample_rate)


def inspect_dialogue_audio(
    project: DialogueProject,
    project_dir: Path | None,
) -> tuple[tuple[ResolvedDialogueAudio, ...], tuple[DialogueAudioIssue, ...]]:
    """Resolve the selected WAVs in project order, with an issue for each unavailable WAV."""
    project.validate(require_utterance=True)
    resolved: list[ResolvedDialogueAudio] = []
    issues: list[DialogueAudioIssue] = []
    for utterance in project.utterances:
        result = inspect_utterance_audio(utterance, project_dir)
        if isinstance(result, DialogueAudioIssue):
            issues.append(result)
        else:
            resolved.append(result)
    return tuple(resolved), tuple(issues)


def resolve_dialogue_audio(
    project: DialogueProject,
    project_dir: Path | None,
) -> tuple[ResolvedDialogueAudio, ...]:
    """Require and return the selected audio for the complete dialogue in project order."""

    resolved, issues = inspect_dialogue_audio(project, project_dir)
    if issues:
        raise DialogueAudioUnavailableError(issues)
    return resolved


def build_master(project: DialogueProject, project_dir: Path) -> tuple[Path, AudioInfo]:
    segments = resolve_dialogue_audio(project, project_dir)
    paths = [segment.path for segment in segments]
    token = uuid4().hex[:10]
    destination = safe_write_path(project_dir, f"exports/dialogue-{token}.wav")
    gaps = [s.utterance.gap_ms(project.pause_ms) for s in segments[:-1]]
    return destination, concatenate_waves(paths, destination, project.pause_ms, gaps_ms=gaps)


def project_metrics(project: DialogueProject) -> dict[str, Any]:
    generated = sum(item.status == "ready" for item in project.utterances)
    duration = sum(item.playback_seconds or 0 for item in project.utterances)
    ready = [item for item in project.utterances if item.status == "ready"]
    duration += sum(item.gap_ms(project.pause_ms) for item in ready[:-1]) / 1000
    return {
        "utterances": len(project.utterances),
        "generated": generated,
        "pending": len(project.utterances) - generated,
        "duration_seconds": duration,
    }
