from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from dialogue_studio.audio import AudioInfo
from dialogue_studio.audio_cache import TTSCache
from dialogue_studio.human_recordings import import_human_recording
from dialogue_studio.lifecycle import UtteranceLifecycle, derive_utterance_lifecycle
from dialogue_studio.models import (
    DialogueProject,
    SpeakerTTSConfig,
    UtteranceTTSOverride,
)
from dialogue_studio.paths import AppPaths
from dialogue_studio.service import (
    add_speaker,
    add_utterance,
    add_voice_profile,
    assign_speaker_voice_profile,
    build_effective_synthesis_plan,
    current_synthesis_identity,
    duplicate_voice_profile,
    generate_utterance,
    remove_voice_profile,
    update_voice_profile,
)
from dialogue_studio.storage import ProjectStore
from dialogue_studio.tts import (
    ProviderCapabilities,
    ProviderRegistry,
    ProviderState,
    ProviderStatus,
    SamplingOptions,
    SynthesisRequest,
    SynthesisResult,
    TTSLanguageInfo,
    TTSModelInfo,
    TTSVoiceInfo,
)
from dialogue_studio.voice_profiles import VoiceBinding, VoiceProfile, VoiceTraits
from dialogue_studio.voice_resolver import (
    ExplicitVoiceResolver,
    VoiceResolution,
    VoiceResolutionSource,
    VoiceResolutionStatus,
    validate_voice_binding,
)


class VoiceProvider:
    display_name = "Voice test provider"

    def __init__(
        self,
        provider_id: str,
        capabilities: ProviderCapabilities,
        make_wav=None,
        *,
        available: bool = True,
        models: tuple[str, ...] = (),
        voices: tuple[str, ...] = (),
        languages: tuple[str, ...] = (),
    ) -> None:
        self.provider_id = provider_id
        self.capabilities = capabilities
        self.make_wav = make_wav
        self.is_available = available
        self.model_ids = models
        self.voice_ids = voices
        self.language_ids = languages
        self.calls = 0

    def get_status(self):
        return ProviderStatus(
            self.provider_id,
            self.is_available,
            ProviderState.AVAILABLE if self.is_available else ProviderState.NOT_RUNNING,
            message=None if self.is_available else "Proveedor apagado",
        )

    def get_capabilities(self, model_id=None):
        return self.capabilities

    def list_models(self):
        return tuple(TTSModelInfo(value, value, self.provider_id) for value in self.model_ids)

    def list_voices(self, model_id=None):
        return tuple(TTSVoiceInfo(value, value, self.provider_id) for value in self.voice_ids)

    def list_languages(self, model_id=None):
        return tuple(
            TTSLanguageInfo(value, value, self.provider_id) for value in self.language_ids
        )

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        self.calls += 1
        if self.make_wav is None:
            raise AssertionError("No se esperaba síntesis")
        self.make_wav(request.output_path, duration=0.1)
        return SynthesisResult(True, self.provider_id, request.output_path)

    def get_identity_options(self, request):
        return {"adapter": "voice-profile-test", "version": 1}


def _speech_provider(make_wav=None, *, available=True):
    return VoiceProvider(
        "speechnote",
        ProviderCapabilities(model_selection=True),
        make_wav,
        available=available,
        models=("speech-a", "speech-b", "es_piper_mx_claude_high"),
    )


def _qwen_provider(make_wav=None):
    return VoiceProvider(
        "qwen",
        ProviderCapabilities(
            voice_selection=True,
            language_selection=True,
            seed_control=True,
            sampling_controls=True,
            requires_gpu=True,
        ),
        make_wav,
        voices=("serena", "ryan"),
        languages=("spanish", "english"),
    )


def _normalizer(make_wav):
    def normalize(_source, destination):
        make_wav(destination, duration=0.1)
        return AudioInfo("pcm_s16le", 48_000, 1, 0.1)

    return normalize


def _profile(name="Profesor académico", binding=None, traits=None):
    return VoiceProfile.create(
        name,
        description="Voz clara, cálida y pausada",
        locale="es-MX",
        traits=traits or VoiceTraits(pace=0.35, warmth=0.7, clarity=0.9),
        tags=("academic", "warm"),
        preferred_provider_ids=("speechnote",),
        binding=binding or VoiceBinding("speechnote", model_id="speech-a"),
    )


@pytest.mark.parametrize("field", VoiceTraits.__dataclass_fields__)
@pytest.mark.parametrize(
    "value", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")]
)
def test_voice_traits_reject_values_outside_finite_unit_scale(field: str, value: float) -> None:
    with pytest.raises(ValueError, match="entre 0.0 y 1.0"):
        VoiceTraits(**{field: value})


def test_profile_has_stable_id_and_project_rejects_duplicate_ids() -> None:
    profile = _profile()
    renamed = replace(profile, name="Profesor renombrado")
    assert renamed.profile_id == profile.profile_id
    project = DialogueProject.new()
    project.voice_profiles = [profile, renamed]
    with pytest.raises(ValueError, match="únicos"):
        project.validate()


def test_binding_validation_is_capability_driven_for_speech_and_qwen() -> None:
    registry = ProviderRegistry((_speech_provider(), _qwen_provider()))
    speech = VoiceBinding("speechnote", model_id="speech-a")
    qwen = VoiceBinding(
        "qwen",
        voice_id="serena",
        language="spanish",
        sampling=SamplingOptions(seed=3, temperature=0.8),
    )
    assert validate_voice_binding(speech, registry).ok
    assert validate_voice_binding(qwen, registry).ok

    unsupported = VoiceBinding("speechnote", model_id="speech-a", instruction_text="Susurra")
    assert not validate_voice_binding(unsupported, registry).ok
    unknown_model = VoiceBinding("speechnote", model_id="missing")
    assert "Modelo desconocido" in "; ".join(
        validate_voice_binding(unknown_model, registry).errors
    )
    unknown_provider = VoiceBinding("future", model_id="x")
    assert "Proveedor desconocido" in "; ".join(
        validate_voice_binding(unknown_provider, registry).errors
    )


def test_explicit_resolver_reports_success_invalid_missing_and_unavailable() -> None:
    registry = ProviderRegistry((_speech_provider(available=False),))
    resolver = ExplicitVoiceResolver()
    valid = _profile()
    unavailable = resolver.resolve(valid, registry)
    assert unavailable.status is VoiceResolutionStatus.PROVIDER_UNAVAILABLE
    assert unavailable.binding is None

    invalid = replace(valid, binding=VoiceBinding("speechnote", model_id="missing"))
    assert resolver.resolve(invalid, registry).status is VoiceResolutionStatus.INVALID_BINDING
    missing = replace(valid, binding=None)
    assert resolver.resolve(missing, registry).status is VoiceResolutionStatus.MISSING_BINDING
    unknown = replace(valid, binding=VoiceBinding("future", model_id="x"))
    assert resolver.resolve(unknown, registry).status is VoiceResolutionStatus.UNKNOWN_PROVIDER

    available_registry = ProviderRegistry((_speech_provider(),))
    resolved = resolver.resolve(valid, available_registry)
    assert resolved.ok
    assert resolved.binding == valid.binding
    assert resolved.source is VoiceResolutionSource.EXPLICIT_PROFILE_BINDING


def test_v3_direct_speaker_migrates_without_changing_effective_request(tmp_path: Path) -> None:
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "Configuración legacy"
    provider = _speech_provider()
    registry = ProviderRegistry((provider,))
    before = build_effective_synthesis_plan(
        project, utterance, tmp_path / "before.wav", registry
    ).request
    data = project.to_dict()
    data["schema_version"] = 3
    data.pop("voice_profiles", None)
    for speaker in data["speakers"]:
        speaker.pop("voice_profile_id", None)

    migrated = DialogueProject.from_dict(data)
    after = build_effective_synthesis_plan(
        migrated, migrated.utterances[0], tmp_path / "after.wav", registry
    ).request

    assert migrated.schema_version == 4
    assert migrated.voice_profiles == []
    assert all(speaker.voice_profile_id is None for speaker in migrated.speakers)
    assert replace(before, output_path=after.output_path) == after


def test_utterance_override_takes_precedence_over_profile_binding(tmp_path: Path) -> None:
    registry = ProviderRegistry((_speech_provider(),))
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "Override explícito"
    profile = add_voice_profile(project, _profile())
    assign_speaker_voice_profile(project, utterance.speaker_id, profile.profile_id)
    utterance.tts_override = UtteranceTTSOverride(voice_id="speech-b")

    plan = build_effective_synthesis_plan(
        project,
        utterance,
        tmp_path / "override.wav",
        registry,
    )

    assert profile.binding.model_id == "speech-a"  # type: ignore[union-attr]
    assert plan.request.model_id == "speech-b"
    assert plan.voice_resolution.source is VoiceResolutionSource.EXPLICIT_PROFILE_BINDING


def test_profile_name_and_traits_do_not_change_identity_or_ready_lifecycle(
    make_wav,
    tmp_path: Path,
) -> None:
    provider = _speech_provider(make_wav)
    registry = ProviderRegistry((provider,))
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "Perfil estable"
    profile = add_voice_profile(project, _profile())
    assign_speaker_voice_profile(project, utterance.speaker_id, profile.profile_id)
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    cache = TTSCache(tmp_path / "cache")
    generate_utterance(
        project,
        project_dir,
        utterance.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
    )
    key = current_synthesis_identity(project, utterance, registry).key

    renamed = replace(profile, name="Catedrático", traits=replace(profile.traits, warmth=0.8))
    update_voice_profile(project, profile.profile_id, renamed)
    new_key = current_synthesis_identity(project, utterance, registry).key

    assert new_key == key
    assert utterance.status == "ready"
    assert derive_utterance_lifecycle(
        utterance, project_dir, new_key
    ) is UtteranceLifecycle.READY


def test_binding_change_invalidates_only_speakers_sharing_profile() -> None:
    project = DialogueProject.new()
    first, second = project.speakers
    third = add_speaker(
        project,
        "Invitada",
        tts=SpeakerTTSConfig(provider="speechnote", voice_id="speech-a"),
    )
    shared = add_voice_profile(project, _profile())
    assign_speaker_voice_profile(project, first.speaker_id, shared.profile_id)
    assign_speaker_voice_profile(project, second.speaker_id, shared.profile_id)
    utterances = [
        project.utterances[0],
        add_utterance(project, second.speaker_id, "Dos"),
        add_utterance(project, third.speaker_id, "Tres"),
    ]
    for utterance in utterances:
        utterance.status = "ready"
        utterance.audio_relative_path = f"audio/normalized/{utterance.utterance_id}.wav"

    update_voice_profile(
        project,
        shared.profile_id,
        replace(shared, binding=VoiceBinding("speechnote", model_id="speech-b")),
    )

    assert [item.status for item in utterances] == ["stale", "stale", "ready"]


def test_binding_change_changes_identity_and_ready_becomes_dirty(
    make_wav,
    tmp_path: Path,
) -> None:
    registry = ProviderRegistry((_speech_provider(make_wav),))
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "El binding sí forma parte del request"
    profile = add_voice_profile(project, _profile())
    assign_speaker_voice_profile(project, utterance.speaker_id, profile.profile_id)
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    generate_utterance(
        project,
        project_dir,
        utterance.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
    )
    previous_key = utterance.synthesis_provenance.synthesis_key  # type: ignore[union-attr]

    update_voice_profile(
        project,
        profile.profile_id,
        replace(profile, binding=VoiceBinding("speechnote", model_id="speech-b")),
    )
    current_key = current_synthesis_identity(project, utterance, registry).key

    assert current_key != previous_key
    assert utterance.status == "stale"
    assert derive_utterance_lifecycle(
        utterance, project_dir, current_key
    ) is UtteranceLifecycle.DIRTY


def test_two_profiles_same_binding_share_identity_and_cache(make_wav, tmp_path: Path) -> None:
    provider = _speech_provider(make_wav)
    registry = ProviderRegistry((provider,))
    project = DialogueProject.new()
    first_speaker, second_speaker = project.speakers
    binding = VoiceBinding("speechnote", model_id="speech-a")
    first_profile = add_voice_profile(project, _profile("Perfil A", binding=binding))
    second_profile = add_voice_profile(project, _profile("Perfil B", binding=binding))
    assign_speaker_voice_profile(project, first_speaker.speaker_id, first_profile.profile_id)
    assign_speaker_voice_profile(project, second_speaker.speaker_id, second_profile.profile_id)
    first = project.utterances[0]
    first.text = "Mismo texto"
    second = add_utterance(project, second_speaker.speaker_id, first.text)
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    cache = TTSCache(tmp_path / "cache")

    for utterance in (first, second):
        generate_utterance(
            project,
            project_dir,
            utterance.utterance_id,
            tmp_path,
            provider_registry=registry,
            normalizer=_normalizer(make_wav),
            cache=cache,
        )

    assert first.synthesis_provenance.synthesis_key == second.synthesis_provenance.synthesis_key  # type: ignore[union-attr]
    assert second.last_synthesis_attempt.cache_status == "hit"  # type: ignore[union-attr]
    assert provider.calls == 1


def test_profile_deletion_is_blocked_and_duplication_uses_new_id() -> None:
    project = DialogueProject.new()
    profile = add_voice_profile(project, _profile())
    duplicate = duplicate_voice_profile(project, profile.profile_id)
    assert duplicate.profile_id != profile.profile_id
    assign_speaker_voice_profile(
        project, project.speakers[0].speaker_id, profile.profile_id
    )
    with pytest.raises(ValueError, match="Desasigna"):
        remove_voice_profile(project, profile.profile_id)


def test_profile_changes_never_change_human_audio(make_wav, tmp_path: Path) -> None:
    project = DialogueProject.new()
    profile = add_voice_profile(project, _profile())
    speaker = project.speakers[0]
    assign_speaker_voice_profile(project, speaker.speaker_id, profile.profile_id)
    utterance = project.utterances[0]
    utterance.text = "Grabación"
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "human.wav")
    import_human_recording(project, project_dir, utterance.utterance_id, source, source.name)
    path = utterance.audio_relative_path

    update_voice_profile(
        project,
        profile.profile_id,
        replace(profile, binding=VoiceBinding("speechnote", model_id="speech-b")),
    )

    assert utterance.audio_relative_path == path
    assert derive_utterance_lifecycle(
        utterance, project_dir
    ) is UtteranceLifecycle.HUMAN


def test_future_resolver_strategy_plugs_into_existing_service(make_wav, tmp_path: Path) -> None:
    class FakeFutureResolver:
        def resolve(self, profile, registry, context=None):
            return VoiceResolution(
                VoiceResolutionStatus.RESOLVED,
                profile.profile_id,
                VoiceBinding("speechnote", model_id="speech-a"),
                VoiceResolutionSource.RESOLVER_STRATEGY,
            )

    provider = _speech_provider(make_wav)
    registry = ProviderRegistry((provider,))
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "Resolver futuro"
    profile = add_voice_profile(project, replace(_profile(), binding=None))
    assign_speaker_voice_profile(project, utterance.speaker_id, profile.profile_id)
    plan = build_effective_synthesis_plan(
        project,
        utterance,
        tmp_path / "raw.wav",
        registry,
        voice_resolver=FakeFutureResolver(),
    )

    assert plan.request.model_id == "speech-a"
    assert plan.voice_resolution.source is VoiceResolutionSource.RESOLVER_STRATEGY
    assert "profile_id" not in plan.identity.payload


def test_v4_roundtrip_preserves_profiles_assignments_audio_and_legacy_speaker(
    make_wav,
    tmp_path: Path,
) -> None:
    project = DialogueProject.new()
    first = add_voice_profile(project, _profile("Uno"))
    second = add_voice_profile(
        project,
        _profile("Dos", binding=VoiceBinding("qwen", voice_id="serena", language="spanish")),
    )
    assign_speaker_voice_profile(project, project.speakers[0].speaker_id, first.profile_id)
    assign_speaker_voice_profile(project, project.speakers[1].speaker_id, second.profile_id)
    legacy = add_speaker(
        project,
        "Configuración directa",
        tts=SpeakerTTSConfig(provider="speechnote", voice_id="speech-b"),
    )
    synthesized = project.utterances[0]
    synthesized.text = "Audio sintetizado"
    human = add_utterance(project, project.speakers[1].speaker_id, "Audio humano")
    direct = add_utterance(project, legacy.speaker_id, "Configuración legacy")
    store = ProjectStore(AppPaths(tmp_path / "Music"))
    project_dir = store.save(project)
    registry = ProviderRegistry((_speech_provider(make_wav),))
    generate_utterance(
        project,
        project_dir,
        synthesized.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
    )
    source = make_wav(tmp_path / "human-roundtrip.wav")
    import_human_recording(
        project,
        project_dir,
        human.utterance_id,
        source,
        source.name,
    )

    store.save(project, project_dir)
    loaded = store.load(project_dir)

    assert loaded.voice_profiles == project.voice_profiles
    assert [speaker.voice_profile_id for speaker in loaded.speakers] == [
        first.profile_id,
        second.profile_id,
        None,
    ]
    assert loaded.voice_profile(second.profile_id).binding.voice_id == "serena"  # type: ignore[union-attr]
    assert loaded.utterances[0].synthesis_provenance is not None
    assert loaded.utterances[1].human_recording is not None
    assert loaded.utterances[1].audio_source_kind == "human_recording"
    direct_loaded = next(
        item for item in loaded.utterances if item.utterance_id == direct.utterance_id
    )
    direct_plan = build_effective_synthesis_plan(
        loaded,
        direct_loaded,
        tmp_path / "direct.wav",
        registry,
    )
    assert direct_plan.request.model_id == "speech-b"
    loaded.validate()
