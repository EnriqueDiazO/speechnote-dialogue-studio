from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from dialogue_studio.audio import AudioInfo
from dialogue_studio.audio_cache import TTSCache
from dialogue_studio.dialogue_script import (
    CharacterSpeakerAssignment,
    DialogueSpeakerMapping,
    parse_dialogue_script,
)
from dialogue_studio.human_recordings import import_human_recording
from dialogue_studio.lifecycle import UtteranceLifecycle
from dialogue_studio.models import (
    DialogueProject,
    LastSynthesisAttempt,
    SpeakerTTSConfig,
    utc_now,
)
from dialogue_studio.service import (
    BatchSynthesisStatus,
    add_utterance,
    add_voice_profile,
    append_dialogue_script,
    assign_speaker_voice_profile,
    current_utterance_lifecycle,
    generate_pending_utterances,
    generate_utterance,
    pending_synthesis_summary,
    update_speaker_tts,
    update_utterance,
)
from dialogue_studio.tts import (
    ProviderCapabilities,
    ProviderErrorCode,
    ProviderRegistry,
    ProviderState,
    ProviderStatus,
    SynthesisRequest,
    SynthesisResult,
)
from dialogue_studio.voice_profiles import VoiceBinding, VoiceProfile


class RecordingProvider:
    provider_id = "batch-test"
    display_name = "Batch test provider"

    def __init__(self, make_wav) -> None:
        self.make_wav = make_wav
        self.calls: list[tuple[str, str | None]] = []
        self.fail_texts: set[str] = set()
        self.active_calls = 0
        self.max_active_calls = 0

    def get_status(self) -> ProviderStatus:
        return ProviderStatus(self.provider_id, True, ProviderState.AVAILABLE)

    def get_capabilities(self, model_id=None) -> ProviderCapabilities:
        return ProviderCapabilities(model_selection=True)

    def get_identity_options(self, request: SynthesisRequest) -> dict[str, object]:
        return {"adapter": "batch-test", "revision": 1}

    def list_models(self):
        return ()

    def list_voices(self, model_id=None):
        return ()

    def list_languages(self, model_id=None):
        return ()

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        self.active_calls += 1
        self.max_active_calls = max(self.max_active_calls, self.active_calls)
        try:
            self.calls.append((request.text, request.model_id))
            if request.text in self.fail_texts:
                return SynthesisResult(
                    False,
                    self.provider_id,
                    error_code=ProviderErrorCode.SYNTHESIS_FAILED,
                    message=f"fallo controlado: {request.text}",
                )
            self.make_wav(request.output_path, duration=0.05)
            return SynthesisResult(True, self.provider_id, request.output_path)
        finally:
            self.active_calls -= 1


def _normalizer(make_wav):
    def normalize(_source: Path, destination: Path) -> AudioInfo:
        make_wav(destination, duration=0.05)
        return AudioInfo("pcm_s16le", 48_000, 1, 0.05)

    return normalize


def _configured_project() -> DialogueProject:
    project = DialogueProject.new()
    for index, speaker in enumerate(project.speakers, start=1):
        update_speaker_tts(
            project,
            speaker.speaker_id,
            SpeakerTTSConfig(
                provider="batch-test",
                voice_id=f"voice-{index}",
                language="auto",
            ),
        )
    project.utterances = []
    return project


def _context(make_wav, tmp_path: Path):
    provider = RecordingProvider(make_wav)
    registry = ProviderRegistry((provider,))
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    cache = TTSCache(tmp_path / "tts-cache")
    return provider, registry, project_dir, cache


def _generate(
    project: DialogueProject,
    utterance_id: str,
    tmp_path: Path,
    project_dir: Path,
    registry: ProviderRegistry,
    cache: TTSCache,
    make_wav,
) -> None:
    generate_utterance(
        project,
        project_dir,
        utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
    )


def _batch(
    project: DialogueProject,
    tmp_path: Path,
    project_dir: Path,
    registry: ProviderRegistry,
    cache: TTSCache,
    make_wav,
    **kwargs,
):
    return generate_pending_utterances(
        project,
        project_dir,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
        **kwargs,
    )


def test_batch_selects_only_draft_dirty_in_dialogue_order_and_is_sequential(
    make_wav,
    tmp_path: Path,
) -> None:
    project = _configured_project()
    first = add_utterance(project, text="A DRAFT")
    ready = add_utterance(project, text="B READY")
    dirty = add_utterance(project, text="C original")
    human = add_utterance(project, text="D HUMAN")
    error = add_utterance(project, text="E ERROR")
    missing = add_utterance(project, text="F MISSING")
    last = add_utterance(project, text="G DRAFT")
    provider, registry, project_dir, cache = _context(make_wav, tmp_path)
    _generate(project, ready.utterance_id, tmp_path, project_dir, registry, cache, make_wav)
    _generate(project, dirty.utterance_id, tmp_path, project_dir, registry, cache, make_wav)
    update_utterance(project, dirty.utterance_id, text="C DIRTY")
    human_source = make_wav(tmp_path / "human.wav", duration=0.05)
    import_human_recording(
        project,
        project_dir,
        human.utterance_id,
        human_source,
        human_source.name,
    )
    error.status = "error"
    error.error_message = "fallo previo"
    error.last_synthesis_attempt = LastSynthesisAttempt(
        "error",
        utc_now(),
        None,
        "miss",
        error_code="previous_failure",
        error_message="fallo previo",
    )
    missing.status = "ready"
    missing.audio_relative_path = "audio/normalized/archivo-ausente.wav"
    human_before = deepcopy(human)
    error_before = deepcopy(error)
    provider.calls.clear()
    provider.max_active_calls = 0
    persisted: list[str] = []

    summary = pending_synthesis_summary(project, project_dir, registry)
    result = _batch(
        project,
        tmp_path,
        project_dir,
        registry,
        cache,
        make_wav,
        persist=lambda _project, utterance: persisted.append(utterance.utterance_id),
    )

    assert summary.pending == 3
    assert (summary.draft, summary.dirty, summary.ready) == (2, 1, 1)
    assert (summary.human, summary.error, summary.missing) == (1, 1, 1)
    assert [text for text, _model in provider.calls] == [
        "A DRAFT",
        "C DIRTY",
        "G DRAFT",
    ]
    assert persisted == [first.utterance_id, dirty.utterance_id, last.utterance_id]
    assert provider.max_active_calls == 1
    assert result.processed == result.generated == 3
    assert result.cache_hits == result.failed == 0
    assert [item.initial_lifecycle for item in result.items] == [
        UtteranceLifecycle.DRAFT,
        UtteranceLifecycle.DIRTY,
        UtteranceLifecycle.DRAFT,
    ]
    assert human == human_before
    assert error == error_before
    assert current_utterance_lifecycle(project, missing, project_dir, registry) is (
        UtteranceLifecycle.MISSING
    )


def test_batch_mixes_cache_hits_and_one_provider_call(make_wav, tmp_path: Path) -> None:
    project = _configured_project()
    seed = add_utterance(project, text="texto compartido")
    provider, registry, project_dir, cache = _context(make_wav, tmp_path)
    _generate(project, seed.utterance_id, tmp_path, project_dir, registry, cache, make_wav)
    cached_first = add_utterance(project, text="texto compartido")
    generated = add_utterance(project, text="texto único")
    cached_last = add_utterance(project, text="texto compartido")
    provider.calls.clear()

    result = _batch(project, tmp_path, project_dir, registry, cache, make_wav)

    assert result.processed == 3
    assert result.generated == 1
    assert result.cache_hits == 2
    assert result.failed == 0
    assert provider.calls == [("texto único", "voice-1")]
    assert [item.status for item in result.items] == [
        BatchSynthesisStatus.CACHE_HIT,
        BatchSynthesisStatus.GENERATED,
        BatchSynthesisStatus.CACHE_HIT,
    ]
    for utterance in (cached_first, generated, cached_last):
        assert (
            current_utterance_lifecycle(project, utterance, project_dir, registry)
            is UtteranceLifecycle.READY
        )


def test_failure_continues_and_dirty_audio_provenance_are_preserved(
    make_wav,
    tmp_path: Path,
) -> None:
    project = _configured_project()
    first = add_utterance(project, text="primera")
    dirty = add_utterance(project, text="audio anterior")
    last = add_utterance(project, text="tercera")
    provider, registry, project_dir, cache = _context(make_wav, tmp_path)
    _generate(project, dirty.utterance_id, tmp_path, project_dir, registry, cache, make_wav)
    old_path = dirty.audio_relative_path
    old_provenance = deepcopy(dirty.synthesis_provenance)
    update_utterance(project, dirty.utterance_id, text="fallará")
    provider.calls.clear()
    provider.fail_texts.add("fallará")

    result = _batch(project, tmp_path, project_dir, registry, cache, make_wav)

    assert [text for text, _model in provider.calls] == [
        "primera",
        "fallará",
        "tercera",
    ]
    assert result.processed == 3
    assert result.generated == 2
    assert result.failed == 1
    assert result.items[1].status is BatchSynthesisStatus.FAILED
    assert (
        current_utterance_lifecycle(project, first, project_dir, registry)
        is UtteranceLifecycle.READY
    )
    assert (
        current_utterance_lifecycle(project, last, project_dir, registry)
        is UtteranceLifecycle.READY
    )
    assert dirty.audio_relative_path == old_path
    assert dirty.synthesis_provenance == old_provenance
    assert dirty.last_synthesis_attempt is not None
    assert dirty.last_synthesis_attempt.status == "error"
    assert (
        current_utterance_lifecycle(project, dirty, project_dir, registry)
        is UtteranceLifecycle.DIRTY
    )


def test_invalid_direct_configuration_is_structured_and_does_not_block_next(
    make_wav,
    tmp_path: Path,
) -> None:
    project = _configured_project()
    project.speakers[0].tts = SpeakerTTSConfig(provider="batch-test", voice_id="", language="auto")
    invalid = add_utterance(
        project,
        speaker_id=project.speakers[0].speaker_id,
        text="sin voz",
    )
    valid = add_utterance(
        project,
        speaker_id=project.speakers[1].speaker_id,
        text="con voz",
    )
    provider, registry, project_dir, cache = _context(make_wav, tmp_path)

    result = _batch(project, tmp_path, project_dir, registry, cache, make_wav)

    assert result.processed == 2
    assert result.failed == 1
    assert result.generated == 1
    assert result.items[0].utterance_id == invalid.utterance_id
    assert result.items[0].status is BatchSynthesisStatus.FAILED
    assert result.items[0].error_code
    assert "model" in (result.items[0].error_message or "").lower()
    assert provider.calls == [("con voz", "voice-2")]
    assert project.speaker(invalid.speaker_id).tts_config.voice_id == ""
    assert (
        current_utterance_lifecycle(project, valid, project_dir, registry)
        is UtteranceLifecycle.READY
    )


def test_imported_script_uses_existing_direct_and_voice_profile_bindings(
    make_wav,
    tmp_path: Path,
) -> None:
    project = _configured_project()
    professor, ana = project.speakers
    update_speaker_tts(
        project,
        professor.speaker_id,
        SpeakerTTSConfig(provider="batch-test", voice_id="direct-a", language="auto"),
    )
    profile = VoiceProfile.create(
        "Ana vinculada",
        binding=VoiceBinding("batch-test", model_id="profile-b"),
    )
    add_voice_profile(project, profile)
    assign_speaker_voice_profile(project, ana.speaker_id, profile.profile_id)
    project.utterances = []
    parsed = parse_dialogue_script(
        """PROFESOR:
Uno

ANA:
Dos

PROFESOR:
Tres

ANA:
Cuatro
"""
    )
    imported = append_dialogue_script(
        project,
        parsed,
        DialogueSpeakerMapping(
            (
                CharacterSpeakerAssignment.existing("PROFESOR", professor.speaker_id),
                CharacterSpeakerAssignment.existing("ANA", ana.speaker_id),
            )
        ),
    )
    bindings_before = deepcopy(project.voice_profiles)
    provider, registry, project_dir, cache = _context(make_wav, tmp_path)
    assert all(
        current_utterance_lifecycle(project, item, project_dir, registry)
        is UtteranceLifecycle.DRAFT
        for item in project.utterances
    )

    result = _batch(project, tmp_path, project_dir, registry, cache, make_wav)

    assert result.processed == 4
    assert result.generated == 4
    assert [model_id for _text, model_id in provider.calls] == [
        "direct-a",
        "profile-b",
        "direct-a",
        "profile-b",
    ]
    assert project.voice_profiles == bindings_before
    assert imported.utterance_ids == tuple(item.utterance_id for item in project.utterances)
    assert project.schema_version == 4
    assert all(
        current_utterance_lifecycle(project, item, project_dir, registry)
        is UtteranceLifecycle.READY
        for item in project.utterances
    )


def test_external_stop_persists_completed_items_and_next_run_selects_remaining(
    make_wav,
    tmp_path: Path,
) -> None:
    project = _configured_project()
    texts = ["línea alfa", "línea beta", "línea gamma", "línea delta", "línea épsilon"]
    utterances = [add_utterance(project, text=text) for text in texts]
    provider, registry, project_dir, cache = _context(make_wav, tmp_path)
    persisted: list[str] = []

    def stop_after_three(_project: DialogueProject, utterance) -> None:
        persisted.append(utterance.utterance_id)
        if len(persisted) == 3:
            raise RuntimeError("cierre externo simulado")

    with pytest.raises(RuntimeError, match="externo simulado"):
        _batch(
            project,
            tmp_path,
            project_dir,
            registry,
            cache,
            make_wav,
            persist=stop_after_three,
        )

    assert persisted == [item.utterance_id for item in utterances[:3]]
    assert all(
        current_utterance_lifecycle(project, item, project_dir, registry)
        is UtteranceLifecycle.READY
        for item in utterances[:3]
    )
    assert all(
        current_utterance_lifecycle(project, item, project_dir, registry)
        is UtteranceLifecycle.DRAFT
        for item in utterances[3:]
    )

    resumed = _batch(project, tmp_path, project_dir, registry, cache, make_wav)

    assert resumed.lifecycle.ready == 3
    assert resumed.lifecycle.pending == 2
    assert resumed.processed == resumed.generated == 2
    assert [text for text, _model in provider.calls] == texts


def test_zero_pending_and_summary_never_call_synthesis(make_wav, tmp_path: Path) -> None:
    project = _configured_project()
    ready = add_utterance(project, text="lista")
    human = add_utterance(project, text="humana")
    provider, registry, project_dir, cache = _context(make_wav, tmp_path)
    _generate(project, ready.utterance_id, tmp_path, project_dir, registry, cache, make_wav)
    source = make_wav(tmp_path / "only-human.wav", duration=0.05)
    import_human_recording(
        project,
        project_dir,
        human.utterance_id,
        source,
        source.name,
    )
    provider.calls.clear()

    summary = pending_synthesis_summary(project, project_dir, registry)
    result = _batch(project, tmp_path, project_dir, registry, cache, make_wav)

    assert summary.pending == 0
    assert (summary.ready, summary.human) == (1, 1)
    assert result.processed == result.generated == result.cache_hits == result.failed == 0
    assert provider.calls == []
