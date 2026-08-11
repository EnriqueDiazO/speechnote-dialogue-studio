from __future__ import annotations

from pathlib import Path

import pytest

from dialogue_studio.audio import AudioInfo
from dialogue_studio.audio_cache import TTSCache
from dialogue_studio.human_recordings import import_human_recording
from dialogue_studio.lifecycle import UtteranceLifecycle, derive_utterance_lifecycle
from dialogue_studio.models import DialogueProject, SpeakerTTSConfig
from dialogue_studio.service import (
    add_utterance,
    current_synthesis_identity,
    generate_utterance,
    update_speaker_tts,
    update_utterance,
)
from dialogue_studio.tts import (
    ProviderCapabilities,
    ProviderErrorCode,
    ProviderRegistry,
    ProviderSynthesisError,
    SynthesisRequest,
    SynthesisResult,
)


class FutureProvider:
    provider_id = "future"
    display_name = "Future Provider"

    def __init__(self, make_wav) -> None:
        self.make_wav = make_wav
        self.calls = 0
        self.fail = False

    def get_status(self):  # pragma: no cover - generation does not inspect health
        raise NotImplementedError

    def get_capabilities(self, model_id=None):
        return ProviderCapabilities(model_selection=True)

    def get_identity_options(self, request):
        return {"engine": "future-test", "revision": 1}

    def list_models(self):
        return ()

    def list_voices(self, model_id=None):
        return ()

    def list_languages(self, model_id=None):
        return ()

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        self.calls += 1
        if self.fail:
            return SynthesisResult(
                False,
                self.provider_id,
                error_code=ProviderErrorCode.SYNTHESIS_FAILED,
                message="fallo futuro controlado",
            )
        self.make_wav(request.output_path, duration=0.1)
        return SynthesisResult(True, self.provider_id, request.output_path)


def _normalizer(make_wav):
    def normalize(_source, destination):
        make_wav(destination, duration=0.1)
        return AudioInfo("pcm_s16le", 48_000, 1, 0.1)

    return normalize


def _setup(make_wav, tmp_path: Path):
    project = DialogueProject.new()
    project.speakers[0].tts_config.provider = "future"
    utterance = project.utterances[0]
    utterance.audio_source_kind = "future"
    utterance.text = "Buenos días."
    provider = FutureProvider(make_wav)
    registry = ProviderRegistry((provider,))
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    cache = TTSCache(tmp_path / "tts-cache")
    return project, utterance, provider, registry, project_dir, cache


def _identity(project, utterance, registry):
    return current_synthesis_identity(project, utterance, registry).key


def test_miss_current_reuse_and_force_regeneration(make_wav, tmp_path: Path) -> None:
    project, utterance, provider, registry, project_dir, cache = _setup(make_wav, tmp_path)
    assert derive_utterance_lifecycle(utterance, project_dir) is UtteranceLifecycle.DRAFT

    generate_utterance(
        project,
        project_dir,
        utterance.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
    )
    key = _identity(project, utterance, registry)
    assert provider.calls == 1
    assert utterance.last_synthesis_attempt.cache_status == "miss"  # type: ignore[union-attr]
    assert derive_utterance_lifecycle(utterance, project_dir, key) is UtteranceLifecycle.READY

    generate_utterance(
        project,
        project_dir,
        utterance.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
    )
    assert provider.calls == 1
    assert utterance.last_synthesis_attempt.cache_status == "current"  # type: ignore[union-attr]

    generate_utterance(
        project,
        project_dir,
        utterance.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
        force_regenerate=True,
    )
    assert provider.calls == 2
    assert utterance.last_synthesis_attempt.cache_status == "force"  # type: ignore[union-attr]


def test_two_utterances_share_cache_without_sharing_project_artifact(
    make_wav,
    tmp_path: Path,
) -> None:
    project, first, provider, registry, project_dir, cache = _setup(make_wav, tmp_path)
    second = add_utterance(project, first.speaker_id, first.text)
    second.audio_source_kind = "future"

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

    assert provider.calls == 1
    assert second.last_synthesis_attempt.cache_status == "hit"  # type: ignore[union-attr]
    assert first.audio_relative_path != second.audio_relative_path
    assert first.synthesis_provenance.synthesis_key == second.synthesis_provenance.synthesis_key  # type: ignore[union-attr]


def test_text_change_is_dirty_and_failed_regeneration_preserves_old_artifact(
    make_wav,
    tmp_path: Path,
) -> None:
    project, utterance, provider, registry, project_dir, cache = _setup(make_wav, tmp_path)
    generate_utterance(
        project,
        project_dir,
        utterance.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
    )
    old_path = utterance.audio_relative_path
    old_provenance = utterance.synthesis_provenance
    update_utterance(project, utterance.utterance_id, text="Buenos días a todos.")
    changed_key = _identity(project, utterance, registry)
    assert derive_utterance_lifecycle(
        utterance, project_dir, changed_key
    ) is UtteranceLifecycle.DIRTY
    provider.fail = True

    with pytest.raises(ProviderSynthesisError):
        generate_utterance(
            project,
            project_dir,
            utterance.utterance_id,
            tmp_path,
            provider_registry=registry,
            normalizer=_normalizer(make_wav),
            cache=cache,
        )

    assert utterance.audio_relative_path == old_path
    assert (project_dir / old_path).is_file()  # type: ignore[arg-type]
    assert utterance.synthesis_provenance == old_provenance
    assert utterance.last_synthesis_attempt.status == "error"  # type: ignore[union-attr]
    assert derive_utterance_lifecycle(
        utterance, project_dir, changed_key
    ) is UtteranceLifecycle.DIRTY
    assert cache.lookup(changed_key) is None


def test_corrupt_cache_entry_becomes_miss_and_is_repaired(make_wav, tmp_path: Path) -> None:
    project, first, provider, registry, project_dir, cache = _setup(make_wav, tmp_path)
    generate_utterance(
        project,
        project_dir,
        first.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
    )
    key = first.synthesis_provenance.synthesis_key  # type: ignore[union-attr]
    cache.lookup(key).audio_path.write_bytes(b"invalid")  # type: ignore[union-attr]
    second = add_utterance(project, first.speaker_id, first.text)
    second.audio_source_kind = "future"

    generate_utterance(
        project,
        project_dir,
        second.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
    )

    assert provider.calls == 2
    assert cache.lookup(key) is not None
    assert second.last_synthesis_attempt.cache_status == "miss"  # type: ignore[union-attr]


def test_missing_artifact_is_never_ready(make_wav, tmp_path: Path) -> None:
    project, utterance, provider, registry, project_dir, cache = _setup(make_wav, tmp_path)
    generate_utterance(
        project,
        project_dir,
        utterance.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
    )
    key = _identity(project, utterance, registry)
    (project_dir / utterance.audio_relative_path).unlink()  # type: ignore[arg-type]

    assert derive_utterance_lifecycle(
        utterance, project_dir, key
    ) is UtteranceLifecycle.MISSING


def test_effective_pronunciation_and_model_changes_invalidate_only_request_identity(
    make_wav,
    tmp_path: Path,
) -> None:
    project, utterance, _provider, registry, project_dir, cache = _setup(make_wav, tmp_path)
    utterance.manual_spoken_text_override = "lectura uno"
    first_key = _identity(project, utterance, registry)
    utterance.manual_spoken_text_override = "lectura dos"
    second_key = _identity(project, utterance, registry)
    assert first_key != second_key

    utterance.manual_spoken_text_override = None
    generate_utterance(
        project,
        project_dir,
        utterance.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
    )
    alternate = FutureProvider(make_wav)
    alternate.provider_id = "alternate"
    registry.register(alternate)
    original_model = project.speaker(utterance.speaker_id).tts_config.voice_id
    update_speaker_tts(
        project,
        utterance.speaker_id,
        SpeakerTTSConfig(provider="alternate", voice_id=original_model, language="auto"),
    )
    provider_key = _identity(project, utterance, registry)
    assert derive_utterance_lifecycle(
        utterance, project_dir, provider_key
    ) is UtteranceLifecycle.DIRTY
    update_speaker_tts(
        project,
        utterance.speaker_id,
        SpeakerTTSConfig(provider="alternate", voice_id="another-model", language="auto"),
    )
    assert _identity(project, utterance, registry) != provider_key


def test_processing_failure_preserves_previous_artifact_and_provenance(
    make_wav,
    tmp_path: Path,
) -> None:
    project, utterance, _provider, registry, project_dir, cache = _setup(make_wav, tmp_path)
    generate_utterance(
        project,
        project_dir,
        utterance.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
    )
    old_path = utterance.audio_relative_path
    old_provenance = utterance.synthesis_provenance
    update_utterance(project, utterance.utterance_id, text="Texto nuevo no cacheado")

    def fail_processing(_source, _destination):
        raise RuntimeError("fallo de procesamiento")

    with pytest.raises(RuntimeError, match="procesamiento"):
        generate_utterance(
            project,
            project_dir,
            utterance.utterance_id,
            tmp_path,
            provider_registry=registry,
            normalizer=fail_processing,
            cache=cache,
        )

    assert utterance.audio_relative_path == old_path
    assert utterance.synthesis_provenance == old_provenance
    assert (project_dir / old_path).is_file()  # type: ignore[arg-type]


def test_cache_store_failure_does_not_block_valid_project_artifact(
    make_wav,
    tmp_path: Path,
) -> None:
    class StoreFailingCache(TTSCache):
        def store(self, *args, **kwargs):
            raise OSError("cache read-only")

    project, utterance, provider, registry, project_dir, _cache = _setup(make_wav, tmp_path)
    cache = StoreFailingCache(tmp_path / "failing-cache")

    generate_utterance(
        project,
        project_dir,
        utterance.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
    )

    key = _identity(project, utterance, registry)
    assert provider.calls == 1
    assert derive_utterance_lifecycle(utterance, project_dir, key) is UtteranceLifecycle.READY
    assert cache.lookup(key) is None


def test_human_audio_is_human_and_never_touches_tts_cache(make_wav, tmp_path: Path) -> None:
    project = DialogueProject.new()
    utterance = project.utterances[0]
    utterance.text = "Grabación humana"
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "human.wav")
    cache = TTSCache(tmp_path / "cache")
    import_human_recording(project, project_dir, utterance.utterance_id, source, source.name)

    assert derive_utterance_lifecycle(
        utterance, project_dir
    ) is UtteranceLifecycle.HUMAN
    assert cache.clear() == 0


def test_v2_synthesized_audio_migrates_to_dirty_without_synthesis(
    make_wav,
    tmp_path: Path,
) -> None:
    project = DialogueProject.new()
    utterance = project.utterances[0]
    relative = "audio/normalized/legacy.wav"
    project_dir = tmp_path / "project"
    make_wav(project_dir / relative)
    utterance.audio_relative_path = relative
    utterance.status = "ready"
    data = project.to_dict()
    data["schema_version"] = 2
    data["utterances"][0].pop("synthesis_provenance", None)
    data["utterances"][0].pop("last_synthesis_attempt", None)

    migrated = DialogueProject.from_dict(data)

    assert migrated.schema_version == 3
    assert migrated.utterances[0].status == "stale"
    assert migrated.utterances[0].audio_relative_path == relative
    assert derive_utterance_lifecycle(
        migrated.utterances[0], project_dir
    ) is UtteranceLifecycle.DIRTY


def test_provenance_roundtrip_preserves_ready_lifecycle(make_wav, tmp_path: Path) -> None:
    project, utterance, _provider, registry, project_dir, cache = _setup(make_wav, tmp_path)
    generate_utterance(
        project,
        project_dir,
        utterance.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
    )
    reopened = DialogueProject.from_dict(project.to_dict())
    reopened_utterance = reopened.utterances[0]
    key = _identity(reopened, reopened_utterance, registry)

    assert reopened_utterance.synthesis_provenance == utterance.synthesis_provenance
    assert derive_utterance_lifecycle(
        reopened_utterance, project_dir, key
    ) is UtteranceLifecycle.READY


def test_roundtrip_combines_synthesized_human_and_draft_lifecycles(
    make_wav,
    tmp_path: Path,
) -> None:
    project, synthesized, _provider, registry, project_dir, cache = _setup(
        make_wav, tmp_path
    )
    generate_utterance(
        project,
        project_dir,
        synthesized.utterance_id,
        tmp_path,
        provider_registry=registry,
        normalizer=_normalizer(make_wav),
        cache=cache,
    )
    human = add_utterance(project, synthesized.speaker_id, "Audio humano")
    source = make_wav(tmp_path / "roundtrip-human.wav")
    import_human_recording(project, project_dir, human.utterance_id, source, source.name)
    draft = add_utterance(project, synthesized.speaker_id, "Aún sin audio")
    draft.audio_source_kind = "future"

    reopened = DialogueProject.from_dict(project.to_dict())
    reopened_synthesized, reopened_human, reopened_draft = reopened.utterances
    key = _identity(reopened, reopened_synthesized, registry)

    assert derive_utterance_lifecycle(
        reopened_synthesized, project_dir, key
    ) is UtteranceLifecycle.READY
    assert derive_utterance_lifecycle(
        reopened_human, project_dir
    ) is UtteranceLifecycle.HUMAN
    assert derive_utterance_lifecycle(
        reopened_draft, project_dir
    ) is UtteranceLifecycle.DRAFT
