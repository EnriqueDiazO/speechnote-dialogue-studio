from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

import dialogue_studio.service as service_module
from dialogue_studio.audio import AudioInfo
from dialogue_studio.audio_cache import TTSCache
from dialogue_studio.dialogue_script import (
    CharacterMatchStatus,
    CharacterSpeakerAssignment,
    DialogueScriptValidationError,
    DialogueSpeakerMapping,
    ScriptIssueCode,
    normalize_character_name,
    parse_dialogue_script,
    suggest_character_speaker_matches,
)
from dialogue_studio.human_recordings import import_human_recording
from dialogue_studio.lifecycle import UtteranceLifecycle, derive_utterance_lifecycle
from dialogue_studio.models import DialogueProject, SpeakerProfile, SpeakerTTSConfig
from dialogue_studio.service import (
    add_speaker,
    add_voice_profile,
    append_dialogue_script,
    assign_speaker_voice_profile,
    build_effective_synthesis_plan,
    generate_utterance,
    update_utterance,
)
from dialogue_studio.tts import (
    ProviderCapabilities,
    ProviderRegistry,
    ProviderState,
    ProviderStatus,
    SynthesisResult,
    TTSModelInfo,
)
from dialogue_studio.voice_profiles import VoiceBinding, VoiceProfile


class ScriptTestProvider:
    provider_id = "speechnote"
    display_name = "Script test provider"

    def __init__(self, make_wav=None) -> None:
        self.make_wav = make_wav
        self.calls = 0

    def get_status(self):
        return ProviderStatus(
            self.provider_id,
            True,
            ProviderState.AVAILABLE,
        )

    def get_capabilities(self, model_id=None):
        return ProviderCapabilities(model_selection=True)

    def list_models(self):
        return tuple(
            TTSModelInfo(model_id, model_id, self.provider_id)
            for model_id in ("voice-a", "voice-b")
        )

    def list_voices(self, model_id=None):
        return ()

    def list_languages(self, model_id=None):
        return ()

    def get_identity_options(self, request):
        return {"adapter": "script-test", "version": 1}

    def synthesize(self, request):
        self.calls += 1
        if self.make_wav is None:
            raise AssertionError("La importación no debe sintetizar")
        self.make_wav(request.output_path, duration=0.1)
        return SynthesisResult(True, self.provider_id, request.output_path)


def _mapping(**assignments: str) -> DialogueSpeakerMapping:
    return DialogueSpeakerMapping(
        tuple(
            CharacterSpeakerAssignment.existing(character, speaker_id)
            for character, speaker_id in assignments.items()
        )
    )


def _normalizer(make_wav):
    def normalize(_source, destination):
        make_wav(destination, duration=0.1)
        return AudioInfo("pcm_s16le", 48_000, 1, 0.1)

    return normalize


def test_parser_preserves_title_character_order_multiline_paragraphs_and_unicode() -> None:
    parsed = parse_dialogue_script(
        """# Redes neuronales — sesión 1

PROFESOR:
La idea es la siguiente: primero definimos f(x), θ y ∑.
Después analizamos P(A|B) → y.

Este párrafo sigue en la misma intervención.

Ana:
¿Entonces funciona con UTF-8, comillas \"así\" y símbolos $ ` & |?

 profesor :
Sí. # Esta línea forma parte del texto hablado.
"""
    )

    assert parsed.title == "Redes neuronales — sesión 1"
    assert parsed.characters == ("PROFESOR", "Ana")
    assert [turn.character for turn in parsed.turns] == ["PROFESOR", "Ana", "PROFESOR"]
    assert "\n\nEste párrafo" in parsed.turns[0].text
    assert "P(A|B) → y" in parsed.turns[0].text
    assert parsed.turns[2].text.endswith("# Esta línea forma parte del texto hablado.")


@pytest.mark.parametrize(
    "label",
    ["PROFESOR", "ESTUDIANTE 1", "DRA. MARTÍNEZ", "Dr. Rivera", "Narrador Principal"],
)
def test_parser_accepts_supported_character_labels(label: str) -> None:
    parsed = parse_dialogue_script(f"\n\n{label}:\nHola.\n\n")
    assert parsed.characters == (label,)
    assert parsed.turns[0].text == "Hola."


def test_parser_handles_300_turns_without_losing_order() -> None:
    source = "\n\n".join(
        f"{'ANA' if index % 2 else 'PROFESOR'}:\nTurno {index}"
        for index in range(350)
    )
    parsed = parse_dialogue_script(source)
    assert len(parsed.turns) == 350
    assert parsed.characters == ("PROFESOR", "ANA")
    assert parsed.turns[-1].text == "Turno 349"


def test_empty_script_reports_structured_line_error() -> None:
    with pytest.raises(DialogueScriptValidationError) as caught:
        parse_dialogue_script(" \n\t")
    assert len(caught.value.issues) == 1
    assert caught.value.issues[0].line_number == 1
    assert caught.value.issues[0].code is ScriptIssueCode.EMPTY_SCRIPT


@pytest.mark.parametrize(
    ("source", "expected_code", "expected_line"),
    [
        ("Texto sin etiquetas", ScriptIssueCode.NO_SPEAKER_LABELS, 1),
        ("Texto previo\n\nANA:\nHola", ScriptIssueCode.TEXT_BEFORE_SPEAKER, 1),
        ("ANA:\n\nPROFESOR:\nHola", ScriptIssueCode.EMPTY_UTTERANCE, 1),
        ("ANA?:\nHola", ScriptIssueCode.INVALID_LABEL, 1),
    ],
)
def test_invalid_scripts_report_reason_and_line(
    source: str,
    expected_code: ScriptIssueCode,
    expected_line: int,
) -> None:
    with pytest.raises(DialogueScriptValidationError) as caught:
        parse_dialogue_script(source)
    issue = next(item for item in caught.value.issues if item.code is expected_code)
    assert issue.line_number == expected_line
    assert issue.reason


def test_initial_comments_are_allowed_but_comments_inside_turn_are_spoken() -> None:
    parsed = parse_dialogue_script(
        "# Título\n# comentario inicial\n\nANA:\nPrimero.\n# no es comentario aquí"
    )
    assert parsed.title == "Título"
    assert parsed.turns[0].text == "Primero.\n# no es comentario aquí"


def test_character_normalization_and_auto_match_are_exact_only() -> None:
    project = DialogueProject.new()
    ana = add_speaker(project, "Ana")
    carlos = add_speaker(project, "Carlos")
    parsed = parse_dialogue_script("PROFESOR:\nUno\n\nANA:\nDos\n\nCARLOS:\nTres")
    suggestions = suggest_character_speaker_matches(parsed, project.speakers)
    by_character = {item.character: item for item in suggestions}

    assert normalize_character_name("  ProFeSoR   Principal  ") == "profesor principal"
    assert by_character["PROFESOR"].speaker_id == project.speakers[0].speaker_id
    assert by_character["ANA"].speaker_id == ana.speaker_id
    assert by_character["CARLOS"].speaker_id == carlos.speaker_id
    assert all(item.status is CharacterMatchStatus.MATCHED for item in suggestions)


def test_ambiguous_or_fuzzy_names_are_not_selected() -> None:
    speakers = (
        SpeakerProfile.create("Ana"),
        SpeakerProfile.create("ANA"),
        SpeakerProfile.create("Andrea"),
    )
    parsed = parse_dialogue_script("ana:\nUno\n\nAndre:\nDos")
    ana, andre = suggest_character_speaker_matches(parsed, speakers)
    assert ana.status is CharacterMatchStatus.AMBIGUOUS
    assert ana.speaker_id is None
    assert len(ana.candidate_speaker_ids) == 2
    assert andre.status is CharacterMatchStatus.UNMATCHED
    assert andre.speaker_id is None


def test_append_import_preserves_existing_turns_and_exact_speaker_order() -> None:
    project = DialogueProject.new()
    professor = project.speakers[0]
    ana = add_speaker(project, "Ana")
    original_ids = [item.utterance_id for item in project.utterances]
    parsed = parse_dialogue_script(
        "PROFESOR:\nUno.\n\nANA:\nDos.\n\nPROFESOR:\nTres."
    )

    result = append_dialogue_script(
        project,
        parsed,
        _mapping(PROFESOR=professor.speaker_id, ANA=ana.speaker_id),
    )

    assert len(result.utterance_ids) == 3
    assert [item.utterance_id for item in project.utterances[:1]] == original_ids
    assert [item.text for item in project.utterances[-3:]] == ["Uno.", "Dos.", "Tres."]
    assert [item.speaker_id for item in project.utterances[-3:]] == [
        professor.speaker_id,
        ana.speaker_id,
        professor.speaker_id,
    ]
    assert [item.order for item in project.utterances] == [1, 2, 3, 4]
    assert all(item.status == "draft" for item in project.utterances[-3:])
    assert all(item.tts_override is None for item in project.utterances[-3:])


def test_import_can_create_unconfigured_direct_speaker_only_on_confirmation() -> None:
    project = DialogueProject.new()
    parsed = parse_dialogue_script("CARLOS:\nHola.")
    before = project.to_dict()
    assignment = CharacterSpeakerAssignment.create("CARLOS", "Carlos")

    assert project.to_dict() == before
    result = append_dialogue_script(
        project,
        parsed,
        DialogueSpeakerMapping((assignment,)),
    )

    speaker = project.speaker(result.created_speaker_ids[0])
    assert speaker.name == "Carlos"
    assert speaker.voice_profile_id is None
    assert speaker.tts_config == SpeakerTTSConfig()
    assert project.utterances[-1].speaker_id == speaker.speaker_id


def test_incomplete_mapping_blocks_import_without_mutation() -> None:
    project = DialogueProject.new()
    parsed = parse_dialogue_script("PROFESOR:\nUno\n\nANA:\nDos")
    before = project.to_dict()
    with pytest.raises(ValueError, match="Falta asignar: ANA"):
        append_dialogue_script(
            project,
            parsed,
            _mapping(PROFESOR=project.speakers[0].speaker_id),
        )
    assert project.to_dict() == before


def test_creation_failure_leaves_no_partial_append(monkeypatch) -> None:
    project = DialogueProject.new()
    parsed = parse_dialogue_script("PROFESOR:\nUno\n\nPROFESOR:\nDos")
    before = project.to_dict()
    original = service_module._create_default_utterance
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("fallo simulado")
        return original(*args, **kwargs)

    monkeypatch.setattr(service_module, "_create_default_utterance", fail_second)
    with pytest.raises(RuntimeError, match="fallo simulado"):
        append_dialogue_script(
            project,
            parsed,
            _mapping(PROFESOR=project.speakers[0].speaker_id),
        )
    assert project.to_dict() == before


def test_import_preserves_voice_profile_and_direct_configuration(tmp_path: Path) -> None:
    project = DialogueProject.new()
    professor, ana = project.speakers
    profile = add_voice_profile(
        project,
        VoiceProfile.create(
            "Perfil A",
            binding=VoiceBinding("speechnote", model_id="voice-a"),
        ),
    )
    assign_speaker_voice_profile(project, professor.speaker_id, profile.profile_id)
    ana.tts = SpeakerTTSConfig(provider="speechnote", voice_id="voice-b")
    original_profile = deepcopy(profile)
    original_direct = deepcopy(ana.tts_config)
    parsed = parse_dialogue_script(
        "PROFESOR:\nUno\n\nANA:\nDos\n\nPROFESOR:\nTres\n\nANA:\nCuatro"
    )
    append_dialogue_script(
        project,
        parsed,
        _mapping(PROFESOR=professor.speaker_id, ANA=ana.speaker_id),
    )
    registry = ProviderRegistry((ScriptTestProvider(),))
    requests = [
        build_effective_synthesis_plan(
            project,
            utterance,
            tmp_path / f"{utterance.order}.wav",
            registry,
        ).request
        for utterance in project.utterances[-4:]
    ]

    assert [request.model_id for request in requests] == [
        "voice-a",
        "voice-b",
        "voice-a",
        "voice-b",
    ]
    assert project.voice_profile(profile.profile_id) == original_profile
    assert ana.tts_config == original_direct


def test_imported_turns_use_existing_lifecycle_cache_and_provenance(
    make_wav,
    tmp_path: Path,
) -> None:
    project = DialogueProject.new()
    speaker = project.speakers[0]
    speaker.tts = SpeakerTTSConfig(provider="speechnote", voice_id="voice-a")
    parsed = parse_dialogue_script("PROFESOR:\nBuenos días.\n\nPROFESOR:\nBuenos días.")
    result = append_dialogue_script(
        project,
        parsed,
        _mapping(PROFESOR=speaker.speaker_id),
    )
    imported = [
        next(item for item in project.utterances if item.utterance_id == utterance_id)
        for utterance_id in result.utterance_ids
    ]
    assert all(
        derive_utterance_lifecycle(item, None) is UtteranceLifecycle.DRAFT
        for item in imported
    )
    provider = ScriptTestProvider(make_wav)
    registry = ProviderRegistry((provider,))
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    cache = TTSCache(tmp_path / "cache")
    for utterance in imported:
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
    assert imported[0].synthesis_provenance is not None
    assert imported[1].synthesis_provenance is not None
    assert imported[1].last_synthesis_attempt.cache_status == "hit"  # type: ignore[union-attr]
    assert imported[0].synthesis_provenance.synthesis_key == (  # type: ignore[union-attr]
        imported[1].synthesis_provenance.synthesis_key  # type: ignore[union-attr]
    )
    current_key = imported[0].synthesis_provenance.synthesis_key  # type: ignore[union-attr]
    assert derive_utterance_lifecycle(
        imported[0], project_dir, current_key
    ) is UtteranceLifecycle.READY
    update_utterance(project, imported[0].utterance_id, text="Texto editado")
    assert derive_utterance_lifecycle(
        imported[0], project_dir, "otra-key"
    ) is UtteranceLifecycle.DIRTY


def test_import_append_does_not_change_existing_human_recording(
    make_wav,
    tmp_path: Path,
) -> None:
    project = DialogueProject.new()
    human = project.utterances[0]
    human.text = "Grabación existente"
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    source = make_wav(tmp_path / "human.wav")
    import_human_recording(
        project,
        project_dir,
        human.utterance_id,
        source,
        source.name,
    )
    before = deepcopy(human)
    parsed = parse_dialogue_script("PROFESOR:\nNueva intervención")

    append_dialogue_script(
        project,
        parsed,
        _mapping(PROFESOR=project.speakers[0].speaker_id),
    )

    assert project.utterances[0] == before
    assert derive_utterance_lifecycle(
        project.utterances[0], project_dir
    ) is UtteranceLifecycle.HUMAN
    assert len(project.utterances) == 2


def test_import_does_not_change_schema_or_script_title() -> None:
    project = DialogueProject.new("Proyecto existente")
    parsed = parse_dialogue_script("# Otro título\n\nPROFESOR:\nHola")
    append_dialogue_script(
        project,
        parsed,
        _mapping(PROFESOR=project.speakers[0].speaker_id),
    )
    assert project.schema_version == 4
    assert project.title == "Proyecto existente"
