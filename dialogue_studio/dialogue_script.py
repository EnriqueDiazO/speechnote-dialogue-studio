"""Pure parser and conservative speaker matching for pasted dialogue scripts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .models import SpeakerProfile


class ScriptIssueCode(str, Enum):
    EMPTY_SCRIPT = "empty_script"
    NO_SPEAKER_LABELS = "no_speaker_labels"
    TEXT_BEFORE_SPEAKER = "text_before_speaker"
    EMPTY_UTTERANCE = "empty_utterance"
    INVALID_LABEL = "invalid_label"


@dataclass(frozen=True)
class ScriptIssue:
    line_number: int
    code: ScriptIssueCode
    reason: str


class DialogueScriptValidationError(ValueError):
    """One or more line-addressable script validation failures."""

    def __init__(self, issues: tuple[ScriptIssue, ...]) -> None:
        if not issues:
            raise ValueError("DialogueScriptValidationError necesita al menos un error")
        self.issues = issues
        summary = "; ".join(
            f"línea {issue.line_number}: {issue.reason}" for issue in issues
        )
        super().__init__(summary)


@dataclass(frozen=True)
class DialogueTurn:
    character: str
    text: str
    line_number: int


@dataclass(frozen=True)
class ParsedDialogueScript:
    title: str | None
    characters: tuple[str, ...]
    turns: tuple[DialogueTurn, ...]


class CharacterMatchStatus(str, Enum):
    MATCHED = "matched"
    UNMATCHED = "unmatched"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class CharacterSpeakerMatch:
    character: str
    status: CharacterMatchStatus
    speaker_id: str | None = None
    candidate_speaker_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CharacterSpeakerAssignment:
    character: str
    speaker_id: str | None = None
    create_new: bool = False
    new_speaker_name: str | None = None

    @classmethod
    def existing(cls, character: str, speaker_id: str) -> CharacterSpeakerAssignment:
        return cls(character=character, speaker_id=speaker_id)

    @classmethod
    def create(
        cls,
        character: str,
        speaker_name: str | None = None,
    ) -> CharacterSpeakerAssignment:
        return cls(
            character=character,
            create_new=True,
            new_speaker_name=speaker_name or character,
        )


@dataclass(frozen=True)
class DialogueSpeakerMapping:
    assignments: tuple[CharacterSpeakerAssignment, ...]


def normalize_character_name(value: str) -> str:
    """Conservative comparison key without changing any visible stored name."""

    return " ".join(value.strip().casefold().split())


def _valid_label(label: str) -> bool:
    if not label or len(label) > 80 or not any(character.isalpha() for character in label):
        return False
    return all(
        character.isalnum() or character in " ._-'’"
        for character in label
    )


def _trim_turn_lines(lines: list[str]) -> str:
    start = 0
    end = len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return "\n".join(lines[start:end]).strip()


def parse_dialogue_script(source: str) -> ParsedDialogueScript:
    """Parse the canonical standalone ``SPEAKER:`` line format in one linear pass."""

    if not source.strip():
        raise DialogueScriptValidationError(
            (
                ScriptIssue(
                    1,
                    ScriptIssueCode.EMPTY_SCRIPT,
                    "el guion está vacío",
                ),
            )
        )

    lines = source.splitlines()
    if lines:
        lines[0] = lines[0].lstrip("\ufeff")
    title: str | None = None
    issues: list[ScriptIssue] = []
    turns: list[DialogueTurn] = []
    characters: list[str] = []
    canonical_labels: dict[str, str] = {}
    current_character: str | None = None
    current_line_number = 0
    current_text: list[str] = []
    label_count = 0

    def finish_turn() -> None:
        nonlocal current_character, current_line_number, current_text
        if current_character is None:
            return
        text = _trim_turn_lines(current_text)
        if not text:
            issues.append(
                ScriptIssue(
                    current_line_number,
                    ScriptIssueCode.EMPTY_UTTERANCE,
                    f'el personaje "{current_character}" no tiene texto',
                )
            )
        else:
            turns.append(DialogueTurn(current_character, text, current_line_number))
        current_character = None
        current_line_number = 0
        current_text = []

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.rstrip()
        stripped = line.strip()
        if current_character is None and label_count == 0:
            if not stripped:
                continue
            if stripped.startswith("#"):
                if title is None:
                    candidate_title = stripped[1:].strip()
                    title = candidate_title or None
                continue

        if stripped.endswith(":"):
            label = stripped[:-1].strip()
            if not _valid_label(label):
                issues.append(
                    ScriptIssue(
                        line_number,
                        ScriptIssueCode.INVALID_LABEL,
                        "la etiqueta de personaje no es válida",
                    )
                )
                continue
            finish_turn()
            label_count += 1
            normalized = normalize_character_name(label)
            canonical = canonical_labels.get(normalized)
            if canonical is None:
                canonical = label
                canonical_labels[normalized] = canonical
                characters.append(canonical)
            current_character = canonical
            current_line_number = line_number
            current_text = []
            continue

        if current_character is None:
            if stripped:
                issues.append(
                    ScriptIssue(
                        line_number,
                        ScriptIssueCode.TEXT_BEFORE_SPEAKER,
                        "hay texto antes de la primera etiqueta de personaje",
                    )
                )
            continue
        current_text.append(line)

    finish_turn()
    if label_count == 0:
        issues.append(
            ScriptIssue(
                next(
                    (
                        index
                        for index, line in enumerate(lines, start=1)
                        if line.strip() and not line.strip().startswith("#")
                    ),
                    1,
                ),
                ScriptIssueCode.NO_SPEAKER_LABELS,
                "no se encontró ninguna etiqueta de personaje",
            )
        )
    if issues:
        raise DialogueScriptValidationError(tuple(issues))
    return ParsedDialogueScript(title, tuple(characters), tuple(turns))


def suggest_character_speaker_matches(
    script: ParsedDialogueScript,
    speakers: list[SpeakerProfile] | tuple[SpeakerProfile, ...],
) -> tuple[CharacterSpeakerMatch, ...]:
    """Suggest only unique normalized-name equality; never use fuzzy matching."""

    by_name: dict[str, list[str]] = {}
    for speaker in speakers:
        by_name.setdefault(normalize_character_name(speaker.name), []).append(
            speaker.speaker_id
        )
    suggestions: list[CharacterSpeakerMatch] = []
    for character in script.characters:
        candidates = tuple(by_name.get(normalize_character_name(character), ()))
        if len(candidates) == 1:
            suggestions.append(
                CharacterSpeakerMatch(
                    character,
                    CharacterMatchStatus.MATCHED,
                    speaker_id=candidates[0],
                    candidate_speaker_ids=candidates,
                )
            )
        elif len(candidates) > 1:
            suggestions.append(
                CharacterSpeakerMatch(
                    character,
                    CharacterMatchStatus.AMBIGUOUS,
                    candidate_speaker_ids=candidates,
                )
            )
        else:
            suggestions.append(
                CharacterSpeakerMatch(character, CharacterMatchStatus.UNMATCHED)
            )
    return tuple(suggestions)
