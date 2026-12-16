"""Meaning-aware phrasing and cached, isolated provider takes."""

from __future__ import annotations

import hashlib
import re
import tempfile
from dataclasses import replace
from pathlib import Path

from ..audio import concatenate_waves
from ..audio_cache import TTSCache
from ..models import DialogueProject, Utterance, UtteranceTTSOverride, utc_now
from ..paths import AppPaths
from ..pronunciation.models import PronunciationRule
from ..service import (
    effective_pronunciation_result,
    generate_utterance,
    resolve_effective_voice_binding,
)
from ..storage import deterministic_json
from ..synthesis import GLOBAL_SYNTHESIS_COORDINATOR
from ..tts import ProviderRegistry
from .settings import Performance

PAUSES = {
    "Pregunta abierta": 540,
    "Pregunta cerrada": 380,
    "Respuesta": 230,
    "Confirmación breve": 140,
    "Fórmula": 510,
    "Analogía": 360,
    "Explicación": 310,
    "Cambio de tema": 650,
}


def function(text: str) -> str:
    s = text.casefold().strip()
    if s.endswith("?"):
        return (
            "Pregunta abierta"
            if re.search(r"\b(qué|por qué|cómo|cuándo|cuál|cuáles|dónde|quién|cuánto)\b", s)
            else "Pregunta cerrada"
        )
    if re.search(r"[=∑∫]|\b(menos|al cuadrado|sub|ecuación|igual a)\b", s):
        return "Fórmula"
    if re.search(r"\b(imagina|imaginemos|como si|parecido a|supongamos)\b", s):
        return "Analogía"
    if len(s.split()) <= 4:
        return "Confirmación breve"
    if re.match(r"(sí|no|porque|exactamente|así es)\b", s):
        return "Respuesta"
    return "Explicación"


def pause_after(role: str, performance: Performance, *, change_speaker: bool = True) -> int:
    return round(PAUSES[role] * (1 if change_speaker else 0.8) / performance.rate)


def reading(project, utterance, dictionary, global_rules=()):
    """Use Studio's protected math segments, lexicon and explicit manual precedence."""
    rules = [
        PronunciationRule.create(
            scope="utterance",
            language="*",
            kind="literal",
            pattern=term,
            replacement=value,
            priority=100,
            case_sensitive=True,
        )
        for term, value in dictionary.items()
    ]
    temp = replace(utterance, utterance_rules=[*utterance.utterance_rules, *rules])
    return effective_pronunciation_result(project, temp, global_rules=global_rules).spoken_text


def phrases(text: str, performance: Performance) -> list[str]:
    # A blank line marks an intentional boundary. Never split decimal points or initials.
    if not text.strip():
        raise ValueError("La locución está vacía")
    if not performance.phrase_ms:
        return [text.strip()]
    parts = re.split(r"\n\s*\n|(?<=[?!])\s+(?=[¿¡A-ZÁÉÍÓÚ])|(?<=:)\s+(?=[¿¡])", text)
    return [part.strip() for part in parts if part.strip()]


def synthesize(
    paths: AppPaths,
    project: DialogueProject,
    utterance: Utterance,
    registry: ProviderRegistry,
    text: str,
    performance: Performance,
    *,
    cpu_confirmed=False,
    session="lab",
) -> Path:
    """Render only the spoken copy. Isolate lifecycle, project rules and all temporary files."""
    if utterance.audio_source_kind == "human_recording":
        raise ValueError("Una grabación humana no se resintetiza")
    binding = resolve_effective_voice_binding(project, utterance, registry).binding
    caps = registry.get(binding.provider_id).get_capabilities(binding.model_id)
    override = utterance.tts_override or UtteranceTTSOverride()
    if caps.speed_control:
        override = replace(override, speed=(binding.speed or 1.0) * performance.rate)
    if caps.instruct_control and performance.instruction:
        override = replace(override, instruction_text=performance.instruction)
    override.validate()
    cache = TTSCache(paths.tts_cache)
    clips = []
    keys = []
    paths.ensure()
    with (
        tempfile.TemporaryDirectory(dir=paths.temporary) as tmp,
        GLOBAL_SYNTHESIS_COORDINATOR.track("voice-lab", Path(tmp), session),
    ):
        for i, part in enumerate(phrases(text, performance), 1):
            line = Utterance.create(i, utterance.speaker_id, utterance.text)
            line.tts_override = None if override.is_empty else override
            line.manual_spoken_text_override = part
            preview = replace(project, utterances=[line])
            generate_utterance(
                preview,
                Path(tmp),
                line.utterance_id,
                paths.root,
                provider_registry=registry,
                cache=cache,
                execution_mode="cpu" if cpu_confirmed and caps.requires_gpu else "default",
                confirm_cpu_fallback=cpu_confirmed and caps.requires_gpu,
            )
            entry = cache.lookup(line.audio_fingerprint)
            if entry is None:
                raise RuntimeError("No se pudo verificar la muestra en caché")
            clips.append(entry.audio_path)
            keys.append(entry.audio_sha256)
        if len(clips) == 1:
            return clips[0]
        cache = TTSCache(paths.cache / "lab-phrases")
        key = hashlib.sha256(deterministic_json([keys, performance.phrase_ms]).encode()).hexdigest()
        entry = cache.lookup(key)
        if entry is None:
            result = Path(tmp) / "phrases.wav"
            concatenate_waves(clips, result, performance.phrase_ms)
            entry = cache.store(key, result, generated_at=utc_now())
        return entry.audio_path
