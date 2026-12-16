"""Short paired probes for a formula, an acronym and a word confused by ASR."""

from __future__ import annotations

from dialogue_studio.audio import sha256_file
from dialogue_studio.kitten_client import DEFAULT_KITTEN_MODEL
from dialogue_studio.models import DialogueProject, SpeakerTTSConfig
from dialogue_studio.paths import AppPaths, safe_write_path
from dialogue_studio.storage import atomic_write_text, deterministic_json
from dialogue_studio.tts import create_provider_registry
from dialogue_studio.voice_lab.direction import reading, synthesize
from dialogue_studio.voice_lab.settings import PERFORMANCES

PROBES = (
    (
        "Fórmula",
        "N₂(t−1) representa el estado anterior.",
        "Ene sub dos de te menos uno representa el estado anterior.",
        "La neurona número dos, en el instante te menos uno, representa el estado anterior.",
    ),
    (
        "Ciclo",
        "¿Un ciclo puede cambiar la respuesta?",
        "¿Un ciclo puede cambiar la respuesta?",
        "¿Puede cambiar la respuesta cuando hay un ciclo en la red?",
    ),
    (
        "Sigla",
        "La IA usa redes neuronales.",
        "La i a usa redes neuronales.",
        "La inteligencia artificial usa redes neuronales.",
    ),
)


def main():
    paths = AppPaths.discover()
    project = DialogueProject.new()
    speaker = project.speakers[0]
    line = project.utterances[0]
    registry = create_provider_registry(paths.root)
    reports = []
    for provider, voice in (("speechnote", "es_piper_ar_daniela_high"), ("kitten", "Sofia")):
        speaker.tts = SpeakerTTSConfig(
            provider=provider,
            voice_id=voice,
            model_id=DEFAULT_KITTEN_MODEL if provider == "kitten" else None,
            language="es" if provider == "kitten" else "auto",
        )
        for name, display, a, b in PROBES:
            line.text = display
            trials = {}
            for key, text in (("A", a), ("B", b)):
                path = synthesize(paths, project, line, registry, text, PERFORMANCES["Neutralidad"])
                trials[key] = dict(path=str(path), sha256=sha256_file(path), expected=text)
            reports.append(
                dict(
                    role=f"{voice} · {name}",
                    original=a,
                    directed=b,
                    display=display,
                    automatic=reading(project, line, {}),
                    trials=trials,
                )
            )
            print(voice, name, flush=True)
    atomic_write_text(
        safe_write_path(paths.root, "voice-lab/diction.json"), deterministic_json(reports)
    )


if __name__ == "__main__":
    main()
