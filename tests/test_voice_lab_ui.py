import json
from pathlib import Path

import pytest

pytest.importorskip("parselmouth")
pytest.importorskip("pedalboard")
pytest.importorskip("pyloudnorm")

import numpy as np
import soundfile as sf
from streamlit.testing.v1 import AppTest

import dialogue_studio.ui as ui
from dialogue_studio.audio import sha256_file
from dialogue_studio.models import DialogueProject
from dialogue_studio.paths import AppPaths
from dialogue_studio.storage import ProjectStore
from tests.test_app_contract import _button, _diagnostics


def test_voice_lab_workflow(monkeypatch, tmp_path: Path):
    paths = AppPaths(tmp_path / "Music")
    store = ProjectStore(paths)
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=False))
    project = DialogueProject.new()
    u = project.utterances[0]
    u.text = "¿Por qué cambia?"
    directory = store.save(project)
    u.audio_relative_path = "audio/normalized/dry.wav"
    source = directory / u.audio_relative_path
    sf.write(source, 0.2 * np.sin(np.arange(48000) * np.pi / 120), 48000)
    u.sha256 = sha256_file(source)
    u.status = "ready"
    u.duration_seconds = 1.0
    store.save(project, directory)
    app = AppTest.from_file("app.py", default_timeout=30)
    app.run()
    app.session_state["project"] = project
    app.session_state["project_dir"] = str(directory)
    app.toggle(key="lab-open").set_value(True).run()
    assert not app.exception
    next(e for e in app.selectbox if e.label == "Actuación").select("Curiosidad").run()
    _button(app, "Guardar actuación en el personaje").click().run()
    assert not app.exception
    assert store.load(directory).voice_profiles[0].lab.active == "Curiosidad"
    _button(app, "Fijar pausa").click().run()
    assert store.load(directory).utterances[0].pause_after_ms is not None
    _button(app, "Procesar y comparar").click().run()
    assert not app.exception
    assert app.session_state["lab-comparison"]["metrics"][0]["duration_s"] == 1.0
    _button(app, "Usar variante para exportar").click().run()
    assert not app.exception
    assert store.load(directory).utterances[0].lab_take is not None
    _button(app, "Restaurar audio original").click().run()
    assert store.load(directory).utterances[0].lab_take is None
    assert sha256_file(source) == u.sha256
    app.radio(key="lab-mode").set_value("Síntesis").run()
    assert not app.exception
    assert _button(app, "Generar muestra dirigida").disabled


def test_local_blind_panel_and_ratings(tmp_path, monkeypatch):
    from dialogue_studio.storage import atomic_write_text, deterministic_json

    paths = AppPaths(tmp_path / "Music")
    paths.ensure()
    monkeypatch.setattr(ui.AppPaths, "discover", classmethod(lambda cls: paths))
    monkeypatch.setattr(ui, "system_diagnostics", lambda: _diagnostics(tts_available=False))
    trials = {}
    for name, hz in [("A", 180), ("B*", 190)]:
        wav = tmp_path / f"{hz}.wav"
        sf.write(wav, 0.2 * np.sin(np.arange(48000) * np.pi * hz / 24000), 48000)
        trials[name] = {"path": str(wav), "sha256": sha256_file(wav)}
    ref = tmp_path / "anchor.wav"
    sf.write(ref, 0.2 * np.sin(np.arange(48000) * np.pi * 175 / 24000), 48000)
    anchor = {"path": str(ref), "sha256": sha256_file(ref)}
    folder = paths.root / "voice-lab"
    atomic_write_text(
        folder / "podcasts.json",
        deterministic_json(
            [
                dict(chapter="Test", role="Fórmula", model="Daniela", number=1, trials=trials),
                dict(
                    chapter="Test",
                    role="Respuesta",
                    model="Daniela",
                    number=2,
                    trials={"A": anchor},
                ),
            ]
        ),
    )
    app = AppTest.from_file("app.py", default_timeout=30).run()
    app.toggle(key="lab-open").set_value(True).run()
    app.radio(key="lab-mode").set_value("Escucha de podcasts").run()
    assert not app.exception
    levels = app.session_state["lab-comparison"]["levels"]
    assert abs(levels[0] - levels[1]) < 0.2
    assert not list(folder.glob("ratings/*.json"))
    for item in app.radio:
        if item.key and item.key.startswith("lab-") and item.key != "lab-mode":
            item.set_value(3)
    _button(app, "Registrar escucha local").click().run()
    assert not app.exception
    assert len(list(folder.glob("ratings/*.json"))) == 1
    vote = json.loads(next(folder.glob("ratings/*.json")).read_text())
    assert vote["context"]["number"] == 1
    assert vote["context"]["reference_sha256"] == anchor["sha256"]
    assert vote["sources"] == {label: entry["sha256"] for label, entry in trials.items()}
    assert sorted(vote["order"]) == ["A", "B*"]
    assert "path" not in vote["context"]
