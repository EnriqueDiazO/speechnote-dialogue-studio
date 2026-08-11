from __future__ import annotations

from pathlib import Path

import pytest

from dialogue_studio.synthesis_identity import (
    UnsupportedIdentityValueError,
    build_synthesis_identity,
)
from dialogue_studio.tts import SamplingOptions, SynthesisRequest


def _request(**changes) -> SynthesisRequest:
    values = {
        "text": "Hola, mundo.\nLínea dos.",
        "output_path": Path("/tmp/a.wav"),
        "model_id": "model-a",
        "voice_id": "voice-a",
        "language": "es-MX",
        "speed": 1.0,
        "pitch": 0.0,
        "emotion": "neutral",
        "instruction_text": "Habla claramente",
        "sampling": SamplingOptions(seed=7, temperature=0.8, top_p=0.9),
        "execution_mode": "cuda",
    }
    values.update(changes)
    return SynthesisRequest(**values)


def test_identity_is_stable_and_ignores_output_path_and_external_metadata() -> None:
    first = build_synthesis_identity(
        "future",
        _request(output_path=Path("/one/project/utterance-a.wav")),
        provider_options={"nested": {"b": 2, "a": [1, True, None]}},
    )
    second = build_synthesis_identity(
        "future",
        _request(output_path=Path("/another/project/utterance-b.wav")),
        provider_options={"nested": {"a": (1, True, None), "b": 2}},
    )

    assert first.key == second.key
    assert first.payload == second.payload
    assert len(first.key) == 64
    assert "output_path" not in first.payload
    assert "utterance_id" not in first.payload


@pytest.mark.parametrize(
    ("change", "value"),
    [
        ("text", "Hola mundo"),
        ("model_id", "model-b"),
        ("voice_id", "voice-b"),
        ("language", "en-US"),
        ("speed", 1.0000001),
        ("pitch", 0.1),
        ("emotion", "happy"),
        ("instruction_text", "Susurra"),
        ("sampling", SamplingOptions(seed=8, temperature=0.8, top_p=0.9)),
        ("sampling", SamplingOptions(seed=7, temperature=0.81, top_p=0.9)),
        ("execution_mode", "cpu"),
    ],
)
def test_request_parameters_that_reach_provider_invalidate_identity(
    change: str,
    value: object,
) -> None:
    baseline = build_synthesis_identity("future", _request())
    changed = build_synthesis_identity("future", _request(**{change: value}))
    assert baseline.key != changed.key


def test_provider_and_provider_options_invalidate_identity() -> None:
    baseline = build_synthesis_identity("future", _request(), provider_options={"engine": 1})
    assert baseline.key != build_synthesis_identity("another", _request()).key
    assert baseline.key != build_synthesis_identity(
        "future", _request(), provider_options={"engine": 2}
    ).key


@pytest.mark.parametrize("invalid", [{"bad": object()}, {1: "non-string"}, {"bad": float("nan")}])
def test_unsupported_provider_option_fails_explicitly(invalid: object) -> None:
    with pytest.raises(UnsupportedIdentityValueError):
        build_synthesis_identity("future", _request(), provider_options=invalid)  # type: ignore[arg-type]

