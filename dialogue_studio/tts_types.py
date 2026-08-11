"""Dependency-light value types shared by domain models and TTS adapters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SamplingOptions:
    seed: int | None = None
    max_new_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None

    @property
    def has_non_seed_controls(self) -> bool:
        return any(
            value is not None
            for value in (
                self.max_new_tokens,
                self.temperature,
                self.top_p,
                self.top_k,
                self.repetition_penalty,
            )
        )

    def to_dict(self) -> dict[str, int | float]:
        values: tuple[tuple[str, int | float | None], ...] = (
            ("seed", self.seed),
            ("max_new_tokens", self.max_new_tokens),
            ("temperature", self.temperature),
            ("top_p", self.top_p),
            ("top_k", self.top_k),
            ("repetition_penalty", self.repetition_penalty),
        )
        return {name: value for name, value in values if value is not None}
