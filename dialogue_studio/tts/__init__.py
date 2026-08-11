"""Public provider contracts, adapters and explicit default registry."""

from __future__ import annotations

from pathlib import Path

from .base import (
    ProviderCapabilities,
    ProviderErrorCode,
    ProviderState,
    ProviderStatus,
    ProviderSynthesisError,
    SamplingOptions,
    SynthesisRequest,
    SynthesisResult,
    TTSLanguageInfo,
    TTSModelInfo,
    TTSProvider,
    TTSVoiceInfo,
)
from .qwen_provider import QwenProvider, QwenSynthesizer
from .registry import ProviderRegistry, UnknownProviderError
from .speechnote_provider import SpeechNoteProvider, SpeechNoteSynthesizer


def create_provider_registry(
    controlled_root: Path,
    *,
    speechnote_synthesizer: SpeechNoteSynthesizer | None = None,
    qwen_synthesizer: QwenSynthesizer | None = None,
) -> ProviderRegistry:
    """Register the recommended local provider first, then the optional Qwen backend."""

    speech = (
        SpeechNoteProvider(controlled_root)
        if speechnote_synthesizer is None
        else SpeechNoteProvider(controlled_root, synthesizer=speechnote_synthesizer)
    )
    qwen = (
        QwenProvider(controlled_root)
        if qwen_synthesizer is None
        else QwenProvider(
            controlled_root,
            synthesizer=qwen_synthesizer,
            discover_backend=False,
        )
    )
    return ProviderRegistry((speech, qwen))


__all__ = [
    "ProviderCapabilities",
    "ProviderErrorCode",
    "ProviderRegistry",
    "ProviderSynthesisError",
    "ProviderState",
    "ProviderStatus",
    "QwenProvider",
    "SamplingOptions",
    "SpeechNoteProvider",
    "SynthesisRequest",
    "SynthesisResult",
    "TTSLanguageInfo",
    "TTSModelInfo",
    "TTSProvider",
    "TTSVoiceInfo",
    "UnknownProviderError",
    "create_provider_registry",
]
