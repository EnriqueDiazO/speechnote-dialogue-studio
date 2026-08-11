from __future__ import annotations

from pathlib import Path

import pytest

from dialogue_studio.audio import sha256_file
from dialogue_studio.audio_cache import TTSCache

KEY = "ab" + "1" * 62


def test_cache_store_lookup_and_atomic_materialization(make_wav, tmp_path: Path) -> None:
    source = make_wav(tmp_path / "source.wav", duration=0.12)
    cache = TTSCache(tmp_path / "cache")

    stored = cache.store(KEY, source, generated_at="2026-08-10T12:00:00+00:00")
    found = cache.lookup(KEY)
    destination = tmp_path / "project" / "audio" / "normalized" / "copy.wav"
    assert found == stored

    info = cache.materialize(found, destination)  # type: ignore[arg-type]

    assert info.is_master_format
    assert sha256_file(destination) == stored.audio_sha256
    assert destination != stored.audio_path


@pytest.mark.parametrize("payload", [b"", b"not a wav"])
def test_empty_or_corrupt_entry_is_removed(payload: bytes, tmp_path: Path) -> None:
    cache = TTSCache(tmp_path / "cache")
    audio, sidecar = cache._paths(KEY)  # noqa: SLF001 - deliberate corruption fixture
    audio.parent.mkdir(parents=True)
    audio.write_bytes(payload)
    sidecar.write_text("{}", encoding="utf-8")

    assert cache.lookup(KEY) is None
    assert not audio.exists()
    assert not sidecar.exists()


def test_hash_mismatch_is_corruption(make_wav, tmp_path: Path) -> None:
    cache = TTSCache(tmp_path / "cache")
    source = make_wav(tmp_path / "source.wav")
    entry = cache.store(KEY, source, generated_at="now")
    entry.audio_path.write_bytes(b"RIFFcorruptWAVE")

    assert cache.lookup(KEY) is None


def test_remove_and_clear_accept_only_valid_content_keys(make_wav, tmp_path: Path) -> None:
    cache = TTSCache(tmp_path / "cache")
    source = make_wav(tmp_path / "source.wav")
    cache.store(KEY, source, generated_at="now")

    with pytest.raises(ValueError):
        cache.remove("../../outside")
    assert cache.clear() == 1
    assert cache.lookup(KEY) is None

