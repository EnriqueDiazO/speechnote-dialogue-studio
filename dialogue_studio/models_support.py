"""Tiny validation primitives shared by persisted domain model modules."""

from __future__ import annotations

import re

PROVIDER_ID_PATTERN = re.compile(r"[a-z][a-z0-9_-]*")


def is_valid_provider_id(provider_id: str) -> bool:
    return bool(PROVIDER_ID_PATTERN.fullmatch(provider_id))
