"""Small deterministic helpers shared by stages."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

IDENTIFIER_RE = re.compile(r"[^a-zA-Z0-9_]")


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_seed(*parts: str, base: int = 0) -> int:
    payload = "\0".join((str(base), *parts)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63 - 1)


def import_symbol(spec: str) -> Callable[..., Any]:
    if ":" not in spec:
        raise ValueError(f"import path must use 'module:symbol': {spec!r}")
    module_name, symbol_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    value = getattr(module, symbol_name)
    if not callable(value):
        raise TypeError(f"imported symbol is not callable: {spec}")
    return value


def safe_float(value: float | int | None) -> float | None:
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def sanitize_identifier(value: str) -> str:
    result = IDENTIFIER_RE.sub("_", value)
    if not result or result[0].isdigit():
        result = f"ext_{result}"
    return result


def ensure_within(path: Path, root: Path, *, label: str) -> Path:
    resolved = path.resolve()
    root_resolved = root.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"{label} escapes allowed directory: {path}")
    return resolved
