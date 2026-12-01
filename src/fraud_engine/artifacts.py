"""Model artifact loading: one entry point for every servable model type.

Artifacts are JSON files tagged with ``model_type``. :func:`load_model` picks the right
pure-Python class, so ``FRE_MODEL_PATH`` and ``FRE_SHADOW_MODEL_PATH`` accept either a
logistic baseline or a gradient-boosted tree ensemble without extra configuration (a GBT
candidate can be shadowed against a live logistic model, and vice versa).

Integrity pinning: ``load_model(path, expected_sha256=...)`` hashes the exact bytes it is
about to parse and refuses to load on a mismatch (:class:`ArtifactIntegrityError`). The
file is read once, so the bytes checked are the bytes served (no check-then-reopen race).
Training prints the digest of every artifact it writes; pin it with ``FRE_MODEL_SHA256`` /
``FRE_SHADOW_MODEL_SHA256`` so a swapped, truncated or stale file fails startup instead of
silently scoring traffic.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from .model import LogisticBaseline
from .trees import MODEL_TYPE as GBT_MODEL_TYPE
from .trees import GradientBoostedTrees

LOGISTIC_MODEL_TYPE = "logistic_regression"

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


class ArtifactIntegrityError(ValueError):
    """A model artifact's SHA-256 digest does not match the pinned value."""


def normalize_sha256(value: str) -> str:
    """Validate a hex SHA-256 digest and return it lower-cased.

    Accepts an optional ``sha256:`` prefix (as printed by ``sha256sum``-style tooling and
    container registries). Raises ``ValueError`` on anything that is not 64 hex chars.
    """
    digest = value.strip().lower()
    if digest.startswith("sha256:"):
        digest = digest[len("sha256:") :]
    if not _SHA256_HEX.fullmatch(digest):
        raise ValueError("expected a SHA-256 digest: 64 hexadecimal characters")
    return digest


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hex SHA-256 of a file's bytes (what ``FRE_MODEL_SHA256`` must be set to)."""
    return sha256_bytes(Path(path).read_bytes())


class ScoringModel(Protocol):
    """What the engine needs from a model: a probability and additive explanations."""

    kind: str
    version: str
    metadata: dict[str, Any]

    def predict_proba(self, features: Mapping[str, float]) -> float: ...

    def explain(
        self, features: Mapping[str, float], top_k: int = 5
    ) -> tuple[float, list[tuple[str, float, float]]]: ...

    def to_dict(self) -> dict[str, Any]: ...

    def save(self, path: str | Path) -> None: ...


def model_from_dict(d: Mapping[str, Any]) -> ScoringModel:
    # Artifacts written before model_type existed are logistic baselines.
    model_type = d.get("model_type", LOGISTIC_MODEL_TYPE)
    if model_type == LOGISTIC_MODEL_TYPE:
        return LogisticBaseline.from_dict(d)
    if model_type == GBT_MODEL_TYPE:
        return GradientBoostedTrees.from_dict(d)
    raise ValueError(f"Unsupported model_type: {model_type!r}")


def load_model(path: str | Path, expected_sha256: str | None = None) -> ScoringModel:
    """Load and validate any supported model artifact.

    With ``expected_sha256``, the file's digest must match before anything is parsed;
    otherwise :class:`ArtifactIntegrityError` is raised (the message names both digests,
    which are not secret, but never echoes file content).
    """
    model, _ = load_model_verified(path, expected_sha256)
    return model


def load_model_verified(
    path: str | Path, expected_sha256: str | None = None
) -> tuple[ScoringModel, str]:
    """Like :func:`load_model`, also returning the SHA-256 of the bytes that were loaded."""
    data = Path(path).read_bytes()
    actual = sha256_bytes(data)
    if expected_sha256 is not None:
        expected = normalize_sha256(expected_sha256)
        if not hmac.compare_digest(actual, expected):
            raise ArtifactIntegrityError(
                f"model artifact {Path(path).name!r} has sha256 {actual}, expected {expected}"
            )
    return model_from_dict(json.loads(data.decode("utf-8"))), actual
