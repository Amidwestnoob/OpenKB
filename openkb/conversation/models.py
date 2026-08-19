"""Typed records for closed conversation materialization."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import PurePosixPath

from openkb.claims import AUTHORITY_ROLES

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_sha256(value: str, field_name: str = "SHA-256") -> str:
    """Return a valid lowercase SHA-256 value."""
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{field_name} must be 64 lowercase hexadecimal characters")
    return value


def utc_timestamp(value: str, field_name: str = "timestamp") -> datetime:
    """Parse one ISO timestamp and normalize it to UTC."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO timestamp")
    candidate = value.strip()
    normalized = candidate[:-1] + "+00:00" if candidate.endswith("Z") else candidate
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid ISO timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must include a UTC offset")
    return parsed.astimezone(timezone.utc)


def _validate_relative_path(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("relative_path must be a non-empty relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError("relative_path must stay below the materialization root")
    return value


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """One caller-supplied conversation turn."""

    conversation_id: str
    turn_id: str
    speaker: str
    authority: str
    timestamp: str
    text: str
    source_anchor: str

    def __post_init__(self) -> None:
        for name in ("conversation_id", "turn_id", "speaker", "source_anchor"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        utc_timestamp(self.timestamp)
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")
        if self.authority not in AUTHORITY_ROLES:
            raise ValueError(f"authority must be one of {sorted(AUTHORITY_ROLES)}")

    @property
    def identity(self) -> tuple[str, str]:
        """Return the stable identity for this turn."""
        return self.conversation_id, self.turn_id

    @property
    def canonical_fields(self) -> tuple[str, ...]:
        """Return fields used to compare duplicate turn identities."""
        return (
            self.conversation_id,
            self.turn_id,
            self.speaker,
            self.authority,
            self.timestamp,
            self.text,
            self.source_anchor,
        )


@dataclass(frozen=True, slots=True)
class ConversationWindow:
    """A caller-defined conversation window."""

    window_id: str
    source_id: str
    created_at: str
    closed: bool
    turns: tuple[ConversationTurn, ...]

    def __post_init__(self) -> None:
        for name in ("window_id", "source_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        utc_timestamp(self.created_at, "created_at")
        if not isinstance(self.closed, bool):
            raise TypeError("closed must be a boolean")
        turns = tuple(self.turns)
        if any(not isinstance(turn, ConversationTurn) for turn in turns):
            raise TypeError("turns must contain ConversationTurn values")
        object.__setattr__(self, "turns", turns)


@dataclass(frozen=True, slots=True)
class DocumentRef:
    """Metadata for one immutable materialized document."""

    relative_path: str
    content_sha256: str
    window_id: str
    source_id: str
    created_at: str
    segment_index: int
    segment_count: int
    turn_ids: tuple[str, ...]
    turn_identities: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _validate_relative_path(self.relative_path)
        validate_sha256(self.content_sha256, "content_sha256")
        for name in ("window_id", "source_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        utc_timestamp(self.created_at, "created_at")
        if self.segment_index < 1 or self.segment_count < 1:
            raise ValueError("segment indexes must be positive")
        if self.segment_index > self.segment_count:
            raise ValueError("segment_index cannot exceed segment_count")
        turn_ids = tuple(self.turn_ids)
        identities = tuple(tuple(identity) for identity in self.turn_identities)
        if any(not isinstance(turn_id, str) or not turn_id for turn_id in turn_ids):
            raise ValueError("turn_ids must contain non-empty strings")
        if len(identities) != len(turn_ids):
            raise ValueError("turn_identities must match turn_ids")
        for turn_id, identity in zip(turn_ids, identities):
            if len(identity) != 2 or any(
                not isinstance(value, str) or not value for value in identity
            ):
                raise ValueError("each turn identity must contain two non-empty strings")
            if identity[1] != turn_id:
                raise ValueError("each turn identity must match its turn ID")
        object.__setattr__(self, "turn_ids", turn_ids)
        object.__setattr__(self, "turn_identities", identities)


@dataclass(frozen=True, slots=True)
class WindowRecord:
    """Immutable identity and active document set for one closed window."""

    source_id: str
    window_id: str
    created_at: str
    window_sha256: str
    materialization_sha256: str
    document_paths: tuple[str, ...]
    document_hashes: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("source_id", "window_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        utc_timestamp(self.created_at, "created_at")
        validate_sha256(self.window_sha256, "window_sha256")
        validate_sha256(self.materialization_sha256, "materialization_sha256")
        paths = tuple(self.document_paths)
        hashes = tuple(self.document_hashes)
        if len(paths) != len(hashes):
            raise ValueError("window document paths and hashes must have the same length")
        for path in paths:
            _validate_relative_path(path)
        for digest in hashes:
            validate_sha256(digest, "document_hash")
        object.__setattr__(self, "document_paths", paths)
        object.__setattr__(self, "document_hashes", hashes)

    @property
    def identity(self) -> tuple[str, str]:
        """Return the stable identity for this window."""
        return self.source_id, self.window_id


@dataclass(frozen=True, slots=True)
class CompileReceiptMetadata:
    """Optional public metadata for one completed compile operation."""

    compiled_at: str
    duration_seconds: float | None = None
    result_sha256: str | None = None

    def __post_init__(self) -> None:
        utc_timestamp(self.compiled_at, "compiled_at")
        if self.duration_seconds is not None:
            if (
                isinstance(self.duration_seconds, bool)
                or not isinstance(self.duration_seconds, (int, float))
                or not math.isfinite(self.duration_seconds)
                or self.duration_seconds < 0
            ):
                raise ValueError("duration_seconds must be a finite non-negative number")
            object.__setattr__(self, "duration_seconds", float(self.duration_seconds))
        if self.result_sha256 is not None:
            validate_sha256(self.result_sha256, "result_sha256")


@dataclass(frozen=True, slots=True)
class CompileReceipt:
    """Compile metadata stored by document content hash."""

    content_sha256: str
    metadata: CompileReceiptMetadata

    def __post_init__(self) -> None:
        validate_sha256(self.content_sha256, "content_sha256")
        if not isinstance(self.metadata, CompileReceiptMetadata):
            raise TypeError("metadata must be CompileReceiptMetadata")


@dataclass(frozen=True, slots=True)
class TruncationResult:
    """Result of an explicit middle truncation."""

    text: str
    original_char_count: int
    omitted_middle_sha256: str
    omitted_middle_char_count: int

    def __post_init__(self) -> None:
        validate_sha256(self.omitted_middle_sha256, "omitted_middle_sha256")

    @property
    def omitted_middle_digest(self) -> str:
        """Return the omitted-middle digest with a descriptive alias."""
        return self.omitted_middle_sha256
