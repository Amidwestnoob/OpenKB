"""Materialize closed conversation windows as immutable source documents."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterable, Sequence

from openkb.conversation.manifest import (
    Manifest,
    ManifestConflictError,
    _document_set_sha256,
    _load_manifest_unlocked,
    _save_manifest_unlocked,
)
from openkb.conversation.models import (
    ConversationTurn,
    ConversationWindow,
    DocumentRef,
    TruncationResult,
    WindowRecord,
    utc_timestamp,
)
from openkb.locks import atomic_write_bytes, kb_ingest_lock

TextHook = Callable[[str], str]


class OversizeTurnError(ValueError):
    """Raised when one turn cannot fit the requested limits."""


class DuplicateTurnError(ValueError):
    """Raised when one turn identity has conflicting fields."""


def clean_text(text: str, hooks: Iterable[TextHook] = ()) -> str:
    """Normalize line endings, remove NUL characters, and run pure hooks."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    for hook in hooks:
        cleaned = hook(cleaned)
        if not isinstance(cleaned, str):
            raise TypeError("cleaning hooks must return strings")
    return cleaned


def truncate_with_digest(text: str, max_chars: int) -> TruncationResult:
    """Keep the text edges and record the digest of the omitted middle."""
    if max_chars < 0:
        raise ValueError("max_chars must not be negative")
    original_count = len(text)
    if original_count <= max_chars:
        omitted = ""
        return TruncationResult(
            text=text,
            original_char_count=original_count,
            omitted_middle_sha256=hashlib.sha256(omitted.encode("utf-8")).hexdigest(),
            omitted_middle_char_count=0,
        )
    head_count = max_chars // 2
    tail_count = max_chars - head_count
    tail_start = original_count - tail_count
    omitted = text[head_count:tail_start]
    return TruncationResult(
        text=text[:head_count] + text[tail_start:],
        original_char_count=original_count,
        omitted_middle_sha256=hashlib.sha256(omitted.encode("utf-8")).hexdigest(),
        omitted_middle_char_count=len(omitted),
    )


def deduplicate_turns(turns: Iterable[ConversationTurn]) -> tuple[ConversationTurn, ...]:
    """Deduplicate turns and preserve caller order for equal UTC times."""
    unique: dict[tuple[str, str], tuple[int, ConversationTurn]] = {}
    for position, turn in enumerate(turns):
        old = unique.get(turn.identity)
        if old is not None:
            if old[1].canonical_fields != turn.canonical_fields:
                raise DuplicateTurnError(
                    f"turn identity has conflicting fields: {turn.conversation_id}/{turn.turn_id}"
                )
            continue
        unique[turn.identity] = (position, turn)
    return tuple(
        turn
        for _, turn in sorted(
            unique.values(),
            key=lambda item: (utc_timestamp(item[1].timestamp), item[0]),
        )
    )


def _field(name: str, value: str | int) -> str:
    return f"{name}: {json.dumps(value, ensure_ascii=False)}"


def render_document(
    window: ConversationWindow,
    turns: Sequence[ConversationTurn],
    *,
    segment_index: int,
    segment_count: int,
) -> bytes:
    """Render one deterministic source document."""
    lines = [
        "# Conversation source document",
        "",
        _field("window_id", window.window_id),
        _field("source_id", window.source_id),
        _field("created_at", window.created_at),
        _field("segment_index", segment_index),
        _field("segment_count", segment_count),
        "",
        "## Evidence rules",
        "",
        "- The caller closed the window before materialization.",
        "- Each turn remains one evidence unit.",
        "- The caller supplied the authority and source anchor values.",
        "- The source document is a read-only projection of caller evidence.",
    ]
    for turn in turns:
        lines.extend(
            [
                "",
                f"## Turn {turn.turn_id}",
                "",
                _field("turn_id", turn.turn_id),
                _field("speaker", turn.speaker),
                _field("authority", turn.authority),
                _field("timestamp", turn.timestamp),
                _field("source_anchor", turn.source_anchor),
                "text:",
                turn.text,
            ]
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _rendered_char_count(
    window: ConversationWindow,
    turns: Sequence[ConversationTurn],
    *,
    segment_index: int,
    segment_count: int,
) -> int:
    return len(
        render_document(
            window,
            turns,
            segment_index=segment_index,
            segment_count=segment_count,
        ).decode("utf-8")
    )


def _require_complete_split(
    turns: Sequence[ConversationTurn],
    segments: Sequence[Sequence[ConversationTurn]],
) -> None:
    expected = tuple(turn.identity for turn in turns)
    actual = tuple(turn.identity for segment in segments for turn in segment)
    if actual != expected:
        raise RuntimeError("split turn coverage does not match the ordered input")


def split_turns(
    turns: Sequence[ConversationTurn],
    *,
    window: ConversationWindow,
    max_turn_chars: int,
    max_document_chars: int,
) -> tuple[tuple[ConversationTurn, ...], ...]:
    """Split at turn boundaries and limit final rendered document characters."""
    if max_turn_chars <= 0 or max_document_chars <= 0:
        raise ValueError("materialization limits must be positive")
    if not turns:
        empty_segments: tuple[tuple[ConversationTurn, ...], ...] = ()
        _require_complete_split(turns, empty_segments)
        return empty_segments
    for turn in turns:
        if len(turn.text) > max_turn_chars:
            raise OversizeTurnError(f"turn exceeds max_turn_chars: {turn.turn_id}")

    segments: list[tuple[ConversationTurn, ...]] = []
    current: list[ConversationTurn] = []
    count_hint = len(turns)
    for turn in turns:
        candidate = [*current, turn]
        segment_index = len(segments) + 1
        if (
            _rendered_char_count(
                window,
                candidate,
                segment_index=segment_index,
                segment_count=count_hint,
            )
            <= max_document_chars
        ):
            current = candidate
            continue
        if current:
            segments.append(tuple(current))
            current = [turn]
            segment_index = len(segments) + 1
        else:
            current = [turn]
        if (
            _rendered_char_count(
                window,
                current,
                segment_index=segment_index,
                segment_count=count_hint,
            )
            > max_document_chars
        ):
            raise OversizeTurnError(f"turn cannot fit the rendered document limit: {turn.turn_id}")
    if current:
        segments.append(tuple(current))
    result = tuple(segments)
    _require_complete_split(turns, result)
    return result


def _path_token(value: str) -> str:
    prefix = re.sub(r"[^A-Za-z0-9._-]", "_", value).strip(".")[:48] or "value"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return f"{prefix}-{digest}"


def _window_sha256(window: ConversationWindow, turns: Sequence[ConversationTurn]) -> str:
    payload = {
        "source_id": window.source_id,
        "window_id": window.window_id,
        "created_at": window.created_at,
        "closed": window.closed,
        "turns": [
            {
                "conversation_id": turn.conversation_id,
                "turn_id": turn.turn_id,
                "speaker": turn.speaker,
                "authority": turn.authority,
                "timestamp": turn.timestamp,
                "text": turn.text,
                "source_anchor": turn.source_anchor,
            }
            for turn in turns
        ],
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _window_record(
    window: ConversationWindow,
    window_sha256: str,
    documents: Sequence[DocumentRef],
) -> WindowRecord:
    ordered = sorted(documents, key=lambda ref: ref.relative_path)
    return WindowRecord(
        source_id=window.source_id,
        window_id=window.window_id,
        created_at=window.created_at,
        window_sha256=window_sha256,
        materialization_sha256=_document_set_sha256(ordered),
        document_paths=tuple(ref.relative_path for ref in ordered),
        document_hashes=tuple(ref.content_sha256 for ref in ordered),
    )


def _refs_and_bytes(
    window: ConversationWindow,
    segments: Sequence[Sequence[ConversationTurn]],
    *,
    max_document_chars: int,
    directory: str = "conversations",
) -> tuple[tuple[DocumentRef, bytes], ...]:
    segment_count = len(segments)
    rendered: list[tuple[Sequence[ConversationTurn], bytes, str]] = []
    for index, turns in enumerate(segments, start=1):
        content = render_document(
            window,
            turns,
            segment_index=index,
            segment_count=segment_count,
        )
        if len(content.decode("utf-8")) > max_document_chars:
            raise OversizeTurnError("rendered document exceeds max_document_chars")
        rendered.append((turns, content, hashlib.sha256(content).hexdigest()))

    base = Path(directory)
    if directory == "recovery" and rendered:
        generation_payload = json.dumps(
            [digest for _, _, digest in rendered],
            separators=(",", ":"),
        ).encode("utf-8")
        base /= hashlib.sha256(generation_payload).hexdigest()

    result: list[tuple[DocumentRef, bytes]] = []
    for index, (turns, content, digest) in enumerate(rendered, start=1):
        relative = (
            base
            / _path_token(window.source_id)
            / _path_token(window.window_id)
            / f"segment-{index:04d}-of-{segment_count:04d}.md"
        ).as_posix()
        result.append(
            (
                DocumentRef(
                    relative_path=relative,
                    content_sha256=digest,
                    window_id=window.window_id,
                    source_id=window.source_id,
                    created_at=window.created_at,
                    segment_index=index,
                    segment_count=segment_count,
                    turn_ids=tuple(turn.turn_id for turn in turns),
                    turn_identities=tuple(turn.identity for turn in turns),
                ),
                content,
            )
        )
    return tuple(result)


def _write_documents_unlocked(
    root: Path,
    documents: Sequence[tuple[DocumentRef, bytes]],
    window_record: WindowRecord,
    *,
    manifest_filename: str,
    replace_paths: Iterable[str] = (),
    allow_window_replacement: bool = False,
) -> Manifest:
    current = _load_manifest_unlocked(root, manifest_filename)
    current_windows = {record.identity: record for record in current.windows}
    old_window = current_windows.get(window_record.identity)
    if old_window is None and allow_window_replacement:
        raise ManifestConflictError("recovery cannot find the closed window record")
    if old_window is not None:
        if allow_window_replacement:
            if old_window.window_sha256 != window_record.window_sha256:
                raise ManifestConflictError(
                    "closed window bytes conflict with the stored fingerprint"
                )
        elif old_window != window_record:
            raise ManifestConflictError("closed window replay changes bytes or the segment set")

    removed = set(replace_paths)
    refs_by_path = {
        ref.relative_path: ref for ref in current.documents if ref.relative_path not in removed
    }
    removed_refs = [ref for ref in current.documents if ref.relative_path in removed]
    if any(ref.content_sha256 in current.completed_hashes for ref in removed_refs):
        raise ManifestConflictError("recovery cannot replace a compiled document")

    root_resolved = root.resolve()
    for ref, content in documents:
        path = (root_resolved / ref.relative_path).resolve()
        if not path.is_relative_to(root_resolved):
            raise ValueError("document path escapes the materialization root")
        if hashlib.sha256(content).hexdigest() != ref.content_sha256:
            raise ValueError("document hash does not match rendered bytes")
        old = refs_by_path.get(ref.relative_path)
        if old is not None and old != ref:
            raise ManifestConflictError(
                f"document path has conflicting metadata: {ref.relative_path}"
            )
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != ref.content_sha256:
            raise ManifestConflictError(f"document replay has different bytes: {ref.relative_path}")

    for ref, content in documents:
        path = root_resolved / ref.relative_path
        if not path.exists():
            atomic_write_bytes(path, content)
        refs_by_path[ref.relative_path] = ref

    current_windows[window_record.identity] = window_record
    merged = Manifest(
        documents=tuple(sorted(refs_by_path.values(), key=lambda ref: ref.relative_path)),
        windows=tuple(sorted(current_windows.values(), key=lambda record: record.identity)),
        completed_hashes=current.completed_hashes,
        compile_receipts=current.compile_receipts,
    )
    _save_manifest_unlocked(root, merged, manifest_filename)
    return merged


def materialize_window(
    window: ConversationWindow,
    output_dir: Path | str,
    *,
    max_turn_chars: int,
    max_document_chars: int,
    hooks: Iterable[TextHook] = (),
    manifest_filename: str = "manifest.json",
) -> tuple[DocumentRef, ...]:
    """Materialize one closed window exactly once."""
    if not window.closed:
        raise ValueError("only closed windows can be materialized")
    root = Path(output_dir)
    cleaned = tuple(
        replace(turn, text=clean_text(turn.text, hooks)) for turn in deduplicate_turns(window.turns)
    )
    segments = split_turns(
        cleaned,
        window=window,
        max_turn_chars=max_turn_chars,
        max_document_chars=max_document_chars,
    )
    documents = _refs_and_bytes(
        window,
        segments,
        max_document_chars=max_document_chars,
    )
    refs = tuple(ref for ref, _ in documents)
    record = _window_record(window, _window_sha256(window, cleaned), refs)
    root.mkdir(parents=True, exist_ok=True)
    with kb_ingest_lock(root / ".openkb"):
        _write_documents_unlocked(
            root,
            documents,
            record,
            manifest_filename=manifest_filename,
        )
    return refs


def _prune_empty_parents(path: Path, stop: Path) -> None:
    current = path
    while current != stop and current.is_relative_to(stop):
        try:
            current.rmdir()
        except OSError:
            return
        current = current.parent


def recover_uncompiled(
    window: ConversationWindow,
    output_dir: Path | str,
    *,
    max_turn_chars: int,
    max_document_chars: int,
    recovery_max_document_chars: int,
    hooks: Iterable[TextHook] = (),
    manifest_filename: str = "manifest.json",
) -> tuple[DocumentRef, ...]:
    """Replace only uncompiled documents with documents that use a smaller limit."""
    if not window.closed:
        raise ValueError("only closed windows can be recovered")
    if recovery_max_document_chars <= 0 or recovery_max_document_chars >= max_document_chars:
        raise ValueError("recovery_max_document_chars must be smaller than max_document_chars")
    root = Path(output_dir)
    cleaned = tuple(
        replace(turn, text=clean_text(turn.text, hooks)) for turn in deduplicate_turns(window.turns)
    )
    window_sha256 = _window_sha256(window, cleaned)
    root_resolved = root.resolve()
    with kb_ingest_lock(root / ".openkb"):
        manifest = _load_manifest_unlocked(root, manifest_filename)
        identity = (window.source_id, window.window_id)
        stored_record = next(
            (record for record in manifest.windows if record.identity == identity), None
        )
        if stored_record is None:
            raise ManifestConflictError("recovery cannot find the closed window record")
        if stored_record.window_sha256 != window_sha256:
            raise ManifestConflictError("closed window bytes conflict with the stored fingerprint")
        completed = set(manifest.completed_hashes)
        active_refs = [
            ref for ref in manifest.documents if (ref.source_id, ref.window_id) == identity
        ]
        pending = [ref for ref in active_refs if ref.content_sha256 not in completed]
        if not pending:
            return ()
        pending_identities = {
            turn_identity for ref in pending for turn_identity in ref.turn_identities
        }
        turns = tuple(turn for turn in cleaned if turn.identity in pending_identities)
        if {turn.identity for turn in turns} != pending_identities:
            raise ManifestConflictError("recovery input does not match pending turn identities")
        segments = split_turns(
            turns,
            window=window,
            max_turn_chars=max_turn_chars,
            max_document_chars=recovery_max_document_chars,
        )
        documents = _refs_and_bytes(
            window,
            segments,
            max_document_chars=recovery_max_document_chars,
            directory="recovery",
        )
        new_refs = tuple(ref for ref, _ in documents)
        retained = [ref for ref in active_refs if ref.content_sha256 in completed]
        new_record = _window_record(window, window_sha256, [*retained, *new_refs])
        replaced_paths = {ref.relative_path for ref in pending}
        _write_documents_unlocked(
            root,
            documents,
            new_record,
            manifest_filename=manifest_filename,
            replace_paths=replaced_paths,
            allow_window_replacement=True,
        )

        new_paths = {ref.relative_path for ref in new_refs}
        for ref in pending:
            if ref.relative_path in new_paths:
                continue
            if ref.content_sha256 in completed:
                raise ManifestConflictError("recovery cannot remove a compiled document")
            stale_path = (root_resolved / ref.relative_path).resolve()
            if not stale_path.is_relative_to(root_resolved):
                raise ManifestConflictError("stale document path escapes the materialization root")
            stale_path.unlink(missing_ok=True)
            _prune_empty_parents(stale_path.parent, root_resolved)
        return new_refs


materialize = materialize_window
recover = recover_uncompiled
