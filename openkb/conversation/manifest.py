"""Replay-safe manifests for conversation source documents."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from openkb.conversation.models import (
    CompileReceipt,
    CompileReceiptMetadata,
    DocumentRef,
    WindowRecord,
    utc_timestamp,
    validate_sha256,
)
from openkb.locks import atomic_write_text, kb_ingest_lock, kb_read_lock

MANIFEST_FILENAME = "manifest.json"


class ManifestError(ValueError):
    """Base error for invalid or conflicting manifest state."""


class ManifestConflictError(ManifestError):
    """Raised when immutable manifest state conflicts with new input."""


def _document_set_sha256(documents: Iterable[DocumentRef]) -> str:
    """Return a deterministic hash for one active document set."""
    ordered = sorted(documents, key=lambda ref: ref.relative_path)
    payload = [
        {
            "relative_path": ref.relative_path,
            "content_sha256": ref.content_sha256,
            "turn_identities": [list(identity) for identity in ref.turn_identities],
        }
        for ref in ordered
    ]
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class Manifest:
    """The manifest state for one materialization root."""

    documents: tuple[DocumentRef, ...] = ()
    windows: tuple[WindowRecord, ...] = ()
    completed_hashes: tuple[str, ...] = ()
    compile_receipts: tuple[CompileReceipt, ...] = ()
    version: int = 1

    def __post_init__(self) -> None:
        documents = tuple(self.documents)
        windows = tuple(self.windows)
        completed = tuple(self.completed_hashes)
        receipts = tuple(self.compile_receipts)
        if self.version != 1:
            raise ManifestError("manifest version is not supported")
        if len({ref.relative_path for ref in documents}) != len(documents):
            raise ManifestError("manifest contains duplicate document paths")
        if len({record.identity for record in windows}) != len(windows):
            raise ManifestError("manifest contains duplicate window records")
        known_hashes = {ref.content_sha256 for ref in documents}
        if len(set(completed)) != len(completed):
            raise ManifestError("manifest contains duplicate completed hashes")
        for digest in completed:
            validate_sha256(digest, "completed hash")
        if not set(completed).issubset(known_hashes):
            raise ManifestError("manifest contains an unknown completed hash")
        if len({receipt.content_sha256 for receipt in receipts}) != len(receipts):
            raise ManifestError("manifest contains duplicate compile receipts")
        if not {receipt.content_sha256 for receipt in receipts}.issubset(set(completed)):
            raise ManifestError("manifest contains a receipt for an incomplete hash")

        documents_by_window: dict[tuple[str, str], list[DocumentRef]] = {}
        for ref in documents:
            documents_by_window.setdefault((ref.source_id, ref.window_id), []).append(ref)
        windows_by_identity = {record.identity: record for record in windows}
        if set(documents_by_window) - set(windows_by_identity):
            raise ManifestError("manifest document has no window record")
        for identity, record in windows_by_identity.items():
            refs = sorted(documents_by_window.get(identity, []), key=lambda ref: ref.relative_path)
            if any(ref.created_at != record.created_at for ref in refs):
                raise ManifestError("manifest window creation times conflict")
            if tuple(ref.relative_path for ref in refs) != record.document_paths:
                raise ManifestError("manifest window document paths conflict")
            if tuple(ref.content_sha256 for ref in refs) != record.document_hashes:
                raise ManifestError("manifest window document hashes conflict")
            if _document_set_sha256(refs) != record.materialization_sha256:
                raise ManifestError("manifest window materialization hash conflicts")

        object.__setattr__(self, "documents", documents)
        object.__setattr__(self, "windows", windows)
        object.__setattr__(self, "completed_hashes", completed)
        object.__setattr__(self, "compile_receipts", receipts)


def manifest_path(root: Path | str, filename: str = MANIFEST_FILENAME) -> Path:
    """Return the manifest path below *root*."""
    path = Path(root) / filename
    if Path(filename).is_absolute() or ".." in Path(filename).parts:
        raise ValueError("manifest filename must stay below the materialization root")
    return path


def _lock_dir(root: Path | str) -> Path:
    return Path(root) / ".openkb"


def _required_str(item: dict, key: str) -> str:
    value = item.get(key)
    if not isinstance(value, str):
        raise ManifestError(f"manifest field must be a string: {key}")
    return value


def _required_int(item: dict, key: str) -> int:
    value = item.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"manifest field must be an integer: {key}")
    return value


def _parse_document(item: object) -> DocumentRef:
    if not isinstance(item, dict):
        raise ManifestError("manifest document entry is not an object")
    turn_ids = item.get("turn_ids")
    identities = item.get("turn_identities")
    if not isinstance(turn_ids, list) or any(not isinstance(value, str) for value in turn_ids):
        raise ManifestError("manifest turn_ids is invalid")
    if not isinstance(identities, list):
        raise ManifestError("manifest turn_identities is invalid")
    parsed_identities: list[tuple[str, str]] = []
    for identity in identities:
        if (
            not isinstance(identity, list)
            or len(identity) != 2
            or any(not isinstance(value, str) for value in identity)
        ):
            raise ManifestError("manifest turn identity is invalid")
        parsed_identities.append((identity[0], identity[1]))
    try:
        return DocumentRef(
            relative_path=_required_str(item, "relative_path"),
            content_sha256=_required_str(item, "content_sha256"),
            window_id=_required_str(item, "window_id"),
            source_id=_required_str(item, "source_id"),
            created_at=_required_str(item, "created_at"),
            segment_index=_required_int(item, "segment_index"),
            segment_count=_required_int(item, "segment_count"),
            turn_ids=tuple(turn_ids),
            turn_identities=tuple(parsed_identities),
        )
    except (TypeError, ValueError) as exc:
        raise ManifestError("manifest document entry is invalid") from exc


def _parse_window(item: object) -> WindowRecord:
    if not isinstance(item, dict):
        raise ManifestError("manifest window entry is not an object")
    paths = item.get("document_paths")
    hashes = item.get("document_hashes")
    if not isinstance(paths, list) or any(not isinstance(value, str) for value in paths):
        raise ManifestError("manifest window document_paths is invalid")
    if not isinstance(hashes, list) or any(not isinstance(value, str) for value in hashes):
        raise ManifestError("manifest window document_hashes is invalid")
    try:
        return WindowRecord(
            source_id=_required_str(item, "source_id"),
            window_id=_required_str(item, "window_id"),
            created_at=_required_str(item, "created_at"),
            window_sha256=_required_str(item, "window_sha256"),
            materialization_sha256=_required_str(item, "materialization_sha256"),
            document_paths=tuple(paths),
            document_hashes=tuple(hashes),
        )
    except (TypeError, ValueError) as exc:
        raise ManifestError("manifest window entry is invalid") from exc


def _parse_receipts(raw: object) -> tuple[CompileReceipt, ...]:
    if not isinstance(raw, dict):
        raise ManifestError("manifest compile_receipts is invalid")
    receipts: list[CompileReceipt] = []
    allowed = {"compiled_at", "duration_seconds", "result_sha256"}
    for content_sha256, value in raw.items():
        if not isinstance(content_sha256, str) or not isinstance(value, dict):
            raise ManifestError("manifest compile receipt is invalid")
        if set(value) - allowed or "compiled_at" not in value:
            raise ManifestError("manifest compile receipt fields are invalid")
        compiled_at = value.get("compiled_at")
        duration = value.get("duration_seconds")
        result_sha256 = value.get("result_sha256")
        if not isinstance(compiled_at, str):
            raise ManifestError("manifest compiled_at is invalid")
        if duration is not None and (
            isinstance(duration, bool) or not isinstance(duration, (int, float))
        ):
            raise ManifestError("manifest duration_seconds is invalid")
        if result_sha256 is not None and not isinstance(result_sha256, str):
            raise ManifestError("manifest result_sha256 is invalid")
        try:
            metadata = CompileReceiptMetadata(
                compiled_at=compiled_at,
                duration_seconds=duration,
                result_sha256=result_sha256,
            )
            receipts.append(CompileReceipt(content_sha256, metadata))
        except (TypeError, ValueError) as exc:
            raise ManifestError("manifest compile receipt is invalid") from exc
    return tuple(receipts)


def _load_manifest_unlocked(root: Path | str, filename: str = MANIFEST_FILENAME) -> Manifest:
    path = manifest_path(root, filename)
    if not path.exists():
        return Manifest()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read manifest: {path.name}") from exc
    if not isinstance(raw, dict) or raw.get("version") != 1:
        raise ManifestError("manifest version is not supported")
    documents_raw = raw.get("documents")
    windows_raw = raw.get("windows")
    completed_raw = raw.get("completed_hashes")
    if not isinstance(documents_raw, list):
        raise ManifestError("manifest documents is invalid")
    if not isinstance(windows_raw, list):
        raise ManifestError("manifest windows is invalid")
    if not isinstance(completed_raw, list) or any(
        not isinstance(value, str) for value in completed_raw
    ):
        raise ManifestError("manifest completed_hashes is invalid")
    try:
        return Manifest(
            documents=tuple(_parse_document(item) for item in documents_raw),
            windows=tuple(_parse_window(item) for item in windows_raw),
            completed_hashes=tuple(completed_raw),
            compile_receipts=_parse_receipts(raw.get("compile_receipts", {})),
        )
    except ManifestError:
        raise
    except (TypeError, ValueError) as exc:
        raise ManifestError("manifest is invalid") from exc


def load_manifest(root: Path | str, filename: str = MANIFEST_FILENAME) -> Manifest:
    """Load one manifest while holding the shared read lock."""
    with kb_read_lock(_lock_dir(root)):
        return _load_manifest_unlocked(root, filename)


def _document_dict(ref: DocumentRef) -> dict[str, object]:
    return {
        "relative_path": ref.relative_path,
        "content_sha256": ref.content_sha256,
        "window_id": ref.window_id,
        "source_id": ref.source_id,
        "created_at": ref.created_at,
        "segment_index": ref.segment_index,
        "segment_count": ref.segment_count,
        "turn_ids": list(ref.turn_ids),
        "turn_identities": [list(identity) for identity in ref.turn_identities],
    }


def _window_dict(record: WindowRecord) -> dict[str, object]:
    return {
        "source_id": record.source_id,
        "window_id": record.window_id,
        "created_at": record.created_at,
        "window_sha256": record.window_sha256,
        "materialization_sha256": record.materialization_sha256,
        "document_paths": list(record.document_paths),
        "document_hashes": list(record.document_hashes),
    }


def _receipt_dict(metadata: CompileReceiptMetadata) -> dict[str, object]:
    result: dict[str, object] = {"compiled_at": metadata.compiled_at}
    if metadata.duration_seconds is not None:
        result["duration_seconds"] = metadata.duration_seconds
    if metadata.result_sha256 is not None:
        result["result_sha256"] = metadata.result_sha256
    return result


def _manifest_text(manifest: Manifest) -> str:
    documents = sorted(manifest.documents, key=lambda item: item.relative_path)
    windows = sorted(manifest.windows, key=lambda item: item.identity)
    receipts = {
        receipt.content_sha256: _receipt_dict(receipt.metadata)
        for receipt in sorted(manifest.compile_receipts, key=lambda item: item.content_sha256)
    }
    payload = {
        "version": manifest.version,
        "documents": [_document_dict(ref) for ref in documents],
        "windows": [_window_dict(record) for record in windows],
        "completed_hashes": sorted(manifest.completed_hashes),
        "compile_receipts": receipts,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _save_manifest_unlocked(
    root: Path | str,
    manifest: Manifest,
    filename: str = MANIFEST_FILENAME,
) -> None:
    atomic_write_text(manifest_path(root, filename), _manifest_text(manifest))


def save_manifest(root: Path | str, manifest: Manifest, filename: str = MANIFEST_FILENAME) -> None:
    """Write one manifest while holding the shared mutation lock."""
    with kb_ingest_lock(_lock_dir(root)):
        _save_manifest_unlocked(root, manifest, filename)


def _merge_documents(
    existing: Iterable[DocumentRef], new: Iterable[DocumentRef]
) -> tuple[DocumentRef, ...]:
    by_path = {ref.relative_path: ref for ref in existing}
    for ref in new:
        old = by_path.get(ref.relative_path)
        if old is not None and old != ref:
            raise ManifestConflictError(
                f"document path has conflicting metadata: {ref.relative_path}"
            )
        if old is None:
            by_path[ref.relative_path] = ref
    return tuple(sorted(by_path.values(), key=lambda item: item.relative_path))


def _merge_windows(
    existing: Iterable[WindowRecord], new: Iterable[WindowRecord]
) -> tuple[WindowRecord, ...]:
    by_identity = {record.identity: record for record in existing}
    for record in new:
        old = by_identity.get(record.identity)
        if old is not None and old != record:
            raise ManifestConflictError("window identity has conflicting immutable state")
        if old is None:
            by_identity[record.identity] = record
    return tuple(sorted(by_identity.values(), key=lambda item: item.identity))


def register_documents(
    root: Path | str,
    documents: Iterable[DocumentRef],
    *,
    window_records: Iterable[WindowRecord] = (),
    filename: str = MANIFEST_FILENAME,
) -> Manifest:
    """Register documents and windows under one mutation lock."""
    with kb_ingest_lock(_lock_dir(root)):
        current = _load_manifest_unlocked(root, filename)
        merged = Manifest(
            documents=_merge_documents(current.documents, documents),
            windows=_merge_windows(current.windows, window_records),
            completed_hashes=current.completed_hashes,
            compile_receipts=current.compile_receipts,
        )
        _save_manifest_unlocked(root, merged, filename)
        return merged


def verify_manifest(root: Path | str, filename: str = MANIFEST_FILENAME) -> bool:
    """Verify every file hash stored in the manifest."""
    with kb_read_lock(_lock_dir(root)):
        manifest = _load_manifest_unlocked(root, filename)
        root_path = Path(root).resolve()
        for ref in manifest.documents:
            path = (root_path / ref.relative_path).resolve()
            if not path.is_relative_to(root_path) or not path.is_file():
                raise ManifestError(f"manifest file is missing: {ref.relative_path}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != ref.content_sha256:
                raise ManifestError(f"manifest hash mismatch: {ref.relative_path}")
        return True


def mark_compiled(
    root: Path | str,
    documents: Iterable[DocumentRef | str],
    *,
    receipt: CompileReceiptMetadata | None = None,
    filename: str = MANIFEST_FILENAME,
) -> Manifest:
    """Mark hashes as compiled and store optional public receipt metadata."""
    with kb_ingest_lock(_lock_dir(root)):
        current = _load_manifest_unlocked(root, filename)
        known = {ref.content_sha256 for ref in current.documents}
        requested: set[str] = set()
        for item in documents:
            digest = item.content_sha256 if isinstance(item, DocumentRef) else item
            validate_sha256(digest, "completed hash")
            requested.add(digest)
        if requested - known:
            raise ManifestError("cannot mark an unknown document hash as compiled")
        receipts = {item.content_sha256: item for item in current.compile_receipts}
        if receipt is not None:
            for digest in requested:
                incoming = CompileReceipt(digest, receipt)
                old = receipts.get(digest)
                if old is not None and old != incoming:
                    raise ManifestConflictError("compile receipt conflicts with stored metadata")
                receipts[digest] = incoming
        merged = Manifest(
            documents=current.documents,
            windows=current.windows,
            completed_hashes=tuple(sorted(set(current.completed_hashes) | requested)),
            compile_receipts=tuple(sorted(receipts.values(), key=lambda item: item.content_sha256)),
        )
        _save_manifest_unlocked(root, merged, filename)
        return merged


def select_compile_inputs(
    root_or_manifest: Path | str | Manifest,
    limit: int,
    *,
    completed_hashes: Iterable[str] = (),
    filename: str = MANIFEST_FILENAME,
) -> tuple[DocumentRef, ...]:
    """Return the oldest pending document references up to *limit*."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    manifest = (
        load_manifest(root_or_manifest, filename)
        if not isinstance(root_or_manifest, Manifest)
        else root_or_manifest
    )
    completed = set(manifest.completed_hashes)
    for digest in completed_hashes:
        validate_sha256(digest, "completed hash")
        completed.add(digest)
    ordered = sorted(
        (ref for ref in manifest.documents if ref.content_sha256 not in completed),
        key=lambda ref: (
            utc_timestamp(ref.created_at, "created_at"),
            ref.source_id,
            ref.window_id,
            ref.segment_index,
            ref.relative_path,
        ),
    )
    return tuple(ordered[:limit])


def check_compile_budget(
    batch_limit: int,
    document_timeout: float,
    scheduler_guard: float,
) -> bool:
    """Validate a bounded compile budget without starting any work."""
    if batch_limit <= 0 or document_timeout <= 0 or scheduler_guard <= 0:
        raise ValueError("compile budget values must be positive")
    if batch_limit * document_timeout >= scheduler_guard:
        raise ValueError("batch_limit * document_timeout must be less than scheduler_guard")
    return True
