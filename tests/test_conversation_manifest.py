"""Tests for replay-safe conversation manifests."""

from __future__ import annotations

import copy
import hashlib
import json
import threading

import pytest

import openkb.conversation.manifest as manifest_module
from openkb.conversation import (
    CompileReceiptMetadata,
    ConversationTurn,
    ConversationWindow,
    DocumentRef,
    ManifestError,
    WindowRecord,
    check_compile_budget,
    load_manifest,
    mark_compiled,
    materialize_window,
    register_documents,
    select_compile_inputs,
    verify_manifest,
)


def window(source: str, name: str, created: str, turn_id: str) -> ConversationWindow:
    return ConversationWindow(
        window_id=name,
        source_id=source,
        created_at=created,
        closed=True,
        turns=(
            ConversationTurn(
                conversation_id=f"conversation-{name}",
                turn_id=turn_id,
                speaker="first-party",
                authority="first_party",
                timestamp=created,
                text="synthetic value",
                source_anchor=f"fixture:{turn_id}",
            ),
        ),
    )


def materialize(root, item: ConversationWindow):
    return materialize_window(
        item,
        root,
        max_turn_chars=100,
        max_document_chars=2000,
    )


def read_raw_manifest(root):
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def write_raw_manifest(root, raw):
    (root / "manifest.json").write_text(json.dumps(raw), encoding="utf-8")


def test_manifest_verification_detects_changed_files(tmp_path):
    refs = materialize(
        tmp_path,
        window("source-a", "window-a", "2026-01-02T00:00:00Z", "turn-a"),
    )
    assert verify_manifest(tmp_path) is True
    (tmp_path / refs[0].relative_path).write_text("changed", encoding="utf-8")
    with pytest.raises(ManifestError, match="hash mismatch"):
        verify_manifest(tmp_path)


def test_compile_selection_uses_utc_time_then_stable_ties(tmp_path):
    utc_earlier = materialize(
        tmp_path,
        window("source-b", "window-b", "2026-01-01T00:30:00+01:00", "turn-b"),
    )
    utc_later = materialize(
        tmp_path,
        window("source-a", "window-a", "2025-12-31T23:45:00Z", "turn-a"),
    )
    selected = select_compile_inputs(tmp_path, 2)
    assert [ref.window_id for ref in selected] == ["window-b", "window-a"]

    mark_compiled(tmp_path, utc_earlier)
    selected = select_compile_inputs(tmp_path, 2)
    assert [ref.window_id for ref in selected] == ["window-a"]
    assert utc_later[0].content_sha256 not in load_manifest(tmp_path).completed_hashes


def test_compile_receipt_is_optional_deterministic_and_keyed_by_hash(tmp_path):
    refs = materialize(
        tmp_path,
        window("source-a", "window-a", "2026-01-01T00:00:00Z", "turn-a"),
    )
    receipt = CompileReceiptMetadata(
        compiled_at="2026-01-01T01:00:00Z",
        duration_seconds=12.5,
        result_sha256="a" * 64,
    )
    manifest = mark_compiled(tmp_path, refs, receipt=receipt)
    assert manifest.compile_receipts[0].content_sha256 == refs[0].content_sha256
    assert manifest.compile_receipts[0].metadata == receipt
    first_bytes = (tmp_path / "manifest.json").read_bytes()
    assert mark_compiled(tmp_path, refs, receipt=receipt) == manifest
    assert (tmp_path / "manifest.json").read_bytes() == first_bytes

    raw = read_raw_manifest(tmp_path)
    stored = raw["compile_receipts"][refs[0].content_sha256]
    assert set(stored) == {"compiled_at", "duration_seconds", "result_sha256"}


def test_compile_receipt_conflict_is_rejected(tmp_path):
    refs = materialize(
        tmp_path,
        window("source-a", "window-a", "2026-01-01T00:00:00Z", "turn-a"),
    )
    mark_compiled(
        tmp_path,
        refs,
        receipt=CompileReceiptMetadata(compiled_at="2026-01-01T01:00:00Z"),
    )
    with pytest.raises(ValueError, match="receipt conflicts"):
        mark_compiled(
            tmp_path,
            refs,
            receipt=CompileReceiptMetadata(compiled_at="2026-01-01T02:00:00Z"),
        )


def test_sha256_requires_lowercase_hexadecimal():
    with pytest.raises(ValueError, match="lowercase hexadecimal"):
        DocumentRef(
            relative_path="fixture.md",
            content_sha256="z" * 64,
            window_id="window",
            source_id="source",
            created_at="2026-01-01T00:00:00Z",
            segment_index=1,
            segment_count=1,
            turn_ids=("turn",),
            turn_identities=(("conversation", "turn"),),
        )
    with pytest.raises(ValueError, match="lowercase hexadecimal"):
        CompileReceiptMetadata(
            compiled_at="2026-01-01T00:00:00Z",
            result_sha256="A" * 64,
        )
    with pytest.raises(ValueError, match="materialization root"):
        DocumentRef(
            relative_path="..\\escape.md",
            content_sha256="a" * 64,
            window_id="window",
            source_id="source",
            created_at="2026-01-01T00:00:00Z",
            segment_index=1,
            segment_count=1,
            turn_ids=("turn",),
            turn_identities=(("conversation", "turn"),),
        )


def valid_raw_manifest(tmp_path):
    materialize(
        tmp_path,
        window("source-a", "window-a", "2026-01-01T00:00:00Z", "turn-a"),
    )
    return read_raw_manifest(tmp_path)


def test_manifest_load_rejects_duplicate_document_paths(tmp_path):
    raw = valid_raw_manifest(tmp_path)
    raw["documents"].append(copy.deepcopy(raw["documents"][0]))
    write_raw_manifest(tmp_path, raw)
    with pytest.raises(ManifestError, match="duplicate document paths"):
        load_manifest(tmp_path)


def test_manifest_load_rejects_conflicting_duplicate_windows(tmp_path):
    raw = valid_raw_manifest(tmp_path)
    duplicate = copy.deepcopy(raw["windows"][0])
    duplicate["window_sha256"] = "f" * 64
    raw["windows"].append(duplicate)
    write_raw_manifest(tmp_path, raw)
    with pytest.raises(ManifestError, match="duplicate window records"):
        load_manifest(tmp_path)


def test_manifest_load_rejects_unknown_completed_hashes(tmp_path):
    raw = valid_raw_manifest(tmp_path)
    raw["completed_hashes"] = ["f" * 64]
    write_raw_manifest(tmp_path, raw)
    with pytest.raises(ManifestError, match="unknown completed hash"):
        load_manifest(tmp_path)


def test_manifest_load_rejects_malformed_hashes_and_timestamps(tmp_path):
    valid = valid_raw_manifest(tmp_path)
    raw = copy.deepcopy(valid)
    raw["documents"][0]["content_sha256"] = "g" * 64
    write_raw_manifest(tmp_path, raw)
    with pytest.raises(ManifestError, match="document entry is invalid"):
        load_manifest(tmp_path)

    raw = copy.deepcopy(valid)
    raw["documents"][0]["created_at"] = "not-a-time"
    write_raw_manifest(tmp_path, raw)
    with pytest.raises(ManifestError, match="document entry is invalid"):
        load_manifest(tmp_path)


def test_manifest_load_wraps_corrupt_unicode(tmp_path):
    (tmp_path / "manifest.json").write_bytes(b"\xff")
    with pytest.raises(ManifestError, match="cannot read manifest"):
        load_manifest(tmp_path)


def test_compile_selection_uses_custom_manifest_filename(tmp_path):
    item = window("source-a", "window-a", "2026-01-01T00:00:00Z", "turn-a")
    refs = materialize_window(
        item,
        tmp_path,
        max_turn_chars=100,
        max_document_chars=2000,
        manifest_filename="conversation-state.json",
    )
    assert select_compile_inputs(tmp_path, 10) == ()
    assert (
        select_compile_inputs(
            tmp_path,
            10,
            filename="conversation-state.json",
        )
        == refs
    )


def test_mark_compiled_lock_prevents_lost_concurrent_updates(tmp_path, monkeypatch):
    first = materialize(
        tmp_path,
        window("source-a", "window-a", "2026-01-01T00:00:00Z", "turn-a"),
    )[0]
    second = materialize(
        tmp_path,
        window("source-b", "window-b", "2026-01-01T00:00:01Z", "turn-b"),
    )[0]
    original_save = manifest_module._save_manifest_unlocked
    first_save_entered = threading.Event()
    release_first_save = threading.Event()
    blocked = False

    def delayed_save(root, manifest, filename="manifest.json"):
        nonlocal blocked
        completed = set(manifest.completed_hashes)
        if (
            first.content_sha256 in completed
            and second.content_sha256 not in completed
            and not blocked
        ):
            blocked = True
            first_save_entered.set()
            assert release_first_save.wait(timeout=2)
        original_save(root, manifest, filename)

    monkeypatch.setattr(manifest_module, "_save_manifest_unlocked", delayed_save)
    errors: list[BaseException] = []
    second_done = threading.Event()

    def run_first():
        try:
            mark_compiled(tmp_path, [first])
        except BaseException as exc:
            errors.append(exc)

    def run_second():
        try:
            mark_compiled(tmp_path, [second])
        except BaseException as exc:
            errors.append(exc)
        finally:
            second_done.set()

    first_thread = threading.Thread(target=run_first)
    second_thread = threading.Thread(target=run_second)
    first_thread.start()
    assert first_save_entered.wait(timeout=2)
    second_thread.start()
    assert not second_done.wait(timeout=0.1)
    release_first_save.set()
    first_thread.join(timeout=2)
    second_thread.join(timeout=2)
    assert errors == []
    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    assert set(load_manifest(tmp_path).completed_hashes) == {
        first.content_sha256,
        second.content_sha256,
    }


def manual_document(name: str) -> tuple[DocumentRef, WindowRecord]:
    content_hash = hashlib.sha256(name.encode("utf-8")).hexdigest()
    ref = DocumentRef(
        relative_path=f"fixtures/{name}.md",
        content_sha256=content_hash,
        window_id=f"window-{name}",
        source_id=f"source-{name}",
        created_at="2026-01-01T00:00:00Z",
        segment_index=1,
        segment_count=1,
        turn_ids=(f"turn-{name}",),
        turn_identities=((f"conversation-{name}", f"turn-{name}"),),
    )
    record = WindowRecord(
        source_id=ref.source_id,
        window_id=ref.window_id,
        created_at=ref.created_at,
        window_sha256=hashlib.sha256(f"window-{name}".encode("utf-8")).hexdigest(),
        materialization_sha256=manifest_module._document_set_sha256((ref,)),
        document_paths=(ref.relative_path,),
        document_hashes=(ref.content_sha256,),
    )
    return ref, record


def test_register_documents_lock_prevents_lost_concurrent_updates(tmp_path, monkeypatch):
    first_ref, first_record = manual_document("a")
    second_ref, second_record = manual_document("b")
    original_save = manifest_module._save_manifest_unlocked
    first_save_entered = threading.Event()
    release_first_save = threading.Event()
    blocked = False

    def delayed_save(root, manifest, filename="manifest.json"):
        nonlocal blocked
        paths = {ref.relative_path for ref in manifest.documents}
        if (
            first_ref.relative_path in paths
            and second_ref.relative_path not in paths
            and not blocked
        ):
            blocked = True
            first_save_entered.set()
            assert release_first_save.wait(timeout=2)
        original_save(root, manifest, filename)

    monkeypatch.setattr(manifest_module, "_save_manifest_unlocked", delayed_save)
    errors: list[BaseException] = []
    second_done = threading.Event()

    def register(ref, record, done=None):
        try:
            register_documents(tmp_path, [ref], window_records=[record])
        except BaseException as exc:
            errors.append(exc)
        finally:
            if done is not None:
                done.set()

    first_thread = threading.Thread(target=register, args=(first_ref, first_record))
    second_thread = threading.Thread(
        target=register,
        args=(second_ref, second_record, second_done),
    )
    first_thread.start()
    assert first_save_entered.wait(timeout=2)
    second_thread.start()
    assert not second_done.wait(timeout=0.1)
    release_first_save.set()
    first_thread.join(timeout=2)
    second_thread.join(timeout=2)
    assert errors == []
    assert {ref.relative_path for ref in load_manifest(tmp_path).documents} == {
        first_ref.relative_path,
        second_ref.relative_path,
    }


def test_compile_budget_requires_positive_safe_values():
    assert check_compile_budget(2, 1200, 3600) is True
    with pytest.raises(ValueError):
        check_compile_budget(0, 1200, 3600)
    with pytest.raises(ValueError, match="less than"):
        check_compile_budget(2, 1800, 3600)
