"""Tests for deterministic conversation materialization."""

from __future__ import annotations

import hashlib

import pytest

from openkb.conversation import (
    ConversationTurn,
    ConversationWindow,
    DuplicateTurnError,
    ManifestConflictError,
    OversizeTurnError,
    clean_text,
    deduplicate_turns,
    load_manifest,
    mark_compiled,
    materialize_window,
    recover_uncompiled,
    render_document,
    select_compile_inputs,
    split_turns,
    truncate_with_digest,
    verify_manifest,
)


def make_turn(
    turn_id: str,
    text: str,
    *,
    conversation_id: str = "fixture-conversation",
    timestamp: str = "2026-01-01T00:00:00Z",
    speaker: str = "first-party",
    authority: str = "first_party",
) -> ConversationTurn:
    return ConversationTurn(
        conversation_id=conversation_id,
        turn_id=turn_id,
        speaker=speaker,
        authority=authority,
        timestamp=timestamp,
        text=text,
        source_anchor=f"fixture:{conversation_id}:{turn_id}",
    )


def make_window(
    *turns: ConversationTurn,
    closed: bool = True,
    source_id: str = "fixture-source",
    window_id: str = "fixture-window",
    created_at: str = "2026-01-01T00:00:00Z",
) -> ConversationWindow:
    return ConversationWindow(
        window_id=window_id,
        source_id=source_id,
        created_at=created_at,
        closed=closed,
        turns=tuple(turns),
    )


def rendered_chars(
    window: ConversationWindow,
    turns: tuple[ConversationTurn, ...],
    *,
    segment_index: int = 1,
    segment_count: int = 1,
) -> int:
    return len(
        render_document(
            window,
            turns,
            segment_index=segment_index,
            segment_count=segment_count,
        ).decode("utf-8")
    )


def test_cleaning_normalizes_line_endings_and_runs_hooks_in_order():
    calls: list[str] = []

    def first(value: str) -> str:
        calls.append("first")
        return value + " one"

    def second(value: str) -> str:
        calls.append("second")
        return value + " two"

    assert clean_text("a\r\nb\rc\x00", (first, second)) == "a\nb\nc one two"
    assert calls == ["first", "second"]


def test_explicit_truncation_keeps_edges_and_records_digest():
    result = truncate_with_digest("0123456789", 6)
    assert result.text == "012789"
    assert result.original_char_count == 10
    assert result.omitted_middle_char_count == 4
    assert result.omitted_middle_sha256 == hashlib.sha256(b"3456").hexdigest()


def test_default_oversize_handling_uses_final_rendered_characters(tmp_path):
    window = make_window(make_turn("turn-1", "x"))
    with pytest.raises(OversizeTurnError):
        materialize_window(
            window,
            tmp_path,
            max_turn_chars=1,
            max_document_chars=1,
        )


def test_first_turn_fails_when_header_fits_but_complete_document_does_not():
    turn = make_turn("turn-1", "x")
    window = make_window(turn)
    header_chars = rendered_chars(window, ())
    assert header_chars < rendered_chars(window, (turn,))
    with pytest.raises(OversizeTurnError, match="turn-1"):
        split_turns(
            (turn,),
            window=window,
            max_turn_chars=1,
            max_document_chars=header_chars,
        )


def test_exact_duplicate_turns_deduplicate_and_conflicts_fail(tmp_path):
    first = make_turn("turn-1", "same")
    assert deduplicate_turns((first, first)) == (first,)
    with pytest.raises(DuplicateTurnError):
        materialize_window(
            make_window(first, make_turn("turn-1", "different")),
            tmp_path,
            max_turn_chars=20,
            max_document_chars=2000,
        )


def test_timestamp_sort_uses_utc_and_preserves_caller_order_for_ties():
    earlier = make_turn(
        "turn-b",
        "earlier",
        conversation_id="conversation-b",
        timestamp="2026-01-01T00:30:00+01:00",
    )
    later = make_turn(
        "turn-a",
        "later",
        conversation_id="conversation-a",
        timestamp="2025-12-31T23:45:00Z",
    )
    assert deduplicate_turns((later, earlier)) == (earlier, later)

    tie_first = make_turn(
        "turn-z",
        "first",
        timestamp="2026-01-01T01:00:00+01:00",
    )
    tie_second = make_turn(
        "turn-a",
        "second",
        timestamp="2026-01-01T00:00:00Z",
    )
    assert deduplicate_turns((tie_first, tie_second)) == (tie_first, tie_second)


def test_malformed_turn_and_window_timestamps_are_rejected():
    with pytest.raises(ValueError, match="ISO timestamp"):
        make_turn("turn-1", "text", timestamp="not-a-time")
    with pytest.raises(ValueError, match="UTC offset"):
        make_turn("turn-1", "text", timestamp="2026-01-01T00:00:00")
    with pytest.raises(ValueError, match="created_at"):
        make_window(created_at="not-a-time")


def test_splitting_preserves_order_and_limits_rendered_documents():
    turns = (
        make_turn("turn-1", "aa", timestamp="2026-01-01T00:00:01Z"),
        make_turn("turn-2", "bb", timestamp="2026-01-01T00:00:02Z"),
        make_turn("turn-3", "cc", timestamp="2026-01-01T00:00:03Z"),
    )
    window = make_window(*turns)
    limit = max(
        rendered_chars(window, (turn,), segment_index=index, segment_count=3)
        for index, turn in enumerate(turns, start=1)
    )
    segments = split_turns(
        turns,
        window=window,
        max_turn_chars=2,
        max_document_chars=limit,
    )
    assert [[turn.turn_id for turn in segment] for segment in segments] == [
        ["turn-1"],
        ["turn-2"],
        ["turn-3"],
    ]
    assert [turn.identity for segment in segments for turn in segment] == [
        turn.identity for turn in turns
    ]
    for index, segment in enumerate(segments, start=1):
        assert (
            rendered_chars(
                window,
                segment,
                segment_index=index,
                segment_count=len(segments),
            )
            <= limit
        )


def test_rendering_contains_all_evidence_fields():
    window = make_window(make_turn("turn-1", "synthetic text"))
    rendered = render_document(window, window.turns, segment_index=1, segment_count=1).decode()
    for value in (
        "fixture-window",
        "fixture-source",
        "turn-1",
        "first-party",
        "first_party",
        "2026-01-01T00:00:00Z",
        "fixture:fixture-conversation:turn-1",
        "synthetic text",
    ):
        assert value in rendered
    assert "Evidence rules" in rendered


def test_closed_window_replay_rejects_changed_bytes_and_segment_set(tmp_path):
    turns = (
        make_turn("turn-1", "aaaa", timestamp="2026-01-01T00:00:01Z"),
        make_turn("turn-2", "bbbb", timestamp="2026-01-01T00:00:02Z"),
    )
    window = make_window(*turns)
    one_segment_limit = rendered_chars(window, turns)
    refs = materialize_window(
        window,
        tmp_path,
        max_turn_chars=10,
        max_document_chars=one_segment_limit,
    )
    path = tmp_path / refs[0].relative_path
    first_bytes = path.read_bytes()
    assert (
        materialize_window(
            window,
            tmp_path,
            max_turn_chars=10,
            max_document_chars=one_segment_limit,
        )
        == refs
    )
    assert path.read_bytes() == first_bytes

    changed = make_window(make_turn("turn-1", "changed"), turns[1])
    with pytest.raises(ManifestConflictError, match="closed window"):
        materialize_window(
            changed,
            tmp_path,
            max_turn_chars=20,
            max_document_chars=2000,
        )

    split_limit = max(
        rendered_chars(window, (turn,), segment_index=index, segment_count=2)
        for index, turn in enumerate(turns, start=1)
    )
    assert split_limit < one_segment_limit
    with pytest.raises(ManifestConflictError, match="segment set"):
        materialize_window(
            window,
            tmp_path,
            max_turn_chars=10,
            max_document_chars=split_limit,
        )


def test_empty_closed_window_is_recorded_and_immutable(tmp_path):
    empty = make_window()
    assert (
        materialize_window(
            empty,
            tmp_path,
            max_turn_chars=20,
            max_document_chars=2000,
        )
        == ()
    )
    manifest = load_manifest(tmp_path)
    assert manifest.documents == ()
    assert len(manifest.windows) == 1
    assert (
        materialize_window(
            empty,
            tmp_path,
            max_turn_chars=20,
            max_document_chars=2000,
        )
        == ()
    )

    changed = make_window(make_turn("turn-1", "new"))
    with pytest.raises(ManifestConflictError, match="closed window"):
        materialize_window(
            changed,
            tmp_path,
            max_turn_chars=20,
            max_document_chars=2000,
        )


def test_recovery_uses_full_identity_removes_stale_files_and_keeps_compiled(tmp_path):
    first = make_turn(
        "same-turn",
        "aa",
        conversation_id="conversation-a",
        timestamp="2026-01-01T00:00:01Z",
    )
    second = make_turn(
        "same-turn",
        "bb",
        conversation_id="conversation-b",
        timestamp="2026-01-01T00:00:02Z",
    )
    window = make_window(first, second)
    single_sizes = [
        rendered_chars(window, (turn,), segment_index=index, segment_count=2)
        for index, turn in enumerate((first, second), start=1)
    ]
    original_limit = max(single_sizes) + 5
    assert rendered_chars(window, (first, second)) > original_limit
    original = materialize_window(
        window,
        tmp_path,
        max_turn_chars=2,
        max_document_chars=original_limit,
    )
    assert len(original) == 2
    compiled_path = tmp_path / original[0].relative_path
    stale_path = tmp_path / original[1].relative_path
    compiled_bytes = compiled_path.read_bytes()
    mark_compiled(tmp_path, [original[0]])

    recovery_limit = rendered_chars(window, (second,))
    assert recovery_limit < original_limit
    recovered = recover_uncompiled(
        window,
        tmp_path,
        max_turn_chars=2,
        max_document_chars=original_limit,
        recovery_max_document_chars=recovery_limit,
    )
    assert len(recovered) == 1
    assert recovered[0].turn_identities == (("conversation-b", "same-turn"),)
    assert [ref.turn_identities for ref in select_compile_inputs(tmp_path, 10)] == [
        (("conversation-b", "same-turn"),)
    ]
    assert compiled_path.read_bytes() == compiled_bytes
    assert not stale_path.exists()
    assert not any(path == stale_path for path in tmp_path.rglob("*.md"))
    assert verify_manifest(tmp_path) is True


def test_recovery_oversize_keeps_pending_source_and_manifest_unchanged(tmp_path):
    turn = make_turn("turn-1", "x")
    window = make_window(turn)
    complete_chars = rendered_chars(window, (turn,))
    header_chars = rendered_chars(window, ())
    assert header_chars < complete_chars
    original = materialize_window(
        window,
        tmp_path,
        max_turn_chars=1,
        max_document_chars=complete_chars,
    )
    pending_path = tmp_path / original[0].relative_path
    pending_bytes = pending_path.read_bytes()
    manifest_path = tmp_path / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()

    with pytest.raises(OversizeTurnError, match="turn-1"):
        recover_uncompiled(
            window,
            tmp_path,
            max_turn_chars=1,
            max_document_chars=complete_chars,
            recovery_max_document_chars=header_chars,
        )

    assert pending_path.read_bytes() == pending_bytes
    assert manifest_path.read_bytes() == manifest_bytes
    assert select_compile_inputs(tmp_path, 10) == original


def test_collision_resistant_path_tokens_separate_opaque_ids(tmp_path):
    first = make_window(
        make_turn("turn-1", "x", conversation_id="conversation-a"),
        source_id="opaque/a",
        window_id="window/a",
    )
    second = make_window(
        make_turn("turn-1", "x", conversation_id="conversation-b"),
        source_id="opaque?a",
        window_id="window?a",
    )
    first_ref = materialize_window(
        first,
        tmp_path,
        max_turn_chars=2,
        max_document_chars=2000,
    )[0]
    second_ref = materialize_window(
        second,
        tmp_path,
        max_turn_chars=2,
        max_document_chars=2000,
    )[0]
    assert first_ref.relative_path != second_ref.relative_path
    assert (tmp_path / first_ref.relative_path).is_file()
    assert (tmp_path / second_ref.relative_path).is_file()


def test_open_window_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="closed"):
        materialize_window(
            make_window(make_turn("turn-1", "text"), closed=False),
            tmp_path,
            max_turn_chars=20,
            max_document_chars=2000,
        )
