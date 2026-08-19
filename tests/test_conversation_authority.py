"""Tests for caller-verified claim application."""

from __future__ import annotations

import json
import threading

import pytest

import openkb.conversation.authority as authority_module
from openkb.claims import claim_id
from openkb.conversation import apply_verified_claims
from openkb.frontmatter import parse


def claim(
    text: str,
    *,
    source_anchor: str,
    authority: str,
    status: str,
    as_of: str = "2026-01-01",
    supersedes: list[str] | None = None,
) -> dict:
    return {
        "text": text,
        "as_of": as_of,
        "status": status,
        "source_anchor": source_anchor,
        "authority": authority,
        "supersedes": supersedes or [],
    }


def write_page(path, claims):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\ntype: Concept\nclaims: {json.dumps(claims)}\n---\n\nSynthetic page body.\n",
        encoding="utf-8",
    )


def test_first_party_claim_supersedes_assistant_proposal_and_body_stays(tmp_path):
    old = claim(
        "Synthetic device uses revision A.",
        source_anchor="fixture:old",
        authority="assistant",
        status="proposed",
    )
    old_id = claim_id(old["text"], old["as_of"], old["source_anchor"])
    page = tmp_path / "wiki" / "concepts" / "page.md"
    write_page(page, [old])
    replacement = claim(
        "Synthetic device uses revision B.",
        source_anchor="fixture:new",
        authority="first_party",
        status="validated",
        as_of="2026-01-02",
        supersedes=[old_id],
    )
    merged = apply_verified_claims(page, [replacement], openkb_dir=tmp_path / ".openkb")
    assert page.read_text(encoding="utf-8").endswith("Synthetic page body.\n")
    by_text = {item["text"]: item for item in merged}
    assert by_text[old["text"]]["status"] == "superseded"
    assert by_text[replacement["text"]]["status"] == "validated"
    assert by_text[old["text"]]["superseded_by"]


def test_assistant_claim_cannot_remain_validated_or_supersede_first_party(tmp_path):
    old = claim(
        "Synthetic value is 10.",
        source_anchor="fixture:first-party",
        authority="first_party",
        status="validated",
    )
    old_id = claim_id(old["text"], old["as_of"], old["source_anchor"])
    page = tmp_path / "wiki" / "concepts" / "page.md"
    write_page(page, [old])
    assistant = claim(
        "Assistant says synthetic value is 12.",
        source_anchor="fixture:assistant",
        authority="assistant",
        status="validated",
        as_of="2026-01-02",
        supersedes=[old_id],
    )
    merged = apply_verified_claims(page, [assistant], openkb_dir=tmp_path / ".openkb")
    by_text = {item["text"]: item for item in merged}
    assert by_text[assistant["text"]]["status"] == "proposed"
    assert by_text[old["text"]]["status"] == "validated"
    assert by_text[old["text"]]["superseded_by"] == []


def test_replaying_verified_claims_is_idempotent(tmp_path):
    page = tmp_path / "wiki" / "concepts" / "page.md"
    write_page(page, [])
    incoming = [
        claim(
            "Synthetic value is 10.",
            source_anchor="fixture:value",
            authority="first_party",
            status="validated",
        )
    ]
    first = apply_verified_claims(page, incoming, openkb_dir=tmp_path / ".openkb")
    first_bytes = page.read_bytes()
    second = apply_verified_claims(page, incoming, openkb_dir=tmp_path / ".openkb")
    assert second == first
    assert page.read_bytes() == first_bytes
    assert parse(page.read_text(encoding="utf-8"))["claims"]


def test_shared_lock_prevents_lost_concurrent_claim_updates(tmp_path, monkeypatch):
    page = tmp_path / "wiki" / "concepts" / "page.md"
    write_page(page, [])
    first_claim = claim(
        "Synthetic claim A.",
        source_anchor="fixture:a",
        authority="first_party",
        status="validated",
    )
    second_claim = claim(
        "Synthetic claim B.",
        source_anchor="fixture:b",
        authority="first_party",
        status="validated",
    )
    original_merge = authority_module.merge_claims
    first_merge_entered = threading.Event()
    release_first_merge = threading.Event()

    def delayed_merge(existing, new):
        if new and new[0].get("text") == first_claim["text"]:
            first_merge_entered.set()
            assert release_first_merge.wait(timeout=2)
        return original_merge(existing, new)

    monkeypatch.setattr(authority_module, "merge_claims", delayed_merge)
    errors: list[BaseException] = []
    second_done = threading.Event()

    def apply_one(incoming, done=None):
        try:
            apply_verified_claims(
                page,
                [incoming],
                openkb_dir=tmp_path / ".openkb",
            )
        except BaseException as exc:
            errors.append(exc)
        finally:
            if done is not None:
                done.set()

    first_thread = threading.Thread(target=apply_one, args=(first_claim,))
    second_thread = threading.Thread(target=apply_one, args=(second_claim, second_done))
    first_thread.start()
    assert first_merge_entered.wait(timeout=2)
    second_thread.start()
    assert not second_done.wait(timeout=0.1)
    release_first_merge.set()
    first_thread.join(timeout=2)
    second_thread.join(timeout=2)
    assert errors == []
    stored = parse(page.read_text(encoding="utf-8"))["claims"]
    assert {item["text"] for item in stored} == {
        first_claim["text"],
        second_claim["text"],
    }


def test_invalid_page_frontmatter_is_rejected(tmp_path):
    page = tmp_path / "page.md"
    page.write_text("No frontmatter", encoding="utf-8")
    with pytest.raises(ValueError, match="frontmatter"):
        apply_verified_claims(page, [])
