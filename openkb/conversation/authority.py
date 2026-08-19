"""Apply caller-verified claims through the public claims API."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from openkb import frontmatter
from openkb.claims import merge_claims
from openkb.locks import atomic_write_text, kb_ingest_lock


def _default_openkb_dir(page_path: Path) -> Path:
    for parent in page_path.parents:
        candidate = parent / ".openkb"
        if candidate.is_dir():
            return candidate
    return page_path.parent / ".openkb"


def _apply_verified_claims_unlocked(
    path: Path,
    claims: Sequence[Mapping[str, object]],
) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    parts = frontmatter.split(text)
    if parts is None:
        raise ValueError("page must contain valid frontmatter")
    fm_block, body = parts
    existing = frontmatter.parse(text).get("claims")
    merged = merge_claims(existing if isinstance(existing, list) else [], list(claims))
    if merged:
        fm_block = frontmatter.set_json_line(fm_block, "claims", merged)
    else:
        fm_block = frontmatter.drop_line(fm_block, "claims")
    atomic_write_text(path, fm_block + body)
    return merged


def apply_verified_claims(
    page_path: Path | str,
    claims: Sequence[Mapping[str, object]],
    *,
    openkb_dir: Path | str | None = None,
) -> list[dict]:
    """Merge verified claims under the shared mutation lock."""
    path = Path(page_path).resolve()
    lock_dir = Path(openkb_dir) if openkb_dir is not None else _default_openkb_dir(path)
    with kb_ingest_lock(lock_dir):
        return _apply_verified_claims_unlocked(path, claims)


apply_claims = apply_verified_claims
