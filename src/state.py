"""Persistent synchronization state management backed by upload_manifest.json."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

DEFAULT_STATE_PATH = Path("upload_manifest.json")


class StateError(RuntimeError):
    """Raised when the persistent state file is corrupted or invalid."""


@dataclass(frozen=True)
class ArticleState:
    """Verified synchronization state for a single Help Center article."""

    article_id: int
    article_url: str | None
    filename: str
    content_hash: str
    updated_at: str | None
    remote_document_name: str
    size_bytes: int
    estimated_chunks: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict matching upload_manifest.json schema."""
        return {
            "article_id": self.article_id,
            "article_url": self.article_url,
            "filename": self.filename,
            "content_hash": self.content_hash,
            "updated_at": self.updated_at,
            "remote_document_name": self.remote_document_name,
            "size_bytes": self.size_bytes,
            "estimated_chunks": self.estimated_chunks,
        }

    @classmethod
    def from_dict(cls, key: str, raw: Any) -> "ArticleState":
        """Validate and deserialize an ArticleState entry from manifest JSON."""
        if not isinstance(raw, dict):
            raise StateError(f"State entry for key {key!r} must be a JSON object.")

        article_id = raw.get("article_id")
        if not isinstance(article_id, int) or isinstance(article_id, bool):
            raise StateError(f"State entry for key {key!r} has invalid article_id: {article_id!r}")
        if str(article_id) != str(key):
            raise StateError(
                f"State entry key {key!r} does not match article_id {article_id}."
            )

        filename = raw.get("filename")
        content_hash = raw.get("content_hash")
        remote_document_name = raw.get("remote_document_name")
        for field_name, val in (
            ("filename", filename),
            ("content_hash", content_hash),
            ("remote_document_name", remote_document_name),
        ):
            if not isinstance(val, str) or not val.strip():
                raise StateError(
                    f"State entry for article_id={article_id} is missing valid {field_name!r}."
                )

        article_url = raw.get("article_url")
        if article_url is not None and not isinstance(article_url, str):
            raise StateError(
                f"State entry for article_id={article_id} has invalid article_url: {article_url!r}"
            )

        updated_at = raw.get("updated_at")
        if updated_at is not None and not isinstance(updated_at, str):
            raise StateError(
                f"State entry for article_id={article_id} has invalid updated_at: {updated_at!r}"
            )

        size_bytes = raw.get("size_bytes", 0)
        estimated_chunks = raw.get("estimated_chunks", 0)
        if not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes < 0:
            raise StateError(
                f"State entry for article_id={article_id} has invalid size_bytes: {size_bytes!r}"
            )
        if (
            not isinstance(estimated_chunks, int)
            or isinstance(estimated_chunks, bool)
            or estimated_chunks < 0
        ):
            raise StateError(
                f"State entry for article_id={article_id} has invalid estimated_chunks: {estimated_chunks!r}"
            )

        return cls(
            article_id=article_id,
            article_url=article_url.strip() if article_url else None,
            filename=filename.strip(),
            content_hash=content_hash.strip(),
            updated_at=updated_at.strip() if updated_at else None,
            remote_document_name=remote_document_name.strip(),
            size_bytes=size_bytes,
            estimated_chunks=estimated_chunks,
        )


def load_state(state_path: Path = DEFAULT_STATE_PATH) -> dict[int, ArticleState]:
    """Load and validate persistent state from JSON without silently resetting on error."""
    if not state_path.exists():
        return {}

    try:
        raw_text = state_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise StateError(f"Could not read state file {state_path}: {exc}") from exc

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise StateError(f"State file {state_path} contains invalid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise StateError(f"State file {state_path} must contain a JSON object at top level.")

    entries: dict[int, ArticleState] = {}
    for key, raw_entry in payload.items():
        entry = ArticleState.from_dict(str(key), raw_entry)
        entries[entry.article_id] = entry
    return entries


def save_state(state_path: Path, state: dict[int, ArticleState]) -> None:
    """Atomically persist synchronization state as UTF-8 LF JSON."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = {
        str(article_id): entry.to_dict()
        for article_id, entry in sorted(state.items(), key=lambda item: item[0])
    }
    content = json.dumps(serialized, indent=2, sort_keys=True) + "\n"
    tmp_path = state_path.with_suffix(state_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
    tmp_path.replace(state_path)
