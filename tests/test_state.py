"""Unit tests for persistent state management in src/state.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.state import ArticleState, StateError, load_state, save_state


def test_load_state_returns_empty_dict_when_file_missing(tmp_path: Path) -> None:
    assert load_state(tmp_path / "missing_manifest.json") == {}


def test_load_state_is_backward_compatible_with_phase3b_manifest(tmp_path: Path) -> None:
    manifest_path = tmp_path / "upload_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "360051014713": {
                    "article_id": 360051014713,
                    "content_hash": "abc123",
                    "estimated_chunks": 5,
                    "filename": "360051014713-how-to-use-youtube-with-optisigns.md",
                    "remote_document_name": "fileSearchStores/s1/documents/d1",
                    "size_bytes": 9165,
                    "updated_at": None,
                }
            }
        ),
        encoding="utf-8",
    )

    loaded = load_state(manifest_path)
    assert 360051014713 in loaded
    entry = loaded[360051014713]
    assert entry.article_url is None
    assert entry.updated_at is None
    assert entry.content_hash == "abc123"


def test_save_and_load_state_roundtrip_uses_lf(tmp_path: Path) -> None:
    state_path = tmp_path / "state" / "upload_manifest.json"
    entry = ArticleState(
        article_id=101,
        article_url="https://support.optisigns.com/hc/en-us/articles/101-Guide",
        filename="101-guide.md",
        content_hash="deadbeef",
        updated_at="2026-12-23T00:00:00Z",
        remote_document_name="fileSearchStores/s1/documents/doc101",
        size_bytes=512,
        estimated_chunks=1,
    )
    save_state(state_path, {101: entry})
    assert b"\r\n" not in state_path.read_bytes()
    assert load_state(state_path) == {101: entry}


def test_corrupted_json_raises_state_error_without_resetting(tmp_path: Path) -> None:
    state_path = tmp_path / "broken.json"
    state_path.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(StateError, match="invalid JSON"):
        load_state(state_path)
    assert state_path.read_text(encoding="utf-8") == "{not valid json"


def test_invalid_entry_schema_raises_state_error(tmp_path: Path) -> None:
    state_path = tmp_path / "bad_schema.json"
    state_path.write_text(
        json.dumps(
            {
                "101": {
                    "article_id": 999,  # Mismatched key
                    "filename": "101-a.md",
                    "content_hash": "abc",
                    "remote_document_name": "fileSearchStores/s/documents/d",
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(StateError, match="does not match"):
        load_state(state_path)
