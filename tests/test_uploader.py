"""Unit tests for GeminiUploader in src/uploader.py using mock/fake clients."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.uploader import (
    ChunkingSettings,
    DocumentNotFoundError,
    GeminiUploader,
    IndexingError,
    IndexingTimeoutError,
    QuotaOrBillingError,
    StoreNotFoundError,
    UploaderError,
    compute_sha256,
    estimate_chunk_count,
    extract_article_id,
    load_manifest,
    save_manifest,
)


class _FakeAPIError(Exception):
    """Lightweight stand-in for google.genai.errors.APIError."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _make_doc(
    *,
    name: str = "fileSearchStores/test-store/documents/doc-1",
    display_name: str = "12345-sample-article.md",
    state: str = "STATE_ACTIVE",
    size_bytes: int = 100,
    article_id: int | None = None,
    content_hash: str | None = None,
) -> SimpleNamespace:
    metadata: list[dict[str, str]] = []
    if article_id is not None:
        metadata.append({"key": "article_id", "string_value": str(article_id)})
    if content_hash is not None:
        metadata.append({"key": "content_hash", "string_value": content_hash})
    return SimpleNamespace(
        name=name,
        display_name=display_name,
        state=state,
        size_bytes=size_bytes,
        custom_metadata=metadata,
    )


def _make_store(
    *,
    name: str = "fileSearchStores/test-store",
    active: int = 1,
    pending: int = 0,
    failed: int = 0,
    size_bytes: int = 100,
) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        active_documents_count=active,
        pending_documents_count=pending,
        failed_documents_count=failed,
        size_bytes=size_bytes,
    )


def _make_mock_client() -> MagicMock:
    client = MagicMock()
    client.file_search_stores.get.return_value = _make_store()
    client.file_search_stores.documents.list.return_value = []
    return client


def test_filename_cannot_override_different_article_id() -> None:
    uploader = GeminiUploader(store_name="fileSearchStores/test-store", client=_make_mock_client())
    other = _make_doc(display_name="12345-sample.md", article_id=999)
    assert uploader.find_existing_documents(filename="12345-sample.md", article_id=12345, documents=[other]) == []


def _write_md(
    tmp_path: Path,
    name: str = "12345-sample-article.md",
    content: str = "# Sample\n\nArticle URL: https://support.optisigns.com/hc/en-us/articles/12345\n\nHello world.\n",
) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


def test_init_requires_store_name_and_api_key() -> None:
    with pytest.raises(StoreNotFoundError):
        GeminiUploader(store_name="", client=_make_mock_client())

    with pytest.raises(UploaderError):
        GeminiUploader(store_name="fileSearchStores/test-store", api_key="")


def test_verify_store_not_found_raises() -> None:
    client = _make_mock_client()
    client.file_search_stores.get.side_effect = _FakeAPIError(404, "Store not found")

    uploader = GeminiUploader(
        store_name="fileSearchStores/missing-store",
        client=client,
        backoff_seconds=0.0,
    )
    with pytest.raises(StoreNotFoundError):
        uploader.verify_store()


def test_upload_and_indexing_success(tmp_path: Path) -> None:
    md_file = _write_md(tmp_path)
    local_size = md_file.stat().st_size
    doc_name = "fileSearchStores/test-store/documents/doc-12345"

    client = _make_mock_client()
    op_pending = SimpleNamespace(done=False, error=None, response=None)
    op_done = SimpleNamespace(
        done=True,
        error=None,
        response=SimpleNamespace(document_name=doc_name),
    )
    client.file_search_stores.upload_to_file_search_store.return_value = op_pending
    client.operations.get.return_value = op_done
    client.file_search_stores.documents.get.return_value = _make_doc(
        name=doc_name,
        display_name=md_file.name,
        state="STATE_ACTIVE",
        size_bytes=local_size,
        article_id=12345,
        content_hash=compute_sha256(md_file),
    )

    uploader = GeminiUploader(
        store_name="fileSearchStores/test-store",
        client=client,
        poll_interval=0.0,
        indexing_timeout=5.0,
        backoff_seconds=0.0,
    )
    result = uploader.upload_markdown(md_file, updated_at="2026-12-23T00:00:00Z")

    assert result.article_id == 12345
    assert result.remote_document_name == doc_name
    assert result.content_hash == compute_sha256(md_file)
    assert result.reused is False
    assert result.replaced_document_names == ()
    assert result.estimated_chunks >= 1
    client.file_search_stores.upload_to_file_search_store.assert_called_once()


def test_reuses_existing_document_only_when_article_id_and_hash_match(tmp_path: Path) -> None:
    md_file = _write_md(tmp_path)
    local_hash = compute_sha256(md_file)
    doc_name = "fileSearchStores/test-store/documents/doc-verified"

    client = _make_mock_client()
    existing_doc = _make_doc(
        name=doc_name,
        display_name=md_file.name,
        state="STATE_ACTIVE",
        size_bytes=md_file.stat().st_size,
        article_id=12345,
        content_hash=local_hash,
    )
    client.file_search_stores.documents.list.return_value = [existing_doc]

    uploader = GeminiUploader(store_name="fileSearchStores/test-store", client=client)
    result = uploader.upload_markdown(md_file)

    assert result.reused is True
    assert result.remote_document_name == doc_name
    client.file_search_stores.upload_to_file_search_store.assert_not_called()
    client.file_search_stores.documents.delete.assert_not_called()


def test_same_size_different_hash_is_not_reused_and_replaces_safely(tmp_path: Path) -> None:
    md_file = _write_md(tmp_path, content="AAAA-same-length-content-1\n")
    old_doc_name = "fileSearchStores/test-store/documents/doc-old"
    new_doc_name = "fileSearchStores/test-store/documents/doc-new"

    client = _make_mock_client()
    old_doc = _make_doc(
        name=old_doc_name,
        display_name=md_file.name,
        state="STATE_ACTIVE",
        size_bytes=md_file.stat().st_size,
        article_id=12345,
        content_hash="0" * 64,
    )
    client.file_search_stores.documents.list.return_value = [old_doc]
    client.file_search_stores.upload_to_file_search_store.return_value = SimpleNamespace(
        done=True,
        error=None,
        response=SimpleNamespace(document_name=new_doc_name),
    )
    client.file_search_stores.documents.get.return_value = _make_doc(
        name=new_doc_name,
        display_name=md_file.name,
        state="STATE_ACTIVE",
        size_bytes=md_file.stat().st_size,
        article_id=12345,
        content_hash=compute_sha256(md_file),
    )

    uploader = GeminiUploader(
        store_name="fileSearchStores/test-store",
        client=client,
        poll_interval=0.0,
    )
    result = uploader.upload_markdown(md_file)

    assert result.reused is False
    assert result.remote_document_name == new_doc_name
    assert result.replaced_document_names == (old_doc_name,)
    client.file_search_stores.upload_to_file_search_store.assert_called_once()
    client.file_search_stores.documents.delete.assert_called_once_with(
        name=old_doc_name,
        config={"force": True},
    )


def test_remote_doc_without_content_hash_is_not_reused_even_with_same_size(tmp_path: Path) -> None:
    md_file = _write_md(tmp_path, name="360051014713-how-to-use-youtube-with-optisigns.md")
    old_doc_name = "fileSearchStores/test-store/documents/doc-youtube-poc"
    new_doc_name = "fileSearchStores/test-store/documents/doc-youtube-verified"

    client = _make_mock_client()
    old_doc = _make_doc(
        name=old_doc_name,
        display_name=md_file.name,
        state="STATE_ACTIVE",
        size_bytes=md_file.stat().st_size,
        article_id=None,
        content_hash=None,
    )
    client.file_search_stores.documents.list.return_value = [old_doc]
    client.file_search_stores.upload_to_file_search_store.return_value = SimpleNamespace(
        done=True,
        error=None,
        response=SimpleNamespace(document_name=new_doc_name),
    )
    client.file_search_stores.documents.get.return_value = _make_doc(
        name=new_doc_name,
        display_name=md_file.name,
        state="STATE_ACTIVE",
        size_bytes=md_file.stat().st_size,
        article_id=360051014713,
        content_hash=compute_sha256(md_file),
    )

    uploader = GeminiUploader(
        store_name="fileSearchStores/test-store",
        client=client,
        poll_interval=0.0,
    )
    result = uploader.upload_markdown(md_file)

    assert result.reused is False
    assert result.remote_document_name == new_doc_name
    assert result.replaced_document_names == (old_doc_name,)
    client.file_search_stores.documents.delete.assert_called_once_with(
        name=old_doc_name,
        config={"force": True},
    )


def test_failed_replacement_upload_does_not_delete_existing_active_doc(tmp_path: Path) -> None:
    md_file = _write_md(tmp_path)
    old_doc_name = "fileSearchStores/test-store/documents/doc-old"

    client = _make_mock_client()
    old_doc = _make_doc(
        name=old_doc_name,
        display_name=md_file.name,
        state="STATE_ACTIVE",
        size_bytes=md_file.stat().st_size,
    )
    client.file_search_stores.documents.list.return_value = [old_doc]
    client.file_search_stores.upload_to_file_search_store.return_value = SimpleNamespace(
        done=True,
        error=None,
        response=SimpleNamespace(document_name="fileSearchStores/test-store/documents/doc-new-fail"),
    )
    client.file_search_stores.documents.get.return_value = _make_doc(
        name="fileSearchStores/test-store/documents/doc-new-fail",
        display_name=md_file.name,
        state="STATE_FAILED",
    )

    uploader = GeminiUploader(
        store_name="fileSearchStores/test-store",
        client=client,
        poll_interval=0.0,
    )
    with pytest.raises(IndexingError):
        uploader.upload_markdown(md_file)

    client.file_search_stores.documents.delete.assert_not_called()


def test_manifest_is_not_written_when_indexing_fails(tmp_path: Path) -> None:
    md_file = _write_md(tmp_path)
    manifest_path = tmp_path / "upload_manifest.json"
    doc_name = "fileSearchStores/test-store/documents/doc-fail"

    client = _make_mock_client()
    client.file_search_stores.upload_to_file_search_store.return_value = SimpleNamespace(
        done=True,
        error=None,
        response=SimpleNamespace(document_name=doc_name),
    )
    client.file_search_stores.documents.get.return_value = _make_doc(
        name=doc_name,
        display_name=md_file.name,
        state="STATE_FAILED",
    )

    uploader = GeminiUploader(
        store_name="fileSearchStores/test-store",
        client=client,
        poll_interval=0.0,
    )
    summary = uploader.upload_batch(
        [md_file],
        manifest_path=manifest_path,
        inter_upload_delay=0.0,
    )

    assert summary.failed_files == 1
    assert summary.uploaded_files == 0
    assert load_manifest(manifest_path) == {}


def test_operation_error_raises_indexing_error(tmp_path: Path) -> None:
    md_file = _write_md(tmp_path)
    client = _make_mock_client()
    client.file_search_stores.upload_to_file_search_store.return_value = SimpleNamespace(
        done=True,
        error={"code": 13, "message": "Internal indexing error"},
        response=None,
    )

    uploader = GeminiUploader(
        store_name="fileSearchStores/test-store",
        client=client,
        poll_interval=0.0,
    )
    with pytest.raises(IndexingError):
        uploader.upload_markdown(md_file)


def test_operation_timeout_raises(tmp_path: Path) -> None:
    md_file = _write_md(tmp_path)
    client = _make_mock_client()
    client.file_search_stores.upload_to_file_search_store.return_value = SimpleNamespace(
        done=False,
        error=None,
        response=None,
    )
    client.operations.get.return_value = SimpleNamespace(done=False, error=None, response=None)

    uploader = GeminiUploader(
        store_name="fileSearchStores/test-store",
        client=client,
        poll_interval=0.01,
        indexing_timeout=0.03,
    )
    with pytest.raises(IndexingTimeoutError):
        uploader.upload_markdown(md_file)


def test_api_auth_error_does_not_retry(tmp_path: Path) -> None:
    md_file = _write_md(tmp_path)
    client = _make_mock_client()
    client.file_search_stores.upload_to_file_search_store.side_effect = _FakeAPIError(
        401, "Invalid API key"
    )

    uploader = GeminiUploader(
        store_name="fileSearchStores/test-store",
        client=client,
        max_retries=3,
        backoff_seconds=0.0,
    )
    with pytest.raises(UploaderError, match="authentication"):
        uploader.upload_markdown(md_file)
    assert client.file_search_stores.upload_to_file_search_store.call_count == 1


def test_quota_billing_error_does_not_retry(tmp_path: Path) -> None:
    md_file = _write_md(tmp_path)
    client = _make_mock_client()
    client.file_search_stores.upload_to_file_search_store.side_effect = _FakeAPIError(
        429, "Quota exceeded for billing plan"
    )

    uploader = GeminiUploader(
        store_name="fileSearchStores/test-store",
        client=client,
        max_retries=3,
        backoff_seconds=0.0,
    )
    with pytest.raises(QuotaOrBillingError):
        uploader.upload_markdown(md_file)
    assert client.file_search_stores.upload_to_file_search_store.call_count == 1


def test_bounded_retry_checks_hash_and_prevents_duplicate_upload(tmp_path: Path) -> None:
    md_file = _write_md(tmp_path)
    local_hash = compute_sha256(md_file)
    doc_name = "fileSearchStores/test-store/documents/doc-recovered"

    client = _make_mock_client()
    created_doc = _make_doc(
        name=doc_name,
        display_name=md_file.name,
        state="STATE_ACTIVE",
        size_bytes=md_file.stat().st_size,
        article_id=12345,
        content_hash=local_hash,
    )
    client.file_search_stores.documents.list.side_effect = [[], [created_doc]]
    client.file_search_stores.upload_to_file_search_store.side_effect = TimeoutError("timed out")
    client.file_search_stores.documents.get.return_value = created_doc

    uploader = GeminiUploader(
        store_name="fileSearchStores/test-store",
        client=client,
        max_retries=3,
        backoff_seconds=0.0,
        poll_interval=0.0,
    )
    result = uploader.upload_markdown(md_file)

    assert result.remote_document_name == doc_name
    assert client.file_search_stores.upload_to_file_search_store.call_count == 1


def test_delete_document_enforces_store_scope() -> None:
    client = _make_mock_client()
    uploader = GeminiUploader(store_name="fileSearchStores/my-store", client=client)

    with pytest.raises(UploaderError, match="outside configured store scope"):
        uploader.delete_document("fileSearchStores/other-store/documents/doc-1")

    uploader.delete_document("fileSearchStores/my-store/documents/doc-1")
    client.file_search_stores.documents.delete.assert_called_once_with(
        name="fileSearchStores/my-store/documents/doc-1",
        config={"force": True},
    )


def test_missing_or_empty_file_raises(tmp_path: Path) -> None:
    client = _make_mock_client()
    uploader = GeminiUploader(store_name="fileSearchStores/test-store", client=client)

    with pytest.raises(UploaderError, match="does not exist"):
        uploader.upload_markdown(tmp_path / "999-missing.md")

    empty_file = tmp_path / "999-empty.md"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(UploaderError, match="empty"):
        uploader.upload_markdown(empty_file)


def test_get_document_not_found_raises() -> None:
    client = _make_mock_client()
    client.file_search_stores.documents.get.side_effect = _FakeAPIError(404, "Not found")
    uploader = GeminiUploader(store_name="fileSearchStores/test-store", client=client)

    with pytest.raises(DocumentNotFoundError):
        uploader.get_document("fileSearchStores/test-store/documents/missing")


def test_small_non_empty_file_has_at_least_one_estimated_chunk_and_manifest_roundtrip(
    tmp_path: Path,
) -> None:
    settings = ChunkingSettings(max_tokens_per_chunk=500, max_overlap_tokens=50)
    assert estimate_chunk_count("x", settings) == 1
    assert estimate_chunk_count("short text", settings) == 1
    assert estimate_chunk_count("a" * 4000, settings) == 3
    assert extract_article_id("360051014713-how-to-use-youtube.md") == 360051014713

    manifest_path = tmp_path / "manifest.json"
    data = {"360051014713": {"remote_document_name": "fileSearchStores/s/documents/d"}}
    save_manifest(manifest_path, data)
    assert load_manifest(manifest_path) == data
