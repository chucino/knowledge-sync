"""Gemini File Search Store uploader and document manager."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Sequence

from google import genai
from google.genai import errors as genai_errors

logger = logging.getLogger(__name__)

DEFAULT_MIME_TYPE = "text/markdown"
DEFAULT_MAX_TOKENS_PER_CHUNK = 500
DEFAULT_MAX_OVERLAP_TOKENS = 50
DEFAULT_POLL_INTERVAL_SECONDS = 2.0
DEFAULT_INDEXING_TIMEOUT_SECONDS = 120.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_SECONDS = 2.0
DEFAULT_INTER_UPLOAD_DELAY_SECONDS = 0.5
TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
APPROX_CHARS_PER_TOKEN = 4


class UploaderError(RuntimeError):
    """Base exception for Gemini File Search Store upload errors."""


class StoreNotFoundError(UploaderError):
    """Raised when the configured File Search Store is missing or inaccessible."""


class DocumentNotFoundError(UploaderError):
    """Raised when a remote document cannot be found in the store."""


class IndexingError(UploaderError):
    """Raised when server-side document indexing fails."""


class IndexingTimeoutError(UploaderError):
    """Raised when document indexing does not finish within the timeout."""


class QuotaOrBillingError(UploaderError):
    """Raised when the API rejects a request due to quota or billing limits."""


@dataclass(frozen=True)
class ChunkingSettings:
    """Server-side whitespace chunking configuration for Gemini File Search."""

    max_tokens_per_chunk: int = DEFAULT_MAX_TOKENS_PER_CHUNK
    max_overlap_tokens: int = DEFAULT_MAX_OVERLAP_TOKENS

    def __post_init__(self) -> None:
        if self.max_tokens_per_chunk <= 0:
            raise ValueError("max_tokens_per_chunk must be positive.")
        if self.max_overlap_tokens < 0:
            raise ValueError("max_overlap_tokens cannot be negative.")
        if self.max_overlap_tokens >= self.max_tokens_per_chunk:
            raise ValueError("max_overlap_tokens must be smaller than max_tokens_per_chunk.")

    def to_api_config(self) -> dict[str, Any]:
        """Return the dict structure expected by google-genai chunking_config."""
        return {
            "white_space_config": {
                "max_tokens_per_chunk": self.max_tokens_per_chunk,
                "max_overlap_tokens": self.max_overlap_tokens,
            }
        }


@dataclass(frozen=True)
class StoreStats:
    """Current document counts and storage size reported by Gemini API."""

    store_name: str
    active_documents: int
    pending_documents: int
    failed_documents: int
    size_bytes: int


@dataclass(frozen=True)
class UploadResult:
    """Verified outcome of uploading, reusing, or replacing a single Markdown document."""

    article_id: int
    filename: str
    content_hash: str
    remote_document_name: str
    size_bytes: int
    estimated_chunks: int
    reused: bool
    replaced_document_names: tuple[str, ...] = ()
    updated_at: str | None = None


@dataclass(frozen=True)
class UploadBatchSummary:
    """Transparent summary metrics for a batch upload run."""

    total_files: int
    uploaded_files: int
    skipped_files: int
    replaced_files: int
    failed_files: int
    estimated_chunks: int
    store_stats: StoreStats


def compute_sha256(file_path: Path) -> str:
    """Compute deterministic SHA-256 hex digest of a local file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def extract_article_id(filename: str) -> int:
    """Extract numeric Article ID prefix from '<article-id>-<slug>.md'."""
    prefix = filename.split("-", 1)[0]
    if not prefix.isdigit():
        raise ValueError(f"Cannot extract numeric Article ID from filename: {filename!r}")
    return int(prefix)


def estimate_chunk_count(text: str, chunking: ChunkingSettings) -> int:
    """Estimate chunk count from text length and ChunkingSettings.

    Gemini File Search API does not expose actual server-generated chunk counts.
    Any non-empty text yields at least 1 estimated chunk.
    """
    if not text or not text.strip():
        return 0
    approx_tokens = max(1, math.ceil(len(text) / APPROX_CHARS_PER_TOKEN))
    if approx_tokens <= chunking.max_tokens_per_chunk:
        return 1
    step = chunking.max_tokens_per_chunk - chunking.max_overlap_tokens
    remaining = approx_tokens - chunking.max_tokens_per_chunk
    return 1 + math.ceil(remaining / step)


def load_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    """Load previously recorded remote document mappings from JSON."""
    if not manifest_path.exists():
        return {}
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Manifest must be a JSON object: {manifest_path}")
    return raw


def save_manifest(manifest_path: Path, entries: dict[str, dict[str, Any]]) -> None:
    """Atomically write remote document mappings as UTF-8 LF JSON."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    content = json.dumps(entries, indent=2, sort_keys=True) + "\n"
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
    tmp_path.replace(manifest_path)


def _normalize_state(state: Any) -> str:
    """Convert SDK DocumentState enum or string to an uppercase string."""
    if state is None:
        return ""
    value = getattr(state, "value", state)
    return str(value).upper()


def _extract_status_code(exc: Exception) -> int | None:
    """Extract numeric HTTP status code from a google-genai APIError if present."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    return None


def _is_billing_or_hard_quota_error(exc: Exception) -> bool:
    """Detect non-transient billing or hard quota exhaustion errors."""
    msg = str(exc).lower()
    keywords = ("billing", "quota exceeded", "insufficient", "limit: 0", "plan")
    return any(k in msg for k in keywords)


def _is_transient_error(exc: Exception) -> bool:
    """Return True if an error is safe to retry with backoff."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, genai_errors.APIError) or hasattr(exc, "code"):
        status = _extract_status_code(exc)
        if status == 429 and _is_billing_or_hard_quota_error(exc):
            return False
        if status in TRANSIENT_HTTP_CODES:
            return True
    return False


def get_document_metadata_value(doc: Any, key: str) -> str | None:
    """Read a custom_metadata string value from a Document object if present."""
    metadata_list = getattr(doc, "custom_metadata", None) or []
    for item in metadata_list:
        item_key = getattr(item, "key", None)
        if item_key is None and isinstance(item, dict):
            item_key = item.get("key")
        if item_key == key:
            val = getattr(item, "string_value", None)
            if val is None and isinstance(item, dict):
                val = item.get("string_value")
            return str(val) if val is not None else None
    return None


class GeminiUploader:
    """Manages Markdown uploads and document lifecycle in a single Gemini File Search Store."""

    def __init__(
        self,
        *,
        store_name: str,
        api_key: str | None = None,
        client: Any | None = None,
        chunking: ChunkingSettings | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
        indexing_timeout: float = DEFAULT_INDEXING_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
    ) -> None:
        if not store_name or not store_name.strip():
            raise StoreNotFoundError(
                "FILE_SEARCH_STORE_NAME is required. Refusing to auto-create a new store."
            )
        if client is None:
            if not api_key or not api_key.strip():
                raise UploaderError("GEMINI_API_KEY is required to initialize Gemini client.")
            client = genai.Client(api_key=api_key.strip())

        self.store_name = store_name.strip()
        self.client = client
        self.chunking = chunking or ChunkingSettings()
        self.poll_interval = poll_interval
        self.indexing_timeout = indexing_timeout
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds

    def _call_with_retry(self, action: str, fn: Any) -> Any:
        """Execute a read/delete/poll API call with bounded retries for transient errors."""
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                status = _extract_status_code(exc)

                if status == 404:
                    if "document" in action:
                        raise DocumentNotFoundError(f"{action} failed: resource not found (404).") from exc
                    raise StoreNotFoundError(f"{action} failed: store not found (404).") from exc

                if status in (401, 403):
                    raise UploaderError(
                        f"{action} failed: authentication or permission error (HTTP {status})."
                    ) from exc

                if _is_billing_or_hard_quota_error(exc):
                    raise QuotaOrBillingError(
                        f"{action} failed due to quota or billing restriction: {exc}"
                    ) from exc

                if _is_transient_error(exc) and attempt < self.max_retries:
                    delay = self.backoff_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "Transient error during %s (attempt %d/%d, HTTP %s). Retrying in %.1fs.",
                        action,
                        attempt,
                        self.max_retries,
                        status,
                        delay,
                    )
                    time.sleep(delay)
                    continue

                raise UploaderError(f"{action} failed: {exc}") from exc

        raise UploaderError(f"{action} failed after {self.max_retries} attempts: {last_exc}") from last_exc

    def verify_store(self) -> StoreStats:
        """Verify the configured File Search Store exists and return its current stats."""
        store = self._call_with_retry(
            f"get store '{self.store_name}'",
            lambda: self.client.file_search_stores.get(name=self.store_name),
        )
        return StoreStats(
            store_name=getattr(store, "name", self.store_name),
            active_documents=int(getattr(store, "active_documents_count", 0) or 0),
            pending_documents=int(getattr(store, "pending_documents_count", 0) or 0),
            failed_documents=int(getattr(store, "failed_documents_count", 0) or 0),
            size_bytes=int(getattr(store, "size_bytes", 0) or 0),
        )

    def list_documents(self) -> list[Any]:
        """List all documents currently stored in the configured File Search Store."""
        return self._call_with_retry(
            f"list documents in '{self.store_name}'",
            lambda: list(self.client.file_search_stores.documents.list(parent=self.store_name)),
        )

    def get_document(self, remote_document_name: str) -> Any:
        """Retrieve metadata and indexing state for a single remote document."""
        return self._call_with_retry(
            f"get document '{remote_document_name}'",
            lambda: self.client.file_search_stores.documents.get(name=remote_document_name),
        )

    def delete_document(self, remote_document_name: str) -> None:
        """Delete a single project-scoped document (and its chunks) from the store."""
        expected_prefix = f"{self.store_name}/documents/"
        if not remote_document_name.startswith(expected_prefix):
            raise UploaderError(
                f"Refusing to delete document outside configured store scope: {remote_document_name!r}"
            )
        self._call_with_retry(
            f"delete document '{remote_document_name}'",
            lambda: self.client.file_search_stores.documents.delete(
                name=remote_document_name,
                config={"force": True},
            ),
        )
        logger.info("Deleted remote document: %s", remote_document_name)

    def find_existing_documents(
        self,
        *,
        filename: str,
        article_id: int | None = None,
        documents: list[Any] | None = None,
    ) -> list[Any]:
        """Find all remote documents matching article_id metadata or display_name."""
        docs = documents if documents is not None else self.list_documents()
        matches: list[Any] = []
        id_prefix = f"{article_id}-" if article_id is not None else None

        for doc in docs:
            doc_article_id = get_document_metadata_value(doc, "article_id")
            doc_display = getattr(doc, "display_name", "") or ""
            if article_id is not None and doc_article_id == str(article_id):
                matches.append(doc)
            elif doc_display == filename:
                matches.append(doc)
            elif id_prefix and doc_display.startswith(id_prefix):
                matches.append(doc)
        return matches

    def _find_document_by_hash(
        self,
        *,
        article_id: int,
        content_hash: str,
        documents: list[Any] | None = None,
    ) -> Any | None:
        """Find a remote document whose custom_metadata matches both article_id and content_hash."""
        docs = documents if documents is not None else self.list_documents()
        for doc in docs:
            if (
                get_document_metadata_value(doc, "article_id") == str(article_id)
                and get_document_metadata_value(doc, "content_hash") == content_hash
            ):
                return doc
        return None

    def _wait_for_operation(self, operation: Any, filename: str) -> Any:
        """Poll an async upload/indexing operation until completion or timeout."""
        deadline = time.monotonic() + self.indexing_timeout
        current = operation

        while not getattr(current, "done", False):
            if time.monotonic() >= deadline:
                raise IndexingTimeoutError(
                    f"Indexing timed out after {self.indexing_timeout:.0f}s for {filename}."
                )
            time.sleep(self.poll_interval)
            current = self._call_with_retry(
                f"poll operation for '{filename}'",
                lambda: self.client.operations.get(current),
            )

        op_error = getattr(current, "error", None)
        if op_error:
            raise IndexingError(f"Indexing failed for {filename}: {op_error}")

        return current

    def _wait_for_document_active(self, remote_document_name: str, filename: str) -> Any:
        """Verify a remote document reaches STATE_ACTIVE before confirming success."""
        deadline = time.monotonic() + self.indexing_timeout
        while True:
            doc = self.get_document(remote_document_name)
            state = _normalize_state(getattr(doc, "state", None))
            if state == "STATE_ACTIVE":
                return doc
            if state == "STATE_FAILED":
                raise IndexingError(
                    f"Remote document {remote_document_name} entered STATE_FAILED for {filename}."
                )
            if time.monotonic() >= deadline:
                raise IndexingTimeoutError(
                    f"Document {remote_document_name} stayed in state {state!r} past timeout."
                )
            time.sleep(self.poll_interval)

    def upload_markdown(
        self,
        file_path: Path,
        *,
        article_id: int | None = None,
        updated_at: str | None = None,
        allow_reuse_existing: bool = True,
        replace_stale_documents: bool = True,
        existing_documents: list[Any] | None = None,
    ) -> UploadResult:
        """Upload a Markdown file, verify STATE_ACTIVE, and safely replace stale docs.

        Content reuse requires strict verification of both article_id and content_hash
        (never size_bytes alone). When replacing an unverified or outdated remote
        document, the new document must reach STATE_ACTIVE before deleting the old one.
        """
        if not file_path.exists() or not file_path.is_file():
            raise UploaderError(f"Markdown file does not exist: {file_path}")

        local_size = file_path.stat().st_size
        if local_size == 0:
            raise UploaderError(f"Markdown file is empty: {file_path}")

        text = file_path.read_text(encoding="utf-8")
        if not text.strip():
            raise UploaderError(f"Markdown file contains only whitespace: {file_path}")

        resolved_id = article_id if article_id is not None else extract_article_id(file_path.name)
        content_hash = compute_sha256(file_path)
        estimated_chunks = estimate_chunk_count(text, self.chunking)

        existing_matches = self.find_existing_documents(
            filename=file_path.name,
            article_id=resolved_id,
            documents=existing_documents,
        )

        verified_match = None
        stale_docs: list[Any] = []
        for doc in existing_matches:
            remote_state = _normalize_state(getattr(doc, "state", None))
            remote_article_id = get_document_metadata_value(doc, "article_id")
            remote_hash = get_document_metadata_value(doc, "content_hash")
            if (
                allow_reuse_existing
                and verified_match is None
                and remote_state == "STATE_ACTIVE"
                and remote_article_id == str(resolved_id)
                and remote_hash == content_hash
            ):
                verified_match = doc
            else:
                stale_docs.append(doc)

        if verified_match is not None:
            remote_name = getattr(verified_match, "name", "")
            remote_size = int(getattr(verified_match, "size_bytes", local_size) or local_size)
            deleted_stale: list[str] = []
            if replace_stale_documents:
                for stale in stale_docs:
                    stale_name = getattr(stale, "name", "")
                    if stale_name and stale_name != remote_name:
                        self.delete_document(stale_name)
                        deleted_stale.append(stale_name)
            logger.info(
                "Reusing hash-verified document for %s -> %s (article_id=%d, size_bytes=%d, estimated_chunks=%d)",
                file_path.name,
                remote_name,
                resolved_id,
                remote_size,
                estimated_chunks,
            )
            return UploadResult(
                article_id=resolved_id,
                filename=file_path.name,
                content_hash=content_hash,
                remote_document_name=remote_name,
                size_bytes=remote_size,
                estimated_chunks=estimated_chunks,
                reused=True,
                replaced_document_names=tuple(deleted_stale),
                updated_at=updated_at,
            )

        if stale_docs:
            logger.info(
                "Found %d existing remote document(s) for article_id=%d without matching content_hash; "
                "uploading verified replacement before deleting old document(s).",
                len(stale_docs),
                resolved_id,
            )

        upload_config: dict[str, Any] = {
            "display_name": file_path.name,
            "mime_type": DEFAULT_MIME_TYPE,
            "chunking_config": self.chunking.to_api_config(),
            "custom_metadata": [
                {"key": "article_id", "string_value": str(resolved_id)},
                {"key": "content_hash", "string_value": content_hash},
            ],
        }

        # Safe retry loop: before retrying after a transient error, check if a document
        # with the exact article_id + content_hash already exists on the server.
        operation = None
        last_exc: Exception | None = None
        recovered_doc_name: str | None = None

        for attempt in range(1, self.max_retries + 1):
            if attempt > 1:
                recovered = self._find_document_by_hash(
                    article_id=resolved_id,
                    content_hash=content_hash,
                )
                if recovered is not None:
                    recovered_doc_name = getattr(recovered, "name", "")
                    logger.info(
                        "Detected hash-matched document %s created by prior attempt; verifying STATE_ACTIVE instead of re-uploading.",
                        recovered_doc_name,
                    )
                    break

            try:
                operation = self.client.file_search_stores.upload_to_file_search_store(
                    file=str(file_path),
                    file_search_store_name=self.store_name,
                    config=upload_config,
                )
                break
            except Exception as exc:
                last_exc = exc
                status = _extract_status_code(exc)
                if status == 404:
                    raise StoreNotFoundError(f"Store not found during upload: {self.store_name}") from exc
                if status in (401, 403):
                    raise UploaderError(
                        f"Upload rejected due to authentication/permission error (HTTP {status})."
                    ) from exc
                if _is_billing_or_hard_quota_error(exc):
                    raise QuotaOrBillingError(f"Upload rejected due to quota/billing: {exc}") from exc
                if _is_transient_error(exc) and attempt < self.max_retries:
                    delay = self.backoff_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "Transient upload error for %s (attempt %d/%d, HTTP %s). Checking remote state before retry in %.1fs.",
                        file_path.name,
                        attempt,
                        self.max_retries,
                        status,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise UploaderError(f"Upload failed for {file_path.name}: {exc}") from exc

        if recovered_doc_name:
            remote_doc_name = recovered_doc_name
        else:
            if operation is None:
                raise UploaderError(f"Upload failed for {file_path.name}: {last_exc}") from last_exc

            completed_op = self._wait_for_operation(operation, file_path.name)
            op_response = getattr(completed_op, "response", None)
            remote_doc_name = getattr(op_response, "document_name", None) if op_response else None

            if not remote_doc_name:
                found = self._find_document_by_hash(
                    article_id=resolved_id,
                    content_hash=content_hash,
                )
                remote_doc_name = getattr(found, "name", None) if found else None
            if not remote_doc_name:
                raise IndexingError(
                    f"Upload completed for {file_path.name} but remote document name could not be determined."
                )

        # Confirm STATE_ACTIVE BEFORE deleting any stale document.
        verified_doc = self._wait_for_document_active(remote_doc_name, file_path.name)
        verified_size = int(getattr(verified_doc, "size_bytes", local_size) or local_size)

        deleted_stale_names: list[str] = []
        if replace_stale_documents and stale_docs:
            for stale in stale_docs:
                stale_name = getattr(stale, "name", "")
                if stale_name and stale_name != remote_doc_name:
                    self.delete_document(stale_name)
                    deleted_stale_names.append(stale_name)

        action_label = "Replaced" if deleted_stale_names else "Uploaded"
        logger.info(
            "%s and indexed %s -> %s (state=STATE_ACTIVE, size_bytes=%d, estimated_chunks=%d, actual_chunk_count=unavailable)",
            action_label,
            file_path.name,
            remote_doc_name,
            verified_size,
            estimated_chunks,
        )

        return UploadResult(
            article_id=resolved_id,
            filename=file_path.name,
            content_hash=content_hash,
            remote_document_name=remote_doc_name,
            size_bytes=verified_size,
            estimated_chunks=estimated_chunks,
            reused=False,
            replaced_document_names=tuple(deleted_stale_names),
            updated_at=updated_at,
        )

    def upload_batch(
        self,
        file_paths: Sequence[Path],
        *,
        manifest_path: Path,
        inter_upload_delay: float = DEFAULT_INTER_UPLOAD_DELAY_SECONDS,
    ) -> UploadBatchSummary:
        """Upload or reuse a sequence of Markdown files, persisting manifest after each success."""
        existing_docs = self.list_documents()
        manifest = load_manifest(manifest_path)

        uploaded_files = 0
        skipped_files = 0
        replaced_files = 0
        failed_files = 0
        total_estimated_chunks = 0

        for idx, file_path in enumerate(file_paths, 1):
            try:
                result = self.upload_markdown(
                    file_path,
                    existing_documents=existing_docs,
                )
            except QuotaOrBillingError:
                logger.error("Stopping batch upload immediately due to quota/billing error on %s.", file_path.name)
                failed_files += 1
                raise
            except UploaderError as exc:
                failed_files += 1
                logger.error("Failed processing %s (%d/%d): %s", file_path.name, idx, len(file_paths), exc)
                continue

            if result.reused:
                skipped_files += 1
            elif result.replaced_document_names:
                replaced_files += 1
            else:
                uploaded_files += 1

            total_estimated_chunks += result.estimated_chunks
            manifest[str(result.article_id)] = {
                "article_id": result.article_id,
                "filename": result.filename,
                "content_hash": result.content_hash,
                "remote_document_name": result.remote_document_name,
                "size_bytes": result.size_bytes,
                "estimated_chunks": result.estimated_chunks,
                "updated_at": result.updated_at,
            }
            save_manifest(manifest_path, manifest)

            if not result.reused and inter_upload_delay > 0 and idx < len(file_paths):
                time.sleep(inter_upload_delay)

        stats_after = self.verify_store()
        summary = UploadBatchSummary(
            total_files=len(file_paths),
            uploaded_files=uploaded_files,
            skipped_files=skipped_files,
            replaced_files=replaced_files,
            failed_files=failed_files,
            estimated_chunks=total_estimated_chunks,
            store_stats=stats_after,
        )
        self.log_summary(summary)
        return summary

    def log_summary(self, summary: UploadBatchSummary) -> None:
        """Emit standardized, secret-free summary log for an upload batch."""
        stats = summary.store_stats
        logger.info(
            "Upload summary | total_files=%d | uploaded_files=%d | skipped_files=%d | "
            "replaced_files=%d | failed_files=%d | active_documents=%d | "
            "pending_documents=%d | failed_documents=%d | size_bytes=%d | "
            "estimated_chunks=%d | actual_chunk_count=unavailable",
            summary.total_files,
            summary.uploaded_files,
            summary.skipped_files,
            summary.replaced_files,
            summary.failed_files,
            stats.active_documents,
            stats.pending_documents,
            stats.failed_documents,
            stats.size_bytes,
            summary.estimated_chunks,
        )
