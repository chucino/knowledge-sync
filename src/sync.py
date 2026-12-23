"""Incremental synchronization pipeline with delta detection and safe recovery."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import logging
import os
from pathlib import Path
import time
from typing import Any, Callable, Sequence
import uuid

from src.converter import article_to_markdown, generate_filename, save_article
from src.scraper import (
    DEFAULT_BASE_URL,
    DEFAULT_REQUIRED_ARTICLE_IDS,
    Article,
    fetch_articles,
)
from src.state import ArticleState, StateError, load_state, save_state
from src.uploader import (
    DEFAULT_INTER_UPLOAD_DELAY_SECONDS,
    GeminiUploader,
    QuotaOrBillingError,
    UploaderError,
    estimate_chunk_count,
    get_document_metadata_value,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SyncSummary:
    """Structured counters and timing for a single synchronization run."""

    run_id: str
    started_at: str
    finished_at: str
    duration_seconds: float
    dry_run: bool
    fetched_articles: int
    added: int
    updated: int
    skipped: int
    recovered: int
    failed: int
    uploaded_files: int
    estimated_chunks: int
    missing_tracked_articles: int = 0


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_doc_state(doc: Any) -> str:
    state = getattr(doc, "state", None)
    value = getattr(state, "value", state)
    return str(value).upper() if value is not None else ""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _verify_writable_directories(articles_dir: Path, state_path: Path) -> None:
    """Fail fast if articles_dir or state_path parent directory is not writable."""
    dirs_to_check = list(dict.fromkeys([state_path.parent, articles_dir]))
    pid = os.getpid()
    for target_dir in dirs_to_check:
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            probe = target_dir / f".write_probe_{pid}"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        except OSError as exc:
            raise StateError(
                f"Runtime directory is not writable ({target_dir}): {exc}"
            ) from exc


def _extract_remote_article_ids(remote_docs: list[Any]) -> set[int]:
    """Extract valid numeric article_id values from remote document custom_metadata."""
    ids: set[int] = set()
    for doc in remote_docs:
        raw_aid = get_document_metadata_value(doc, "article_id")
        if raw_aid is None:
            logger.warning(
                "Remote document %s is missing 'article_id' custom_metadata; skipping during bootstrap discovery.",
                getattr(doc, "name", "unknown"),
            )
            continue
        if not raw_aid.isdigit():
            logger.warning(
                "Remote document %s has non-numeric 'article_id' metadata (%r); skipping during bootstrap discovery.",
                getattr(doc, "name", "unknown"),
                raw_aid,
            )
            continue
        ids.add(int(raw_aid))
    return ids


def _partition_remote_docs(
    *,
    article_id: int,
    content_hash: str,
    matching_docs: list[Any],
) -> tuple[Any | None, list[Any]]:
    """Separate one verified STATE_ACTIVE hash-matched document from stale duplicates."""
    verified_active = None
    stale: list[Any] = []
    for doc in matching_docs:
        state = _normalize_doc_state(doc)
        doc_aid = get_document_metadata_value(doc, "article_id")
        doc_hash = get_document_metadata_value(doc, "content_hash")
        if (
            verified_active is None
            and state == "STATE_ACTIVE"
            and doc_aid == str(article_id)
            and doc_hash == content_hash
        ):
            verified_active = doc
        else:
            stale.append(doc)
    return verified_active, stale


def run_sync(
    *,
    uploader: GeminiUploader,
    articles_dir: Path,
    state_path: Path,
    base_url: str = DEFAULT_BASE_URL,
    limit: int = 45,
    per_page: int = 20,
    required_article_ids: Sequence[int] = DEFAULT_REQUIRED_ARTICLE_IDS,
    dry_run: bool = False,
    inter_upload_delay: float = DEFAULT_INTER_UPLOAD_DELAY_SECONDS,
    fetch_fn: Callable[..., list[Article]] = fetch_articles,
) -> SyncSummary:
    """Execute one incremental synchronization pass from Zendesk to Gemini File Search.

    In dry_run mode, reads Zendesk articles, local state, and remote documents to
    classify delta actions without writing files, modifying state, or calling remote
    upload/delete APIs.
    """
    run_id = f"sync-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    started_at = _utc_now_iso()
    start_mono = time.monotonic()

    logger.info(
        "Starting synchronization run_id=%s (dry_run=%s, store=%s, state_path=%s)",
        run_id,
        dry_run,
        uploader.store_name,
        state_path,
    )

    # 1. Load and validate persistent state (raises StateError if corrupted).
    state = load_state(state_path)

    # Fail fast before making network calls if runtime directories are not writable.
    if not dry_run:
        _verify_writable_directories(articles_dir, state_path)

    # 2. Verify remote File Search Store accessibility and list existing documents.
    uploader.verify_store()
    remote_docs = uploader.list_documents()

    # Merge local state IDs with remote document article_ids so an empty volume
    # can bootstrap all previously synced articles (including those beyond page limit).
    remote_article_ids = _extract_remote_article_ids(remote_docs)
    tracked_ids = tuple(sorted(set(state.keys()) | remote_article_ids))

    # 3. Fetch latest articles + pinned required IDs + all previously tracked IDs.
    articles = fetch_fn(
        base_url=base_url,
        limit=limit,
        per_page=per_page,
        required_article_ids=required_article_ids,
        tracked_article_ids=tracked_ids,
    )

    fetched_ids = {article.id for article in articles}
    missing_tracked = sorted(aid for aid in tracked_ids if aid not in fetched_ids)
    if missing_tracked:
        logger.warning(
            "Tracked article IDs not returned by Zendesk (possible 401/403/404); "
            "keeping existing remote documents untouched: %s",
            missing_tracked,
        )

    added = 0
    updated = 0
    skipped = 0
    recovered = 0
    failed = 0
    uploaded_files = 0
    total_estimated_chunks = 0

    for idx, article in enumerate(articles, 1):
        try:
            markdown_content = article_to_markdown(article)
            local_hash = _sha256_text(markdown_content)
            expected_filename = generate_filename(article)
            est_chunks = estimate_chunk_count(markdown_content, uploader.chunking)
        except ValueError as exc:
            failed += 1
            logger.error("Conversion failed for article_id=%d: %s", article.id, exc)
            continue

        state_entry = state.get(article.id)
        matching_remotes = uploader.find_existing_documents(
            filename=expected_filename,
            article_id=article.id,
            documents=remote_docs,
        )
        verified_remote, stale_remotes = _partition_remote_docs(
            article_id=article.id,
            content_hash=local_hash,
            matching_docs=matching_remotes,
        )

        # Case A: Remote already has a verified STATE_ACTIVE document with matching hash.
        if verified_remote is not None:
            remote_name = getattr(verified_remote, "name", "")
            remote_size = int(getattr(verified_remote, "size_bytes", 0) or len(markdown_content.encode("utf-8")))
            needs_manifest_recovery = (
                state_entry is None
                or state_entry.content_hash != local_hash
                or state_entry.remote_document_name != remote_name
            )
            needs_stale_cleanup = len(stale_remotes) > 0

            if needs_manifest_recovery or needs_stale_cleanup:
                if dry_run:
                    logger.info(
                        "[DRY-RUN] RECOVERED article_id=%d (%s) | manifest_sync=%s | stale_to_delete=%d",
                        article.id,
                        expected_filename,
                        needs_manifest_recovery,
                        len(stale_remotes),
                    )
                    recovered += 1
                    total_estimated_chunks += est_chunks
                    continue

                try:
                    # Only delete stale docs because verified_remote is confirmed STATE_ACTIVE + hash-matched.
                    for stale in stale_remotes:
                        stale_name = getattr(stale, "name", "")
                        if stale_name and stale_name != remote_name:
                            uploader.delete_document(stale_name)

                    saved_path = save_article(article, articles_dir)
                    state[article.id] = ArticleState(
                        article_id=article.id,
                        article_url=article.html_url,
                        filename=saved_path.name,
                        content_hash=local_hash,
                        updated_at=article.updated_at,
                        remote_document_name=remote_name,
                        size_bytes=remote_size,
                        estimated_chunks=est_chunks,
                    )
                    save_state(state_path, state)
                    recovered += 1
                    total_estimated_chunks += est_chunks
                    logger.info(
                        "RECOVERED article_id=%d -> %s (cleaned_stale=%d, no re-upload needed)",
                        article.id,
                        remote_name,
                        len(stale_remotes),
                    )
                except QuotaOrBillingError:
                    failed += 1
                    logger.error("Stopping sync due to quota/billing error during recovery of article_id=%d.", article.id)
                    raise
                except (UploaderError, OSError) as exc:
                    failed += 1
                    logger.error("Recovery failed for article_id=%d: %s", article.id, exc)
                continue

            # Clean skip: hash matches, remote is active, no stale docs.
            # Refresh missing/changed non-content metadata (article_url, updated_at, filename) without re-uploading.
            metadata_changed = (
                state_entry.article_url != article.html_url
                or state_entry.updated_at != article.updated_at
                or state_entry.filename != expected_filename
            )
            if metadata_changed and not dry_run:
                saved_path = save_article(article, articles_dir)
                state[article.id] = ArticleState(
                    article_id=article.id,
                    article_url=article.html_url,
                    filename=saved_path.name,
                    content_hash=local_hash,
                    updated_at=article.updated_at,
                    remote_document_name=remote_name,
                    size_bytes=remote_size,
                    estimated_chunks=est_chunks,
                )
                save_state(state_path, state)
                logger.info(
                    "SKIPPED upload for article_id=%d (hash unchanged; refreshed metadata in manifest)",
                    article.id,
                )
            elif dry_run:
                logger.info("[DRY-RUN] SKIPPED article_id=%d (%s)", article.id, expected_filename)

            skipped += 1
            total_estimated_chunks += est_chunks
            continue

        # Case B: No verified active remote document with matching hash -> upload needed.
        if state_entry is None:
            action = "ADDED"
        elif state_entry.content_hash != local_hash:
            action = "UPDATED"
        else:
            # Local content hash matches state, but remote document is missing or failed.
            action = "RECOVERED"

        if dry_run:
            logger.info(
                "[DRY-RUN] %s article_id=%d (%s, stale_docs=%d)",
                action,
                article.id,
                expected_filename,
                len(stale_remotes),
            )
            if action == "ADDED":
                added += 1
            elif action == "UPDATED":
                updated += 1
            else:
                recovered += 1
            total_estimated_chunks += est_chunks
            continue

        try:
            saved_path = save_article(article, articles_dir)
            result = uploader.upload_markdown(
                saved_path,
                article_id=article.id,
                updated_at=article.updated_at,
                allow_reuse_existing=False,
                replace_stale_documents=True,
                existing_documents=matching_remotes,
            )
        except QuotaOrBillingError:
            failed += 1
            logger.error("Stopping sync immediately due to quota/billing error on article_id=%d.", article.id)
            raise
        except (UploaderError, OSError) as exc:
            failed += 1
            logger.error("%s failed for article_id=%d: %s", action, article.id, exc)
            continue

        # Only persist state AFTER remote document is confirmed STATE_ACTIVE.
        state[article.id] = ArticleState(
            article_id=article.id,
            article_url=article.html_url,
            filename=result.filename,
            content_hash=result.content_hash,
            updated_at=article.updated_at,
            remote_document_name=result.remote_document_name,
            size_bytes=result.size_bytes,
            estimated_chunks=result.estimated_chunks,
        )
        save_state(state_path, state)

        uploaded_files += 1
        total_estimated_chunks += result.estimated_chunks
        if action == "ADDED":
            added += 1
        elif action == "UPDATED":
            updated += 1
        else:
            recovered += 1

        if inter_upload_delay > 0 and idx < len(articles):
            time.sleep(inter_upload_delay)

    finished_at = _utc_now_iso()
    duration_seconds = round(time.monotonic() - start_mono, 2)

    summary = SyncSummary(
        run_id=run_id,
        started_at=started_at,
        finished_at=finished_at,
        duration_seconds=duration_seconds,
        dry_run=dry_run,
        fetched_articles=len(articles),
        added=added,
        updated=updated,
        skipped=skipped,
        recovered=recovered,
        failed=failed,
        uploaded_files=uploaded_files,
        estimated_chunks=total_estimated_chunks,
        missing_tracked_articles=len(missing_tracked),
    )

    logger.info(
        "Sync summary | run_id=%s | dry_run=%s | started_at=%s | finished_at=%s | "
        "duration_seconds=%.2f | fetched_articles=%d | added=%d | updated=%d | "
        "skipped=%d | recovered=%d | failed=%d | uploaded_files=%d | "
        "estimated_chunks=%d | actual_chunk_count=unavailable",
        summary.run_id,
        summary.dry_run,
        summary.started_at,
        summary.finished_at,
        summary.duration_seconds,
        summary.fetched_articles,
        summary.added,
        summary.updated,
        summary.skipped,
        summary.recovered,
        summary.failed,
        summary.uploaded_files,
        summary.estimated_chunks,
    )
    return summary
