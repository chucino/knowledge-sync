"""Unit tests for incremental synchronization and recovery in src/sync.py."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.converter import article_to_markdown, generate_filename
from src.scraper import Article
from src.state import ArticleState, StateError, load_state, save_state
from src.sync import run_sync
from src.uploader import GeminiUploader, IndexingError


def _make_article(
    article_id: int = 101,
    title: str = "Sample Guide",
    body: str = "<p>Step 1: Open OptiSigns.</p>",
    updated_at: str = "2026-12-23T00:00:00Z",
) -> Article:
    return Article(
        id=article_id,
        title=title,
        html_url=f"https://support.optisigns.com/hc/en-us/articles/{article_id}-Sample-Guide",
        body=body,
        updated_at=updated_at,
    )


def _article_hash(article: Article) -> str:
    return hashlib.sha256(article_to_markdown(article).encode("utf-8")).hexdigest()


def _make_remote_doc(
    *,
    name: str,
    display_name: str,
    article_id: int,
    content_hash: str,
    state: str = "STATE_ACTIVE",
    size_bytes: int = 120,
) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        display_name=display_name,
        state=state,
        size_bytes=size_bytes,
        custom_metadata=[
            {"key": "article_id", "string_value": str(article_id)},
            {"key": "content_hash", "string_value": content_hash},
        ],
    )


class _InMemoryGeminiClient:
    """Stateful fake Gemini client for testing sync flows end-to-end without network."""

    def __init__(self, initial_docs: list[SimpleNamespace] | None = None) -> None:
        self.docs: dict[str, SimpleNamespace] = {
            d.name: d for d in (initial_docs or [])
        }
        self.upload_calls = 0
        self.delete_calls: list[str] = []
        self.fail_next_upload = False
        self._counter = 0

        self.file_search_stores = SimpleNamespace(
            get=self._get_store,
            upload_to_file_search_store=self._upload,
            documents=SimpleNamespace(
                list=self._list_docs,
                get=self._get_doc,
                delete=self._delete_doc,
            ),
        )
        self.operations = SimpleNamespace(get=lambda op: op)

    def _get_store(self, *, name: str) -> SimpleNamespace:
        return SimpleNamespace(
            name=name,
            active_documents_count=sum(1 for d in self.docs.values() if d.state == "STATE_ACTIVE"),
            pending_documents_count=0,
            failed_documents_count=sum(1 for d in self.docs.values() if d.state == "STATE_FAILED"),
            size_bytes=sum(int(d.size_bytes) for d in self.docs.values()),
        )

    def _list_docs(self, *, parent: str) -> list[SimpleNamespace]:
        return list(self.docs.values())

    def _get_doc(self, *, name: str) -> SimpleNamespace:
        return self.docs[name]

    def _delete_doc(self, *, name: str, config: dict | None = None) -> None:
        self.delete_calls.append(name)
        self.docs.pop(name, None)

    def _upload(self, *, file: str, file_search_store_name: str, config: dict) -> SimpleNamespace:
        self.upload_calls += 1
        self._counter += 1
        doc_name = f"{file_search_store_name}/documents/doc-{self._counter}"
        state = "STATE_FAILED" if self.fail_next_upload else "STATE_ACTIVE"
        self.fail_next_upload = False
        size_bytes = Path(file).stat().st_size
        self.docs[doc_name] = SimpleNamespace(
            name=doc_name,
            display_name=config["display_name"],
            state=state,
            size_bytes=size_bytes,
            custom_metadata=config.get("custom_metadata", []),
        )
        return SimpleNamespace(
            done=True,
            error=None,
            response=SimpleNamespace(document_name=doc_name),
        )


def _build_uploader(fake_client: _InMemoryGeminiClient) -> GeminiUploader:
    return GeminiUploader(
        store_name="fileSearchStores/test-store",
        client=fake_client,
        poll_interval=0.0,
        backoff_seconds=0.0,
    )


def test_sync_new_article_then_rerun_skips_without_duplicates(tmp_path: Path) -> None:
    article = _make_article(101)
    fake_client = _InMemoryGeminiClient()
    uploader = _build_uploader(fake_client)
    articles_dir = tmp_path / "articles"
    state_path = tmp_path / "upload_manifest.json"

    # Run 1: new article is ADDED
    s1 = run_sync(
        uploader=uploader,
        articles_dir=articles_dir,
        state_path=state_path,
        inter_upload_delay=0.0,
        fetch_fn=lambda **_: [article],
    )
    assert (s1.added, s1.updated, s1.skipped, s1.recovered, s1.failed, s1.uploaded_files) == (
        1, 0, 0, 0, 0, 1
    )
    assert len(fake_client.docs) == 1
    assert 101 in load_state(state_path)

    # Run 2: unchanged article is SKIPPED, zero uploads
    s2 = run_sync(
        uploader=uploader,
        articles_dir=articles_dir,
        state_path=state_path,
        inter_upload_delay=0.0,
        fetch_fn=lambda **_: [article],
    )
    assert (s2.added, s2.updated, s2.skipped, s2.recovered, s2.failed, s2.uploaded_files) == (
        0, 0, 1, 0, 0, 0
    )
    assert fake_client.upload_calls == 1


def test_sync_updated_article_replaces_old_document_safely(tmp_path: Path) -> None:
    art_v1 = _make_article(101, body="<p>Version 1</p>")
    art_v2 = _make_article(101, body="<p>Version 2 updated</p>", updated_at="2026-12-24T00:00:00Z")
    fake_client = _InMemoryGeminiClient()
    uploader = _build_uploader(fake_client)
    articles_dir = tmp_path / "articles"
    state_path = tmp_path / "upload_manifest.json"

    run_sync(
        uploader=uploader,
        articles_dir=articles_dir,
        state_path=state_path,
        inter_upload_delay=0.0,
        fetch_fn=lambda **_: [art_v1],
    )
    old_doc_name = load_state(state_path)[101].remote_document_name

    s2 = run_sync(
        uploader=uploader,
        articles_dir=articles_dir,
        state_path=state_path,
        inter_upload_delay=0.0,
        fetch_fn=lambda **_: [art_v2],
    )
    assert (s2.added, s2.updated, s2.skipped, s2.recovered, s2.failed, s2.uploaded_files) == (
        0, 1, 0, 0, 0, 1
    )
    assert old_doc_name in fake_client.delete_calls
    assert len(fake_client.docs) == 1
    new_state = load_state(state_path)[101]
    assert new_state.remote_document_name != old_doc_name
    assert new_state.content_hash == _article_hash(art_v2)


def test_updated_at_changed_but_same_hash_does_not_reupload(tmp_path: Path) -> None:
    art_t1 = _make_article(101, body="<p>Same content</p>", updated_at="2026-12-23T00:00:00Z")
    art_t2 = _make_article(101, body="<p>Same content</p>", updated_at="2026-12-24T12:00:00Z")
    fake_client = _InMemoryGeminiClient()
    uploader = _build_uploader(fake_client)
    articles_dir = tmp_path / "articles"
    state_path = tmp_path / "upload_manifest.json"

    run_sync(
        uploader=uploader,
        articles_dir=articles_dir,
        state_path=state_path,
        inter_upload_delay=0.0,
        fetch_fn=lambda **_: [art_t1],
    )
    s2 = run_sync(
        uploader=uploader,
        articles_dir=articles_dir,
        state_path=state_path,
        inter_upload_delay=0.0,
        fetch_fn=lambda **_: [art_t2],
    )
    assert s2.skipped == 1
    assert s2.uploaded_files == 0
    assert fake_client.upload_calls == 1
    assert load_state(state_path)[101].updated_at == "2026-12-24T12:00:00Z"


def test_missing_remote_document_is_recovered_by_reuploading(tmp_path: Path) -> None:
    article = _make_article(101)
    fake_client = _InMemoryGeminiClient()
    uploader = _build_uploader(fake_client)
    articles_dir = tmp_path / "articles"
    state_path = tmp_path / "upload_manifest.json"

    run_sync(
        uploader=uploader,
        articles_dir=articles_dir,
        state_path=state_path,
        inter_upload_delay=0.0,
        fetch_fn=lambda **_: [article],
    )
    # Simulate remote document disappearing from store
    fake_client.docs.clear()

    s2 = run_sync(
        uploader=uploader,
        articles_dir=articles_dir,
        state_path=state_path,
        inter_upload_delay=0.0,
        fetch_fn=lambda **_: [article],
    )
    assert s2.recovered == 1
    assert s2.uploaded_files == 1
    assert len(fake_client.docs) == 1


def test_failed_update_preserves_old_remote_doc_and_manifest(tmp_path: Path) -> None:
    art_v1 = _make_article(101, body="<p>Version 1</p>")
    art_v2 = _make_article(101, body="<p>Version 2</p>")
    fake_client = _InMemoryGeminiClient()
    uploader = _build_uploader(fake_client)
    articles_dir = tmp_path / "articles"
    state_path = tmp_path / "upload_manifest.json"

    run_sync(
        uploader=uploader,
        articles_dir=articles_dir,
        state_path=state_path,
        inter_upload_delay=0.0,
        fetch_fn=lambda **_: [art_v1],
    )
    original_entry = load_state(state_path)[101]

    fake_client.fail_next_upload = True
    s2 = run_sync(
        uploader=uploader,
        articles_dir=articles_dir,
        state_path=state_path,
        inter_upload_delay=0.0,
        fetch_fn=lambda **_: [art_v2],
    )
    assert s2.failed == 1
    assert s2.uploaded_files == 0
    assert original_entry.remote_document_name in fake_client.docs
    assert original_entry.remote_document_name not in fake_client.delete_calls
    assert load_state(state_path)[101] == original_entry


def test_interrupted_after_new_upload_before_cleanup_recovers_without_reupload(tmp_path: Path) -> None:
    article = _make_article(101, body="<p>Latest content</p>")
    fname = generate_filename(article)
    latest_hash = _article_hash(article)

    old_doc = _make_remote_doc(
        name="fileSearchStores/test-store/documents/old-doc",
        display_name=fname,
        article_id=101,
        content_hash="oldhash000",
    )
    new_doc = _make_remote_doc(
        name="fileSearchStores/test-store/documents/new-doc",
        display_name=fname,
        article_id=101,
        content_hash=latest_hash,
    )
    fake_client = _InMemoryGeminiClient(initial_docs=[old_doc, new_doc])
    uploader = _build_uploader(fake_client)
    articles_dir = tmp_path / "articles"
    state_path = tmp_path / "upload_manifest.json"
    # Manifest still points to old_doc (crash happened before cleanup & manifest save)
    save_state(
        state_path,
        {
            101: ArticleState(
                article_id=101,
                article_url=article.html_url,
                filename=fname,
                content_hash="oldhash000",
                updated_at=article.updated_at,
                remote_document_name=old_doc.name,
                size_bytes=100,
                estimated_chunks=1,
            )
        },
    )

    summary = run_sync(
        uploader=uploader,
        articles_dir=articles_dir,
        state_path=state_path,
        inter_upload_delay=0.0,
        fetch_fn=lambda **_: [article],
    )
    assert summary.recovered == 1
    assert summary.uploaded_files == 0
    assert fake_client.upload_calls == 0
    assert fake_client.delete_calls == [old_doc.name]
    assert load_state(state_path)[101].remote_document_name == new_doc.name


def test_interrupted_before_manifest_save_recovers_from_remote_without_reupload(tmp_path: Path) -> None:
    article = _make_article(101)
    fname = generate_filename(article)
    remote_doc = _make_remote_doc(
        name="fileSearchStores/test-store/documents/already-there",
        display_name=fname,
        article_id=101,
        content_hash=_article_hash(article),
    )
    fake_client = _InMemoryGeminiClient(initial_docs=[remote_doc])
    uploader = _build_uploader(fake_client)
    articles_dir = tmp_path / "articles"
    state_path = tmp_path / "upload_manifest.json"  # Missing manifest!

    summary = run_sync(
        uploader=uploader,
        articles_dir=articles_dir,
        state_path=state_path,
        inter_upload_delay=0.0,
        fetch_fn=lambda **_: [article],
    )
    assert summary.recovered == 1
    assert summary.uploaded_files == 0
    assert fake_client.upload_calls == 0
    assert load_state(state_path)[101].remote_document_name == remote_doc.name


def test_corrupted_manifest_aborts_sync(tmp_path: Path) -> None:
    state_path = tmp_path / "upload_manifest.json"
    state_path.write_text("{corrupt", encoding="utf-8")
    uploader = _build_uploader(_InMemoryGeminiClient())

    with pytest.raises(StateError):
        run_sync(
            uploader=uploader,
            articles_dir=tmp_path / "articles",
            state_path=state_path,
            fetch_fn=lambda **_: [],
        )


def test_inaccessible_tracked_article_does_not_delete_remote_doc(tmp_path: Path) -> None:
    # Article 101 is tracked in manifest and active on remote,
    # but Zendesk did not return it (simulating 401/403/404).
    article = _make_article(101)
    fname = generate_filename(article)
    remote_doc = _make_remote_doc(
        name="fileSearchStores/test-store/documents/doc-101",
        display_name=fname,
        article_id=101,
        content_hash=_article_hash(article),
    )
    fake_client = _InMemoryGeminiClient(initial_docs=[remote_doc])
    uploader = _build_uploader(fake_client)
    state_path = tmp_path / "upload_manifest.json"
    save_state(
        state_path,
        {
            101: ArticleState(
                article_id=101,
                article_url=article.html_url,
                filename=fname,
                content_hash=_article_hash(article),
                updated_at=article.updated_at,
                remote_document_name=remote_doc.name,
                size_bytes=120,
                estimated_chunks=1,
            )
        },
    )

    summary = run_sync(
        uploader=uploader,
        articles_dir=tmp_path / "articles",
        state_path=state_path,
        fetch_fn=lambda **_: [],  # 401/403/404 omitted from results
    )
    assert summary.missing_tracked_articles == 1
    assert fake_client.delete_calls == []
    assert remote_doc.name in fake_client.docs


def test_dry_run_produces_zero_side_effects(tmp_path: Path) -> None:
    article = _make_article(101)
    fake_client = _InMemoryGeminiClient()
    uploader = _build_uploader(fake_client)
    articles_dir = tmp_path / "articles"
    state_path = tmp_path / "upload_manifest.json"

    summary = run_sync(
        uploader=uploader,
        articles_dir=articles_dir,
        state_path=state_path,
        dry_run=True,
        fetch_fn=lambda **_: [article],
    )
    assert summary.dry_run is True
    assert summary.added == 1
    assert summary.uploaded_files == 0
    assert fake_client.upload_calls == 0
    assert fake_client.delete_calls == []
    assert not articles_dir.exists()
    assert not state_path.exists()


def test_main_returns_nonzero_when_tracked_articles_are_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import main as main_module
    from src.sync import SyncSummary

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("FILE_SEARCH_STORE_NAME", "fileSearchStores/s1")
    monkeypatch.setattr(main_module, "GeminiUploader", lambda **_: MagicMock())
    monkeypatch.setattr(
        main_module,
        "run_sync",
        lambda **_: SyncSummary(
            run_id="sync-test",
            started_at="2026-12-23T00:00:00Z",
            finished_at="2026-12-23T00:00:01Z",
            duration_seconds=1.0,
            dry_run=False,
            fetched_articles=0,
            added=0,
            updated=0,
            skipped=0,
            recovered=0,
            failed=0,
            uploaded_files=0,
            estimated_chunks=0,
            missing_tracked_articles=1,
        ),
    )

    assert main_module.main([]) == 1


def test_empty_volume_bootstrap_recovers_all_remote_articles_including_beyond_limit_and_handles_bad_metadata(
    tmp_path: Path,
) -> None:
    # 2 articles in latest page + 1 older article beyond the 45-article pagination window.
    art_latest_1 = _make_article(201, title="Latest One", body="<p>Latest 1</p>")
    art_latest_2 = _make_article(202, title="Latest Two", body="<p>Latest 2</p>")
    art_older = _make_article(100, title="Older Tracked Article", body="<p>Older content</p>")

    remote_docs = [
        _make_remote_doc(
            name="fileSearchStores/test-store/documents/d201",
            display_name=generate_filename(art_latest_1),
            article_id=201,
            content_hash=_article_hash(art_latest_1),
        ),
        _make_remote_doc(
            name="fileSearchStores/test-store/documents/d202",
            display_name=generate_filename(art_latest_2),
            article_id=202,
            content_hash=_article_hash(art_latest_2),
        ),
        _make_remote_doc(
            name="fileSearchStores/test-store/documents/d100",
            display_name=generate_filename(art_older),
            article_id=100,
            content_hash=_article_hash(art_older),
        ),
        # Remote doc with invalid/missing metadata should be skipped gracefully, not crash.
        SimpleNamespace(
            name="fileSearchStores/test-store/documents/bad-meta",
            display_name="bad.md",
            state="STATE_ACTIVE",
            size_bytes=50,
            custom_metadata=[{"key": "article_id", "string_value": "not-a-number"}],
        ),
    ]

    fake_client = _InMemoryGeminiClient(initial_docs=remote_docs)
    uploader = _build_uploader(fake_client)
    empty_articles_dir = tmp_path / "empty_vol" / "articles"
    empty_state_path = tmp_path / "empty_vol" / "upload_manifest.json"

    captured_tracked: list[tuple[int, ...]] = []

    def fake_fetch(**kwargs: object) -> list[Article]:
        tracked = tuple(kwargs.get("tracked_article_ids", ()))  # type: ignore[arg-type]
        captured_tracked.append(tracked)
        results = [art_latest_1, art_latest_2]
        if 100 in tracked:
            results.append(art_older)
        return results

    summary = run_sync(
        uploader=uploader,
        articles_dir=empty_articles_dir,
        state_path=empty_state_path,
        inter_upload_delay=0.0,
        fetch_fn=fake_fetch,
    )

    assert captured_tracked == [(100, 201, 202)]
    assert (summary.added, summary.updated, summary.skipped, summary.recovered, summary.failed) == (
        0, 0, 0, 3, 0
    )
    assert summary.uploaded_files == 0
    assert fake_client.upload_calls == 0
    assert fake_client.delete_calls == []
    assert sorted(load_state(empty_state_path).keys()) == [100, 201, 202]
    assert len(list(empty_articles_dir.glob("*.md"))) == 3


def test_scraper_sends_explicit_created_at_desc_sort_params() -> None:
    from src.scraper import fetch_articles

    mock_session = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "articles": [
            {
                "id": 360051014713,
                "title": "How to Use YouTube with OptiSigns",
                "html_url": "https://support.optisigns.com/hc/en-us/articles/360051014713",
                "body": "<p>Content</p>",
                "updated_at": "2026-11-25T18:07:32Z",
                "draft": False,
            }
        ],
        "next_page": None,
    }
    mock_session.get.return_value = mock_resp

    articles = fetch_articles(limit=5, per_page=5, session=mock_session)
    assert len(articles) == 1
    _, kwargs = mock_session.get.call_args
    assert kwargs["params"]["sort_by"] == "created_at"
    assert kwargs["params"]["sort_order"] == "desc"


def test_sync_fails_fast_when_runtime_directory_is_not_writable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = _InMemoryGeminiClient()
    uploader = _build_uploader(fake_client)
    fetch_called = False

    def should_not_be_called(**_: object) -> list[Article]:
        nonlocal fetch_called
        fetch_called = True
        return []

    def deny_mkdir(self: Path, *args: object, **kwargs: object) -> None:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "mkdir", deny_mkdir)

    with pytest.raises(StateError, match="Runtime directory is not writable"):
        run_sync(
            uploader=uploader,
            articles_dir=tmp_path / "articles",
            state_path=tmp_path / "upload_manifest.json",
            dry_run=False,
            fetch_fn=should_not_be_called,
        )
    assert fetch_called is False


def test_dry_run_skips_write_permission_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_client = _InMemoryGeminiClient()
    uploader = _build_uploader(fake_client)

    def deny_mkdir(self: Path, *args: object, **kwargs: object) -> None:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "mkdir", deny_mkdir)

    summary = run_sync(
        uploader=uploader,
        articles_dir=tmp_path / "articles",
        state_path=tmp_path / "upload_manifest.json",
        dry_run=True,
        fetch_fn=lambda **_: [],
    )
    assert summary.dry_run is True
    assert summary.failed == 0
