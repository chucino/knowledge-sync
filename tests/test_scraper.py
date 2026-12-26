"""Unit tests for Zendesk Help Center scraper in src/scraper.py."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from src.scraper import (
    Article,
    ScraperError,
    fetch_article_by_id,
    fetch_articles,
)


def _raw_article(
    article_id: int,
    *,
    title: str | None = None,
    html_url: str | None = None,
    body: str | None = "<p>Article body</p>",
    updated_at: str | None = "2026-12-23T00:00:00Z",
    draft: bool = False,
) -> dict:
    return {
        "id": article_id,
        "title": title if title is not None else f"Article {article_id}",
        "html_url": html_url
        if html_url is not None
        else f"https://support.optisigns.com/hc/en-us/articles/{article_id}",
        "body": body,
        "updated_at": updated_at,
        "draft": draft,
    }


def _mock_response(
    *,
    status_code: int = 200,
    payload: object | None = None,
    headers: dict[str, str] | None = None,
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    if payload is not None:
        resp.json.return_value = payload
    else:
        resp.json.side_effect = ValueError("No JSON")
    return resp


def test_fetch_articles_returns_valid_articles_with_explicit_sort() -> None:
    session = MagicMock()
    session.get.return_value = _mock_response(
        payload={
            "articles": [_raw_article(101), _raw_article(102)],
            "next_page": None,
        }
    )

    articles = fetch_articles(
        limit=10,
        per_page=20,
        required_article_ids=(),
        session=session,
    )

    assert len(articles) == 2
    assert all(isinstance(a, Article) for a in articles)
    assert [a.id for a in articles] == [101, 102]
    _, kwargs = session.get.call_args
    assert kwargs["params"]["sort_by"] == "created_at"
    assert kwargs["params"]["sort_order"] == "desc"


def test_fetch_articles_handles_multi_page_pagination_and_stops_at_limit() -> None:
    session = MagicMock()
    page1 = _mock_response(
        payload={
            "articles": [_raw_article(1), _raw_article(2)],
            "next_page": "https://support.optisigns.com/api/v2/help_center/en-us/articles.json?page=2&per_page=2",
        }
    )
    page2 = _mock_response(
        payload={
            "articles": [_raw_article(3), _raw_article(4)],
            "next_page": "https://support.optisigns.com/api/v2/help_center/en-us/articles.json?page=3&per_page=2",
        }
    )
    session.get.side_effect = [page1, page2]

    articles = fetch_articles(
        limit=3,
        per_page=2,
        required_article_ids=(),
        session=session,
    )

    assert [a.id for a in articles] == [1, 2, 3]
    assert session.get.call_count == 2


def test_discovery_continues_past_limit_until_a_tracked_article() -> None:
    session = MagicMock()
    session.get.side_effect = [
        _mock_response(payload={"articles": [_raw_article(5), _raw_article(4)], "next_page": "page-2"}),
        _mock_response(payload={"articles": [_raw_article(3), _raw_article(2)], "next_page": "page-3"}),
        _mock_response(payload={"articles": [_raw_article(1)], "next_page": None}),
    ]
    articles = fetch_articles(
        limit=2, per_page=2, required_article_ids=(), tracked_article_ids=iter([2]), session=session
    )
    assert [article.id for article in articles] == [5, 4, 3, 2]
    assert session.get.call_count == 2


def test_repeated_pagination_url_fails_instead_of_looping() -> None:
    session = MagicMock()
    session.get.side_effect = [
        _mock_response(payload={"articles": [_raw_article(1)], "next_page": "page-2"}),
        _mock_response(payload={"articles": [_raw_article(1)], "next_page": "page-2"}),
    ]
    with pytest.raises(ScraperError, match="repeated page"):
        fetch_articles(limit=5, required_article_ids=(), session=session)


def test_fetch_articles_deduplicates_ids_and_skips_drafts_or_missing_fields() -> None:
    session = MagicMock()
    session.get.return_value = _mock_response(
        payload={
            "articles": [
                _raw_article(101),
                _raw_article(101, title="Duplicate 101"),
                _raw_article(102, draft=True),
                _raw_article(103, body="   "),
                {"id": "not-an-int", "title": "Bad", "html_url": "u", "body": "b", "updated_at": "t"},
                _raw_article(104),
            ],
            "next_page": None,
        }
    )

    articles = fetch_articles(
        limit=10,
        per_page=10,
        required_article_ids=(),
        session=session,
    )
    assert [a.id for a in articles] == [101, 104]


def test_fetch_articles_fetches_required_and_tracked_ids_directly() -> None:
    session = MagicMock()
    list_resp = _mock_response(
        payload={"articles": [_raw_article(10)], "next_page": None}
    )
    req_resp = _mock_response(payload={"article": _raw_article(360051014713)})
    tracked_resp = _mock_response(payload={"article": _raw_article(999)})
    session.get.side_effect = [list_resp, req_resp, tracked_resp]

    articles = fetch_articles(
        limit=5,
        per_page=5,
        required_article_ids=(360051014713,),
        tracked_article_ids=(10, 999),
        session=session,
    )
    assert [a.id for a in articles] == [10, 360051014713, 999]
    assert session.get.call_count == 3


def test_fetch_articles_raises_when_required_article_is_inaccessible() -> None:
    session = MagicMock()
    list_resp = _mock_response(payload={"articles": [_raw_article(10)], "next_page": None})
    not_found = _mock_response(status_code=404)
    session.get.side_effect = [list_resp, not_found]

    with pytest.raises(ScraperError, match="Required article id=360051014713"):
        fetch_articles(
            limit=5,
            per_page=5,
            required_article_ids=(360051014713,),
            session=session,
        )


def test_timeout_and_connection_error_retry_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.scraper.time.sleep", lambda _: None)
    session = MagicMock()
    session.get.side_effect = [
        requests.Timeout("read timed out"),
        requests.ConnectionError("connection reset"),
        _mock_response(payload={"articles": [_raw_article(1)], "next_page": None}),
    ]

    articles = fetch_articles(
        limit=5,
        per_page=5,
        required_article_ids=(),
        max_retries=3,
        session=session,
    )
    assert [a.id for a in articles] == [1]
    assert session.get.call_count == 3

    session.get.reset_mock()
    session.get.side_effect = requests.Timeout("always timeout")
    with pytest.raises(ScraperError, match="after 3 attempts"):
        fetch_articles(limit=5, per_page=5, required_article_ids=(), max_retries=3, session=session)
    assert session.get.call_count == 3


def test_transient_http_500_503_and_429_retry_with_valid_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("src.scraper.time.sleep", lambda s: sleeps.append(s))

    session = MagicMock()
    session.get.side_effect = [
        _mock_response(status_code=429, headers={"Retry-After": "3"}),
        _mock_response(status_code=503),
        _mock_response(payload={"articles": [_raw_article(7)], "next_page": None}),
    ]

    articles = fetch_articles(
        limit=5,
        per_page=5,
        required_article_ids=(),
        max_retries=3,
        session=session,
    )
    assert [a.id for a in articles] == [7]
    assert sleeps[0] == 3.0
    assert len(sleeps) == 2


def test_http_429_with_excessive_retry_after_aborts_without_under_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("src.scraper.time.sleep", lambda s: sleeps.append(s))

    session = MagicMock()
    session.get.return_value = _mock_response(status_code=429, headers={"Retry-After": "120"})

    with pytest.raises(ScraperError, match="exceeding limit"):
        fetch_articles(
            limit=5,
            per_page=5,
            required_article_ids=(),
            max_retries=3,
            session=session,
        )
    assert sleeps == []
    assert session.get.call_count == 1


def test_http_500_exhausted_retries_raises_scraper_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.scraper.time.sleep", lambda _: None)
    session = MagicMock()
    session.get.return_value = _mock_response(status_code=500)

    with pytest.raises(ScraperError, match="HTTP 500"):
        fetch_articles(limit=5, per_page=5, required_article_ids=(), max_retries=2, session=session)
    assert session.get.call_count == 2


@pytest.mark.parametrize("status_code", [401, 403, 404])
def test_fetch_article_by_id_returns_none_for_401_403_404(status_code: int) -> None:
    session = MagicMock()
    session.get.return_value = _mock_response(status_code=status_code)

    result = fetch_article_by_id(12345, session=session)
    assert result is None
    assert session.get.call_count == 1


def test_fetch_article_by_id_propagates_transient_503_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.scraper.time.sleep", lambda _: None)
    session = MagicMock()
    session.get.return_value = _mock_response(status_code=503)

    with pytest.raises(ScraperError, match="HTTP 503"):
        fetch_article_by_id(12345, max_retries=2, session=session)
