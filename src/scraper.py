"""Zendesk Help Center API scraper for fetching support articles."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
import time
from typing import Any, Iterable, Sequence

import requests

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://support.optisigns.com/api/v2/help_center/en-us"
DEFAULT_REQUIRED_ARTICLE_IDS: tuple[int, ...] = (360051014713,)
DEFAULT_ARTICLE_LIMIT = 50
TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
MAX_RETRY_AFTER_SECONDS = 60.0


class ScraperError(RuntimeError):
    """Raised when articles cannot be fetched from the Help Center API."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ArticleNotAccessibleError(ScraperError):
    """Raised when an article does not exist or is not publicly accessible (401/403/404)."""


@dataclass(frozen=True)
class Article:
    """Normalized raw article payload returned by Zendesk Help Center API."""

    id: int
    title: str
    html_url: str
    body: str
    updated_at: str


def _parse_retry_after(header_value: str | None, fallback_delay: float) -> float:
    """Parse Retry-After header (seconds or HTTP-date) without under-waiting.

    Raises:
        ScraperError: If the server asks us to wait longer than MAX_RETRY_AFTER_SECONDS.
    """
    if not header_value:
        return fallback_delay

    raw = header_value.strip()
    seconds: float | None = None
    try:
        seconds = float(raw)
    except ValueError:
        try:
            retry_dt = parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            return fallback_delay
        if retry_dt.tzinfo is None:
            retry_dt = retry_dt.replace(tzinfo=timezone.utc)
        seconds = (retry_dt - datetime.now(timezone.utc)).total_seconds()

    if seconds < 0:
        return fallback_delay
    if seconds > MAX_RETRY_AFTER_SECONDS:
        raise ScraperError(
            f"Server requested Retry-After={seconds:.1f}s, exceeding limit of {MAX_RETRY_AFTER_SECONDS:.0f}s.",
            status_code=429,
        )
    return max(seconds, 0.0)


def _request_json(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    timeout: float = 15.0,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
) -> dict[str, Any]:
    """Send a GET request with bounded retries and return parsed JSON object."""
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            response = session.get(url, params=params, timeout=timeout)
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = exc
            if attempt == max_retries:
                break
            delay = backoff_seconds * (2 ** (attempt - 1))
            logger.warning(
                "Network error on %s (attempt %d/%d): %s. Retrying in %.1fs.",
                url,
                attempt,
                max_retries,
                exc,
                delay,
            )
            time.sleep(delay)
            continue
        except requests.RequestException as exc:
            raise ScraperError(f"Request failed for {url}: {exc}") from exc

        status = response.status_code
        if status in TRANSIENT_STATUS_CODES:
            if attempt == max_retries:
                raise ScraperError(
                    f"HTTP {status} from {url} after {max_retries} attempts."
                )
            default_delay = backoff_seconds * (2 ** (attempt - 1))
            delay = (
                _parse_retry_after(response.headers.get("Retry-After"), default_delay)
                if status == 429
                else default_delay
            )
            logger.warning(
                "Transient HTTP %d on %s (attempt %d/%d). Retrying in %.1fs.",
                status,
                url,
                attempt,
                max_retries,
                delay,
            )
            time.sleep(delay)
            continue

        if status in (401, 403, 404):
            raise ArticleNotAccessibleError(
                f"HTTP {status} (not publicly accessible or not found) for {url}.",
                status_code=status,
            )

        if status >= 400:
            raise ScraperError(
                f"HTTP {status} error while requesting {url}.",
                status_code=status,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ScraperError(f"Invalid JSON payload from {url}.") from exc

        if not isinstance(payload, dict):
            raise ScraperError(f"Expected JSON object from {url}, got {type(payload).__name__}.")

        return payload

    raise ScraperError(
        f"Failed to fetch {url} after {max_retries} attempts: {last_error}"
    ) from last_error


def _parse_article(raw: Any) -> Article | None:
    """Validate and convert a raw Zendesk article dict into an Article."""
    if not isinstance(raw, dict):
        logger.warning("Skipping malformed article entry: expected dict, got %s.", type(raw).__name__)
        return None

    if raw.get("draft") is True:
        logger.debug("Skipping draft article id=%s.", raw.get("id"))
        return None

    article_id = raw.get("id")
    title = raw.get("title")
    html_url = raw.get("html_url")
    body = raw.get("body")
    updated_at = raw.get("updated_at")

    if not isinstance(article_id, int) or isinstance(article_id, bool):
        logger.warning("Skipping article with invalid id: %r", article_id)
        return None

    if not all(
        isinstance(field, str) and field.strip()
        for field in (title, html_url, body, updated_at)
    ):
        logger.warning(
            "Skipping article id=%d due to missing or empty required fields.",
            article_id,
        )
        return None

    return Article(
        id=article_id,
        title=title.strip(),
        html_url=html_url.strip(),
        body=body,
        updated_at=updated_at.strip(),
    )


def fetch_article_by_id(
    article_id: int,
    *,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 15.0,
    max_retries: int = 3,
    session: requests.Session | None = None,
) -> Article | None:
    """Fetch a single public Help Center article by its stable Article ID."""
    url = f"{base_url.rstrip('/')}/articles/{article_id}.json"
    owns_session = session is None
    http = session or requests.Session()
    http.headers.setdefault("Accept", "application/json")
    http.headers.setdefault("User-Agent", "knowledge-sync/1.0")

    try:
        payload = _request_json(http, url, timeout=timeout, max_retries=max_retries)
    except ArticleNotAccessibleError as exc:
        logger.warning(
            "Article id=%d is not publicly accessible or not found (HTTP %s); skipping.",
            article_id,
            exc.status_code,
        )
        return None
    finally:
        if owns_session:
            http.close()

    raw_article = payload.get("article")
    return _parse_article(raw_article)


def fetch_articles(
    *,
    base_url: str = DEFAULT_BASE_URL,
    limit: int = DEFAULT_ARTICLE_LIMIT,
    per_page: int = 20,
    required_article_ids: Sequence[int] = DEFAULT_REQUIRED_ARTICLE_IDS,
    tracked_article_ids: Iterable[int] = (),
    timeout: float = 15.0,
    max_retries: int = 3,
    session: requests.Session | None = None,
) -> list[Article]:
    """Fetch public Help Center articles with pagination, deduplication, and pinned IDs.

    Discovery explicitly requests newest articles first (sort_by=created_at,
    sort_order=desc) up to `limit`, then fetches any missing `required_article_ids`
    and `tracked_article_ids` individually. When tracking an existing collection,
    continue past the initial limit until a tracked article is encountered so a
    burst of newly created articles is not truncated.

    Args:
        base_url: Base Zendesk Help Center API URL for the target locale.
        limit: Initial discovery target before checking for a tracked article.
        per_page: Number of articles requested per page (1..100).
        required_article_ids: Article IDs guaranteed to be included if publicly accessible.
        tracked_article_ids: Previously synced Article IDs to re-fetch for incremental sync.
        timeout: HTTP request timeout in seconds.
        max_retries: Maximum retry attempts for transient errors.
        session: Optional requests.Session for connection reuse or testing.

    Returns:
        Deduplicated list of validated Article objects.
    """
    if limit <= 0:
        raise ValueError("limit must be a positive integer.")
    if not 1 <= per_page <= 100:
        raise ValueError("per_page must be between 1 and 100.")

    owns_session = session is None
    http = session or requests.Session()
    http.headers.setdefault("Accept", "application/json")
    http.headers.setdefault("User-Agent", "knowledge-sync/1.0")

    articles: list[Article] = []
    seen_ids: set[int] = set()
    tracked_ids = set(tracked_article_ids)
    found_tracked = False
    visited_pages: set[str] = set()
    next_url: str | None = f"{base_url.rstrip('/')}/articles.json"
    params: dict[str, Any] | None = {
        "per_page": per_page,
        "page": 1,
        "sort_by": "created_at",
        "sort_order": "desc",
    }
    pages_fetched = 0

    try:
        while next_url and (len(articles) < limit or (tracked_ids and not found_tracked)):
            if next_url in visited_pages:
                raise ScraperError("Zendesk pagination returned a repeated page URL.")
            visited_pages.add(next_url)
            pages_fetched += 1
            logger.info("Fetching articles page %d: %s", pages_fetched, next_url)
            payload = _request_json(
                http,
                next_url,
                params=params,
                timeout=timeout,
                max_retries=max_retries,
            )
            # Subsequent pages already encode query params in Zendesk's next_page URL.
            params = None

            raw_articles = payload.get("articles")
            if not isinstance(raw_articles, list):
                raise ScraperError("Zendesk API response is missing the 'articles' list.")

            if not raw_articles:
                logger.info("Received empty articles list on page %d; stopping pagination.", pages_fetched)
                break

            for raw in raw_articles:
                article = _parse_article(raw)
                if article is None:
                    continue
                if article.id in seen_ids:
                    logger.debug("Skipping duplicate article id=%d.", article.id)
                    continue
                seen_ids.add(article.id)
                articles.append(article)
                found_tracked = found_tracked or article.id in tracked_ids
                if len(articles) >= limit and (not tracked_ids or found_tracked):
                    break

            next_page = payload.get("next_page")
            next_url = next_page if isinstance(next_page, str) and next_page.strip() else None

        pinned_ids = list(dict.fromkeys([*required_article_ids, *sorted(tracked_ids)]))
        for pinned_id in pinned_ids:
            if pinned_id in seen_ids:
                continue
            logger.info("Fetching pinned article id=%d directly.", pinned_id)
            article = fetch_article_by_id(
                pinned_id,
                base_url=base_url,
                timeout=timeout,
                max_retries=max_retries,
                session=http,
            )
            if article is not None:
                seen_ids.add(article.id)
                articles.append(article)
            elif pinned_id in required_article_ids:
                raise ScraperError(f"Required article id={pinned_id} could not be fetched.")
    finally:
        if owns_session:
            http.close()

    logger.info(
        "Scraping finished: fetched %d unique articles across %d paginated page(s).",
        len(articles),
        pages_fetched,
    )
    return articles
