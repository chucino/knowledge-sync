"""Entry point for Knowledge Sync (Phase 1: scraper verification)."""

from __future__ import annotations

import logging
import os
import sys

from dotenv import load_dotenv

from src.scraper import (
    DEFAULT_BASE_URL,
    DEFAULT_REQUIRED_ARTICLE_IDS,
    ScraperError,
    fetch_articles,
)


def _parse_int_list(raw: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
    """Parse a comma-separated environment variable into a tuple of ints."""
    if not raw or not raw.strip():
        return default
    return tuple(int(item.strip()) for item in raw.split(",") if item.strip())


def main() -> int:
    """Run Phase 1 live scraping verification."""
    load_dotenv()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger(__name__)

    base_url = os.getenv("HELP_CENTER_BASE_URL", DEFAULT_BASE_URL)
    limit = int(os.getenv("ARTICLE_LIMIT", "45"))
    per_page = int(os.getenv("ARTICLES_PER_PAGE", "20"))
    required_ids = _parse_int_list(
        os.getenv("REQUIRED_ARTICLE_IDS"),
        DEFAULT_REQUIRED_ARTICLE_IDS,
    )

    try:
        articles = fetch_articles(
            base_url=base_url,
            limit=limit,
            per_page=per_page,
            required_article_ids=required_ids,
        )
    except (ScraperError, ValueError) as exc:
        logger.error("Scraper failed: %s", exc)
        return 1

    unique_ids = {article.id for article in articles}
    logger.info("Total articles fetched: %d (unique IDs: %d)", len(articles), len(unique_ids))

    for req_id in required_ids:
        matched = next((a for a in articles if a.id == req_id), None)
        if matched:
            logger.info(
                "Verified required article: id=%d | title=%r | url=%s | updated_at=%s | body_chars=%d",
                matched.id,
                matched.title,
                matched.html_url,
                matched.updated_at,
                len(matched.body),
            )
        else:
            logger.error("Missing required article id=%d", req_id)
            return 1

    logger.info("Sample fetched articles (first 5):")
    for article in articles[:5]:
        logger.info(
            "  - id=%d | title=%r | updated_at=%s | body_chars=%d",
            article.id,
            article.title,
            article.updated_at,
            len(article.body),
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
