"""Entry point for Knowledge Sync (Phase 2: scrape + convert to Markdown)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import time

from dotenv import load_dotenv

from src.converter import save_article
from src.scraper import (
    DEFAULT_BASE_URL,
    DEFAULT_REQUIRED_ARTICLE_IDS,
    ScraperError,
    fetch_articles,
)

MIN_REQUIRED_ARTICLES = 30
DEFAULT_ARTICLES_DIR = Path("articles")


def _parse_int_list(raw: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
    """Parse a comma-separated environment variable into a tuple of ints."""
    if not raw or not raw.strip():
        return default
    return tuple(int(item.strip()) for item in raw.split(",") if item.strip())


def main() -> int:
    """Run Phase 2 pipeline: fetch Help Center articles and save clean Markdown files."""
    start_time = time.monotonic()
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
    output_dir = Path(os.getenv("ARTICLES_DIR", str(DEFAULT_ARTICLES_DIR)))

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

    saved_paths: list[Path] = []
    failed_count = 0

    for article in articles:
        try:
            saved_path = save_article(article, output_dir)
            saved_paths.append(saved_path)
        except (OSError, ValueError) as exc:
            failed_count += 1
            logger.error("Failed to convert/save article id=%d: %s", article.id, exc)

    duration = time.monotonic() - start_time
    logger.info(
        "Conversion summary | fetched=%d | converted=%d | saved=%d | failed=%d | duration=%.2fs",
        len(articles),
        len(saved_paths),
        len(saved_paths),
        failed_count,
        duration,
    )

    if failed_count > 0:
        logger.error("Pipeline finished with %d conversion failure(s).", failed_count)
        return 1

    if len(saved_paths) < MIN_REQUIRED_ARTICLES:
        logger.error(
            "Converted articles (%d) is below minimum threshold (%d).",
            len(saved_paths),
            MIN_REQUIRED_ARTICLES,
        )
        return 1

    fetched_ids = {article.id for article in articles}
    missing_required = [req_id for req_id in required_ids if req_id not in fetched_ids]
    if missing_required:
        logger.error("Missing required article IDs: %s", missing_required)
        return 1

    for req_id in required_ids:
        matched_article = next(a for a in articles if a.id == req_id)
        matched_file = next(
            (p for p in saved_paths if p.name.startswith(f"{req_id}-")),
            None,
        )
        logger.info(
            "Verified required article: id=%d | title=%r | file=%s",
            matched_article.id,
            matched_article.title,
            matched_file.name if matched_file else "NOT FOUND",
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
