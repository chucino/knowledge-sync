"""Single-run entry point for Knowledge Sync incremental synchronization."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

from src.scraper import DEFAULT_ARTICLE_LIMIT, DEFAULT_BASE_URL, DEFAULT_REQUIRED_ARTICLE_IDS, ScraperError
from src.state import DEFAULT_STATE_PATH, StateError
from src.sync import run_sync
from src.uploader import (
    DEFAULT_MAX_OVERLAP_TOKENS,
    DEFAULT_MAX_TOKENS_PER_CHUNK,
    ChunkingSettings,
    GeminiUploader,
    UploaderError,
)

DEFAULT_ARTICLES_DIR = Path("articles")


def _parse_int_list(raw: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
    """Parse a comma-separated environment variable into a tuple of ints."""
    if not raw or not raw.strip():
        return default
    return tuple(int(item.strip()) for item in raw.split(",") if item.strip())


def main(argv: list[str] | None = None) -> int:
    """Run one incremental synchronization pass and exit with 0 on success."""
    parser = argparse.ArgumentParser(
        description="Synchronize OptiSigns Help Center articles to Gemini File Search Store."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect Zendesk articles and remote store without uploading, deleting, or writing state.",
    )
    args = parser.parse_args(argv)

    load_dotenv()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("google_genai").setLevel(logging.WARNING)
    logger = logging.getLogger(__name__)

    try:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        store_name = os.getenv("FILE_SEARCH_STORE_NAME", "").strip()
        base_url = os.getenv("HELP_CENTER_BASE_URL", DEFAULT_BASE_URL).strip()
        limit = int(os.getenv("ARTICLE_LIMIT", str(DEFAULT_ARTICLE_LIMIT)))
        per_page = int(os.getenv("ARTICLES_PER_PAGE", "20"))
        required_ids = _parse_int_list(
            os.getenv("REQUIRED_ARTICLE_IDS"),
            DEFAULT_REQUIRED_ARTICLE_IDS,
        )
        articles_dir = Path(os.getenv("ARTICLES_DIR", str(DEFAULT_ARTICLES_DIR)))
        state_path = Path(os.getenv("STATE_PATH", str(DEFAULT_STATE_PATH)))
        max_tokens = int(os.getenv("CHUNK_MAX_TOKENS", str(DEFAULT_MAX_TOKENS_PER_CHUNK)))
        overlap_tokens = int(os.getenv("CHUNK_OVERLAP_TOKENS", str(DEFAULT_MAX_OVERLAP_TOKENS)))

        uploader = GeminiUploader(
            store_name=store_name,
            api_key=api_key,
            chunking=ChunkingSettings(
                max_tokens_per_chunk=max_tokens,
                max_overlap_tokens=overlap_tokens,
            ),
        )
        summary = run_sync(
            uploader=uploader,
            articles_dir=articles_dir,
            state_path=state_path,
            base_url=base_url,
            limit=limit,
            per_page=per_page,
            required_article_ids=required_ids,
            dry_run=args.dry_run,
        )
    except (StateError, ScraperError, UploaderError, ValueError) as exc:
        logger.error("Synchronization failed: %s", exc)
        return 1

    if summary.failed > 0:
        logger.error("Synchronization completed with %d failed article(s).", summary.failed)
        return 1

    if summary.missing_tracked_articles > 0:
        logger.error(
            "Synchronization incomplete: %d tracked article(s) could not be fetched from Zendesk.",
            summary.missing_tracked_articles,
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
