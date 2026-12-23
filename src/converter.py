"""HTML cleaning and deterministic Markdown conversion for Help Center articles."""

from __future__ import annotations

import logging
from pathlib import Path
import re
import unicodedata

from bs4 import BeautifulSoup, Comment, Tag
from markdownify import MarkdownConverter

from src.scraper import Article

logger = logging.getLogger(__name__)

# Tags that never carry article documentation content.
UNWANTED_TAGS = frozenset(
    {
        "script",
        "style",
        "noscript",
        "nav",
        "header",
        "footer",
        "form",
        "button",
        "input",
        "select",
        "textarea",
        "svg",
        "canvas",
        "template",
    }
)

# Explicit class/id tokens identifying ads, navigation, or tracking chrome.
UNWANTED_ATTR_TOKENS = frozenset(
    {
        "ad",
        "ads",
        "advert",
        "advertisement",
        "adsense",
        "ad-banner",
        "ad-container",
        "breadcrumb",
        "breadcrumbs",
        "cookie-banner",
        "cookie-notice",
        "nav-menu",
        "navigation",
        "share-buttons",
        "social-share",
        "tracking-pixel",
    }
)

TRACKING_IFRAME_DOMAINS = (
    "googletagmanager.com",
    "doubleclick.net",
    "googleadservices.com",
    "facebook.com/tr",
)

EMPTY_REMOVABLE_TAGS = frozenset({"p", "span", "div", "section", "font"})
MEANINGFUL_CHILD_TAGS = frozenset({"img", "a", "iframe", "pre", "code", "table", "hr", "video"})

MAX_SLUG_LENGTH = 80
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")


class _ArticleMarkdownConverter(MarkdownConverter):
    """Markdownify converter configured to preserve code language hints."""

    def convert_pre(self, el: Tag, text: str, parent_tags: set[str]) -> str:
        if not text:
            return ""
        code_el = el.find("code")
        language = ""
        if isinstance(code_el, Tag):
            for cls in code_el.get("class") or []:
                if cls.startswith("language-"):
                    language = cls[len("language-") :].strip()
                    break
                if cls.startswith("lang-"):
                    language = cls[len("lang-") :].strip()
                    break
        code_text = text.strip("\n")
        return f"\n\n```{language}\n{code_text}\n```\n\n"


def _has_unwanted_marker(tag: Tag) -> bool:
    """Return True if a tag is explicitly marked as nav, ad, or tracking."""
    role = (tag.get("role") or "").strip().lower()
    if role in {"navigation", "banner", "complementary"} and tag.name != "aside":
        return True

    tokens: set[str] = set()
    tag_id = tag.get("id")
    if isinstance(tag_id, str) and tag_id.strip():
        tokens.add(tag_id.strip().lower())
    for cls in tag.get("class") or []:
        if isinstance(cls, str) and cls.strip():
            tokens.add(cls.strip().lower())

    return bool(tokens & UNWANTED_ATTR_TOKENS)


def _is_tracking_pixel(img: Tag) -> bool:
    """Return True if an <img> tag looks like a 1x1 tracking pixel."""
    src = (img.get("src") or "").strip()
    if not src:
        return True
    width = str(img.get("width") or "").strip()
    height = str(img.get("height") or "").strip()
    return width in {"0", "1"} and height in {"0", "1"}


def clean_html(html: str) -> str:
    """Clean article HTML by removing scripts, styles, nav/ads, comments, and empty noise."""
    if not html or not html.strip():
        return ""

    soup = BeautifulSoup(html, "html.parser")

    # 1. Remove HTML comments.
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()

    # 2. Remove clearly non-content tags.
    for tag in soup.find_all(UNWANTED_TAGS):
        tag.decompose()

    # 3. Remove elements explicitly marked as ads/navigation/tracking.
    for tag in list(soup.find_all(True)):
        if tag.parent is None:
            continue
        if _has_unwanted_marker(tag):
            tag.decompose()

    # 4. Preserve useful embedded video/content iframes as links; drop tracker iframes.
    for iframe in list(soup.find_all("iframe")):
        src = (iframe.get("src") or "").strip()
        lower_src = src.lower()
        if not src or any(domain in lower_src for domain in TRACKING_IFRAME_DOMAINS):
            iframe.decompose()
            continue
        label = (iframe.get("title") or "Embedded video").strip()
        p_tag = soup.new_tag("p")
        a_tag = soup.new_tag("a", href=src)
        a_tag.string = label
        p_tag.append(a_tag)
        iframe.replace_with(p_tag)

    # 5. Drop empty/tracking images while keeping meaningful screenshots/diagrams.
    for img in list(soup.find_all("img")):
        if _is_tracking_pixel(img):
            img.decompose()

    # 6. Remove empty wrapper tags that hold no text and no meaningful child elements.
    for tag in reversed(list(soup.find_all(EMPTY_REMOVABLE_TAGS))):
        if tag.parent is None:
            continue
        text = tag.get_text().replace("\u00a0", "").strip()
        if not text and tag.find(MEANINGFUL_CHILD_TAGS) is None:
            tag.decompose()

    return str(soup)


def _normalize_markdown(markdown_text: str) -> str:
    """Normalize whitespace and blank lines outside fenced code blocks."""
    raw_lines = markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    normalized: list[str] = []
    in_code_block = False
    blank_run = 0

    for line in raw_lines:
        if _FENCE_RE.match(line):
            in_code_block = not in_code_block
            normalized.append(line.rstrip())
            blank_run = 0
            continue

        if in_code_block:
            normalized.append(line)
            continue

        cleaned_line = line.replace("\u00a0", " ").rstrip()
        if not cleaned_line:
            blank_run += 1
            if blank_run <= 1 and normalized:
                normalized.append("")
        else:
            blank_run = 0
            normalized.append(cleaned_line)

    while normalized and normalized[-1] == "":
        normalized.pop()

    return "\n".join(normalized)


def html_to_markdown(html: str) -> str:
    """Convert cleaned HTML into deterministic, clean Markdown."""
    cleaned = clean_html(html)
    if not cleaned.strip():
        return ""

    converter = _ArticleMarkdownConverter(
        heading_style="ATX",
        bullets="-",
        strong_em_symbol="*",
    )
    raw_md = converter.convert(cleaned)
    return _normalize_markdown(raw_md)


def _strip_duplicate_title(body_md: str, title: str) -> str:
    """Remove a leading Markdown heading if it duplicates the article title."""
    lines = body_md.split("\n")
    if not lines:
        return body_md

    match = _HEADING_RE.match(lines[0].strip())
    if not match:
        return body_md

    heading_text = re.sub(r"\s+", " ", match.group(1)).strip().casefold()
    expected_title = re.sub(r"\s+", " ", title).strip().casefold()
    if heading_text != expected_title:
        return body_md

    remaining = lines[1:]
    while remaining and not remaining[0].strip():
        remaining.pop(0)
    return "\n".join(remaining)


def article_to_markdown(article: Article) -> str:
    """Render an Article into the standard Markdown document format."""
    title = article.title.strip()
    url = article.html_url.strip()
    if not title:
        raise ValueError(f"Article id={article.id} has an empty title.")
    if not url:
        raise ValueError(f"Article id={article.id} has an empty html_url.")

    body_md = html_to_markdown(article.body)
    body_md = _strip_duplicate_title(body_md, title)

    parts = [f"# {title}", f"Article URL: {url}"]
    if body_md:
        parts.append(body_md)

    return "\n\n".join(parts) + "\n"


def generate_filename(article: Article, *, max_slug_length: int = MAX_SLUG_LENGTH) -> str:
    """Build a cross-platform safe, deterministic filename: <article-id>-<slug>.md."""
    normalized = unicodedata.normalize("NFKD", article.title)
    ascii_title = normalized.encode("ascii", "ignore").decode("ascii").lower()
    slug = _NON_ALNUM_RE.sub("-", ascii_title).strip("-")
    if len(slug) > max_slug_length:
        slug = slug[:max_slug_length].rstrip("-")
    if not slug:
        slug = "article"
    return f"{article.id}-{slug}.md"


def save_article(article: Article, output_dir: Path) -> Path:
    """Convert an Article to Markdown and save it safely with UTF-8 + LF newlines."""
    resolved_dir = output_dir.resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)

    filename = generate_filename(article)
    target_path = (resolved_dir / filename).resolve()
    if target_path.parent != resolved_dir:
        raise ValueError(f"Unsafe target path outside output directory: {target_path}")

    markdown_content = article_to_markdown(article)
    with target_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(markdown_content)

    # Remove any stale file for the same Article ID only after the new file is written.
    prefix = f"{article.id}-"
    for existing in resolved_dir.glob(f"{prefix}*.md"):
        if existing.resolve() != target_path:
            logger.info("Removing outdated slug file %s in favor of %s.", existing.name, filename)
            existing.unlink()

    return target_path
