"""Unit tests for HTML cleaning and Markdown conversion in src/converter.py."""

from __future__ import annotations

from pathlib import Path

from src.converter import (
    article_to_markdown,
    clean_html,
    generate_filename,
    html_to_markdown,
    save_article,
)
from src.scraper import Article


def _make_article(
    *,
    article_id: int = 360051014713,
    title: str = "How to Use YouTube with OptiSigns",
    html_url: str = "https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns",
    body: str = "<p>Hello</p>",
    updated_at: str = "2026-11-25T18:07:32Z",
) -> Article:
    return Article(
        id=article_id,
        title=title,
        html_url=html_url,
        body=body,
        updated_at=updated_at,
    )


def test_headings_are_converted_correctly() -> None:
    html = "<h2>Overview</h2><p>Intro text.</p><h3>Steps</h3><p>Details.</p>"
    md = html_to_markdown(html)
    assert "## Overview" in md
    assert "### Steps" in md


def test_relative_links_are_preserved() -> None:
    html = '<p>See <a href="/hc/en-us/articles/12345">Related Guide</a> and <a href="https://example.com">External</a>.</p>'
    md = html_to_markdown(html)
    assert "[Related Guide](/hc/en-us/articles/12345)" in md
    assert "[External](https://example.com)" in md


def test_code_blocks_and_indentation_are_preserved() -> None:
    html = (
        '<pre><code class="language-python">'
        "def greet(name):\n"
        "    if name:\n"
        '        return f"Hello {name}"\n'
        "</code></pre>"
    )
    md = html_to_markdown(html)
    expected_block = (
        "```python\n"
        "def greet(name):\n"
        "    if name:\n"
        '        return f"Hello {name}"\n'
        "```"
    )
    assert expected_block in md


def test_ordered_and_unordered_lists_are_converted() -> None:
    html = (
        "<ol><li>First step</li><li>Second step</li></ol>"
        "<ul><li>Bullet A</li><li>Bullet B</li></ul>"
    )
    md = html_to_markdown(html)
    assert "1. First step" in md
    assert "2. Second step" in md
    assert "- Bullet A" in md
    assert "- Bullet B" in md


def test_scripts_styles_nav_and_ads_are_removed() -> None:
    html = (
        "<!-- secret comment -->"
        "<script>alert('x')</script>"
        "<style>.x { color: red; }</style>"
        "<nav><a href='/home'>Home</a></nav>"
        '<div class="advertisement">Buy now!</div>'
        "<aside class='note'><p>Important tip for users.</p></aside>"
        "<p>Actual article content.</p>"
    )
    cleaned = clean_html(html)
    md = html_to_markdown(cleaned)
    assert "alert" not in md
    assert "color: red" not in md
    assert "Home" not in md
    assert "Buy now!" not in md
    assert "secret comment" not in md
    assert "Important tip for users." in md
    assert "Actual article content." in md


def test_tables_are_preserved() -> None:
    html = (
        "<table>"
        "<thead><tr><th>Plan</th><th>Screens</th></tr></thead>"
        "<tbody><tr><td>Standard</td><td>10</td></tr></tbody>"
        "</table>"
    )
    md = html_to_markdown(html)
    assert "| Plan | Screens |" in md
    assert "| Standard | 10 |" in md


def test_article_url_and_title_header_added() -> None:
    article = _make_article(body="<p>Click Files/Assets to add YouTube.</p>")
    md = article_to_markdown(article)
    assert md.startswith(
        "# How to Use YouTube with OptiSigns\n\n"
        "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns\n\n"
    )
    assert "Click Files/Assets to add YouTube." in md


def test_unicode_content_is_preserved() -> None:
    article = _make_article(
        title="Hướng dẫn cấu hình — OptiSigns™",
        body="<p>Sử dụng biểu tượng → để tiếp tục: café, 日本語.</p>",
    )
    md = article_to_markdown(article)
    assert "# Hướng dẫn cấu hình — OptiSigns™" in md
    assert "Sử dụng biểu tượng → để tiếp tục: café, 日本語." in md


def test_filename_is_safe_and_stable() -> None:
    article = _make_article(
        article_id=360051014713,
        title='How to: Use "YouTube" / Live? <OptiSigns>* | Guide',
    )
    filename = generate_filename(article)
    assert filename == "360051014713-how-to-use-youtube-live-optisigns-guide.md"
    assert filename == generate_filename(article)


def test_conversion_is_deterministic() -> None:
    article = _make_article(
        body="<h2>Step 1</h2><p>Open&nbsp;portal.</p><p>   </p><ul><li>Item 1</li></ul>"
    )
    first = article_to_markdown(article)
    second = article_to_markdown(article)
    assert first == second


def test_duplicate_leading_title_is_not_repeated() -> None:
    article = _make_article(
        title="How to Use YouTube with OptiSigns",
        body="<h1>How to Use YouTube with OptiSigns</h1><p>Step 1 details.</p>",
    )
    md = article_to_markdown(article)
    assert md.count("How to Use YouTube with OptiSigns") == 1
    assert md.startswith("# How to Use YouTube with OptiSigns\n\nArticle URL:")
    assert "\n\nStep 1 details.\n" in md


def test_save_article_uses_lf_and_replaces_old_slug(tmp_path: Path) -> None:
    v1 = _make_article(article_id=101, title="Old Title", body="<p>v1</p>")
    path1 = save_article(v1, tmp_path)
    assert path1.name == "101-old-title.md"
    assert b"\r\n" not in path1.read_bytes()

    v2 = _make_article(article_id=101, title="New Title", body="<p>v2</p>")
    path2 = save_article(v2, tmp_path)
    assert path2.name == "101-new-title.md"
    assert not path1.exists()
    assert path2.exists()
