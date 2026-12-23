"""Unit tests for OptiBotAssistant in src/assistant.py using mocked Gemini clients."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ask import format_answer
from src.assistant import (
    NO_GROUNDED_INFO_MESSAGE,
    OPTIBOT_SYSTEM_PROMPT,
    AssistantAuthError,
    AssistantError,
    AssistantQuotaError,
    AssistantTimeoutError,
    OptiBotAssistant,
    load_article_url_index,
)


class _FakeAPIError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _make_response(
    text: str,
    chunks: list[tuple[str, str]] | None = None,
) -> SimpleNamespace:
    if chunks is None:
        gm = None
    else:
        grounding_chunks = [
            SimpleNamespace(
                retrieved_context=SimpleNamespace(title=title, text=chunk_text, uri=None)
            )
            for title, chunk_text in chunks
        ]
        gm = SimpleNamespace(grounding_chunks=grounding_chunks)
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(grounding_metadata=gm)],
    )


def _sample_url_index() -> dict[str, str]:
    return {
        "360051014713-how-to-use-youtube-with-optisigns.md": (
            "https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns"
        ),
        "58353855836307-how-to-use-trash-to-restore-deleted-content.md": (
            "https://support.optisigns.com/hc/en-us/articles/58353855836307-How-to-Use-Trash-to-Restore-Deleted-Content"
        ),
        "55719322614803-inbound-webhook-datasources-in-designer.md": (
            "https://support.optisigns.com/hc/en-us/articles/55719322614803-Inbound-Webhook-DataSources-in-Designer"
        ),
        "58092679349907-how-to-use-the-25live-app.md": (
            "https://support.optisigns.com/hc/en-us/articles/58092679349907-How-to-Use-the-25Live-App"
        ),
    }


def test_init_requires_store_name_and_api_key() -> None:
    with pytest.raises(AssistantError, match="FILE_SEARCH_STORE_NAME"):
        OptiBotAssistant(store_name="", client=MagicMock(), url_index={})

    with pytest.raises(AssistantError, match="GEMINI_API_KEY"):
        OptiBotAssistant(store_name="fileSearchStores/s1", api_key="", url_index={})


def test_system_prompt_and_file_search_store_are_passed_correctly() -> None:
    client = MagicMock()
    client.models.generate_content.return_value = _make_response(
        "* Go to Files/Assets and add YouTube.",
        chunks=[("360051014713-how-to-use-youtube-with-optisigns.md", "Go to Files/Assets")],
    )

    assistant = OptiBotAssistant(
        store_name="fileSearchStores/my-store",
        model="gemini-3.5-flash-lite",
        client=client,
        url_index=_sample_url_index(),
    )
    assistant.ask("How do I add a YouTube video?")

    _, kwargs = client.models.generate_content.call_args
    assert kwargs["model"] == "gemini-3.5-flash-lite"
    assert kwargs["contents"] == "How do I add a YouTube video?"

    config = kwargs["config"]
    assert config.system_instruction == OPTIBOT_SYSTEM_PROMPT
    assert len(config.tools) == 1
    assert config.tools[0].file_search.file_search_store_names == ["fileSearchStores/my-store"]
    assert getattr(config.tools[0], "google_search", None) is None


def test_valid_response_returns_verified_citations_and_formats_cli() -> None:
    client = MagicMock()
    client.models.generate_content.return_value = _make_response(
        "* Open Files/Assets -> Apps -> YouTube.\n* Paste URL and Save.",
        chunks=[("360051014713-how-to-use-youtube-with-optisigns.md", "From the OptiSigns portal...")],
    )

    assistant = OptiBotAssistant(
        store_name="fileSearchStores/s1",
        client=client,
        url_index=_sample_url_index(),
    )
    result = assistant.ask("How do I add a YouTube video?")

    assert result.grounded is True
    assert result.citations == (
        "https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns",
    )
    rendered = format_answer(result)
    assert "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns" in rendered
    assert "Debug:" not in rendered


def test_duplicate_citations_are_deduplicated() -> None:
    client = MagicMock()
    client.models.generate_content.return_value = _make_response(
        "* Step 1\n* Step 2",
        chunks=[
            ("360051014713-how-to-use-youtube-with-optisigns.md", "chunk 1"),
            ("360051014713-how-to-use-youtube-with-optisigns.md", "chunk 2"),
            ("360051014713-how-to-use-youtube-with-optisigns.md", "chunk 3"),
        ],
    )

    assistant = OptiBotAssistant(
        store_name="fileSearchStores/s1",
        client=client,
        url_index=_sample_url_index(),
    )
    result = assistant.ask("How do I add a YouTube video?")
    assert len(result.citations) == 1


def test_citations_are_capped_at_three() -> None:
    client = MagicMock()
    client.models.generate_content.return_value = _make_response(
        "* Combined answer across docs.",
        chunks=[
            ("360051014713-how-to-use-youtube-with-optisigns.md", "c1"),
            ("58353855836307-how-to-use-trash-to-restore-deleted-content.md", "c2"),
            ("55719322614803-inbound-webhook-datasources-in-designer.md", "c3"),
            ("58092679349907-how-to-use-the-25live-app.md", "c4"),
        ],
    )

    assistant = OptiBotAssistant(
        store_name="fileSearchStores/s1",
        client=client,
        url_index=_sample_url_index(),
    )
    result = assistant.ask("Tell me about OptiSigns apps")
    assert len(result.citations) == 3


def test_unverified_model_generated_url_is_removed() -> None:
    client = MagicMock()
    client.models.generate_content.return_value = _make_response(
        "* Use the YouTube app.\n"
        "* See https://support.optisigns.com/hc/en-us/articles/999999999-Fake-Article\n"
        "Article URL: https://support.optisigns.com/hc/en-us/articles/888888888-Hallucinated",
        chunks=[("360051014713-how-to-use-youtube-with-optisigns.md", "YouTube guide")],
    )

    assistant = OptiBotAssistant(
        store_name="fileSearchStores/s1",
        client=client,
        url_index=_sample_url_index(),
    )
    result = assistant.ask("How do I add a YouTube video?")

    assert "999999999-Fake-Article" not in result.answer_text
    assert "888888888-Hallucinated" not in result.answer_text
    assert result.citations == (
        "https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns",
    )


def test_no_grounding_metadata_returns_out_of_scope_fallback() -> None:
    client = MagicMock()
    client.models.generate_content.return_value = _make_response(
        "The capital of France is Paris.",
        chunks=None,
    )

    assistant = OptiBotAssistant(
        store_name="fileSearchStores/s1",
        client=client,
        url_index=_sample_url_index(),
    )
    result = assistant.ask("What is the capital of France?")

    assert result.grounded is False
    assert result.citations == ()
    assert result.answer_text == NO_GROUNDED_INFO_MESSAGE


def test_empty_response_raises_assistant_error() -> None:
    client = MagicMock()
    client.models.generate_content.return_value = _make_response("   ", chunks=[])

    assistant = OptiBotAssistant(
        store_name="fileSearchStores/s1",
        client=client,
        url_index=_sample_url_index(),
    )
    with pytest.raises(AssistantError, match="empty response"):
        assistant.ask("How do I add a YouTube video?")


def test_auth_quota_and_timeout_errors_raise_typed_exceptions() -> None:
    client = MagicMock()
    assistant = OptiBotAssistant(
        store_name="fileSearchStores/s1",
        client=client,
        url_index=_sample_url_index(),
    )

    client.models.generate_content.side_effect = _FakeAPIError(401, "Invalid API key")
    with pytest.raises(AssistantAuthError):
        assistant.ask("test")

    client.models.generate_content.side_effect = _FakeAPIError(429, "Quota exceeded")
    with pytest.raises(AssistantQuotaError):
        assistant.ask("test")

    client.models.generate_content.side_effect = TimeoutError("timed out")
    with pytest.raises(AssistantTimeoutError):
        assistant.ask("test")


def test_load_article_url_index_reads_article_url_header(tmp_path: Path) -> None:
    f1 = tmp_path / "100-guide.md"
    f1.write_text(
        "# Guide\n\nArticle URL: https://support.optisigns.com/hc/en-us/articles/100-Guide\n\nBody\n",
        encoding="utf-8",
    )
    f2 = tmp_path / "101-bad.md"
    f2.write_text("# No URL\n\nBody only\n", encoding="utf-8")

    idx = load_article_url_index(tmp_path)
    assert idx == {"100-guide.md": "https://support.optisigns.com/hc/en-us/articles/100-Guide"}
