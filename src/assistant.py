"""Grounded OptiBot customer-support assistant powered by Gemini File Search."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Any

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

# Verbatim system prompt required by the take-home test specification.
OPTIBOT_SYSTEM_PROMPT = (
    "You are OptiBot, the customer-support bot for OptiSigns.com.\n\n"
    "• Tone: helpful, factual, concise.\n"
    "• Only answer using the uploaded docs.\n"
    "• Max 5 bullet points; else link to the doc.\n"
    '• Cite up to 3 "Article URL:" lines per reply.'
)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_ARTICLES_DIR = Path("articles")
MAX_CITATIONS = 3
ALLOWED_URL_PREFIX = "https://support.optisigns.com/"

NO_GROUNDED_INFO_MESSAGE = (
    "I don't have enough information in the uploaded OptiSigns documentation "
    "to answer that question."
)

_ARTICLE_URL_LINE_RE = re.compile(r"^\s*Article URL:\s*(https?://\S+)\s*$", re.IGNORECASE)
_ANY_ARTICLE_URL_LINE_RE = re.compile(r"^\s*[-*]?\s*Article URL:.*$", re.IGNORECASE)
_INLINE_OPTISIGNS_URL_RE = re.compile(r"https://support\.optisigns\.com/[^\s\)\]>\"']+")


class AssistantError(RuntimeError):
    """Base exception for OptiBot assistant errors."""


class AssistantAuthError(AssistantError):
    """Raised on authentication or permission failures (HTTP 401/403)."""


class AssistantQuotaError(AssistantError):
    """Raised on quota or billing exhaustion."""


class AssistantTimeoutError(AssistantError):
    """Raised when a Gemini API request times out."""


@dataclass(frozen=True)
class GroundingChunkInfo:
    """Sanitized representation of a single retrieved grounding chunk."""

    title: str
    article_url: str | None
    text_preview: str


@dataclass(frozen=True)
class AssistantAnswer:
    """Structured response returned by OptiBotAssistant.ask()."""

    question: str
    answer_text: str
    citations: tuple[str, ...]
    grounding_chunks: tuple[GroundingChunkInfo, ...]
    model: str
    grounded: bool


def load_article_url_index(articles_dir: Path = DEFAULT_ARTICLES_DIR) -> dict[str, str]:
    """Build a mapping of Markdown filename -> verified Article URL from local docs."""
    index: dict[str, str] = {}
    if not articles_dir.exists() or not articles_dir.is_dir():
        return index

    for md_path in sorted(articles_dir.glob("*.md")):
        try:
            with md_path.open("r", encoding="utf-8") as fh:
                for _ in range(10):
                    line = fh.readline()
                    if not line:
                        break
                    match = _ARTICLE_URL_LINE_RE.match(line)
                    if match:
                        url = match.group(1).strip()
                        if url.startswith(ALLOWED_URL_PREFIX):
                            index[md_path.name] = url
                        break
        except OSError as exc:
            logger.warning("Could not read %s while building URL index: %s", md_path.name, exc)

    return index


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


def _is_quota_or_billing(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("quota", "billing", "resource_exhausted", "limit: 0"))


def _strip_unverified_citation_lines(text: str, verified_urls: set[str]) -> str:
    """Remove model-written 'Article URL:' lines and unverified support URLs."""
    cleaned_lines: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if _ANY_ARTICLE_URL_LINE_RE.match(line):
            continue
        # Remove any hallucinated OptiSigns support URLs not in retrieved docs.
        urls_in_line = _INLINE_OPTISIGNS_URL_RE.findall(line)
        if urls_in_line and any(u.rstrip(".,;:") not in verified_urls for u in urls_in_line):
            sanitized = line
            for u in urls_in_line:
                clean_u = u.rstrip(".,;:")
                if clean_u not in verified_urls:
                    sanitized = sanitized.replace(u, "[unverified link removed]")
            cleaned_lines.append(sanitized)
        else:
            cleaned_lines.append(line)

    # Trim trailing blank lines cleanly.
    while cleaned_lines and not cleaned_lines[-1].strip():
        cleaned_lines.pop()
    while cleaned_lines and not cleaned_lines[0].strip():
        cleaned_lines.pop(0)

    return "\n".join(cleaned_lines)


def _extract_grounding(
    response: Any,
    url_index: dict[str, str],
) -> tuple[tuple[GroundingChunkInfo, ...], tuple[str, ...]]:
    """Extract grounding chunks and up to MAX_CITATIONS verified Article URLs."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return (), ()

    grounding_metadata = getattr(candidates[0], "grounding_metadata", None)
    if grounding_metadata is None:
        return (), ()

    raw_chunks = getattr(grounding_metadata, "grounding_chunks", None) or []
    chunk_infos: list[GroundingChunkInfo] = []
    verified_urls: list[str] = []
    seen_urls: set[str] = set()

    for chunk in raw_chunks:
        rc = getattr(chunk, "retrieved_context", None)
        if rc is None:
            continue
        title = (getattr(rc, "title", None) or "").strip()
        chunk_text = (getattr(rc, "text", None) or "").strip()
        preview = " ".join(chunk_text.split())[:180]

        # Resolve Article URL strictly from verified local Markdown index first.
        resolved_url = url_index.get(title)

        # Fallback: if the chunk itself contains an exact verified Article URL line
        # belonging to a known document in the index, accept only if it's in url_index values.
        if resolved_url is None and chunk_text:
            known_urls = set(url_index.values())
            for match in _INLINE_OPTISIGNS_URL_RE.findall(chunk_text):
                candidate_url = match.rstrip(".,;:")
                if candidate_url in known_urls:
                    resolved_url = candidate_url
                    break

        chunk_infos.append(
            GroundingChunkInfo(
                title=title or "unknown",
                article_url=resolved_url,
                text_preview=preview,
            )
        )

        if (
            resolved_url
            and resolved_url.startswith(ALLOWED_URL_PREFIX)
            and resolved_url not in seen_urls
            and len(verified_urls) < MAX_CITATIONS
        ):
            seen_urls.add(resolved_url)
            verified_urls.append(resolved_url)

    return tuple(chunk_infos), tuple(verified_urls)


class OptiBotAssistant:
    """Customer-support assistant grounded strictly on a Gemini File Search Store."""

    def __init__(
        self,
        *,
        store_name: str,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        articles_dir: Path = DEFAULT_ARTICLES_DIR,
        client: Any | None = None,
        url_index: dict[str, str] | None = None,
    ) -> None:
        if not store_name or not store_name.strip():
            raise AssistantError("FILE_SEARCH_STORE_NAME is required.")
        if client is None:
            if not api_key or not api_key.strip():
                raise AssistantError("GEMINI_API_KEY is required.")
            client = genai.Client(api_key=api_key.strip())

        self.store_name = store_name.strip()
        self.model = model.strip() or DEFAULT_MODEL
        self.client = client
        self.url_index = (
            dict(url_index) if url_index is not None else load_article_url_index(articles_dir)
        )

    def ask(self, question: str) -> AssistantAnswer:
        """Ask OptiBot a question grounded strictly in the configured File Search Store."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise AssistantError("Question cannot be empty.")

        config = types.GenerateContentConfig(
            system_instruction=OPTIBOT_SYSTEM_PROMPT,
            tools=[
                types.Tool(
                    file_search=types.FileSearch(
                        file_search_store_names=[self.store_name]
                    )
                )
            ],
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=cleaned_question,
                config=config,
            )
        except TimeoutError as exc:
            raise AssistantTimeoutError(f"Gemini request timed out: {exc}") from exc
        except Exception as exc:
            status = _extract_status_code(exc)
            if status in (401, 403):
                raise AssistantAuthError(
                    f"Authentication or permission error from Gemini API (HTTP {status})."
                ) from exc
            if status == 429 or _is_quota_or_billing(exc):
                raise AssistantQuotaError(
                    f"Gemini API quota or rate limit exceeded: {exc}"
                ) from exc
            raise AssistantError(f"Gemini API request failed: {exc}") from exc

        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise AssistantError("Gemini API returned an empty response.")

        grounding_chunks, verified_citations = _extract_grounding(response, self.url_index)

        # Out-of-scope guard outside the verbatim system prompt:
        # If File Search retrieved zero grounding chunks, do not pass through
        # ungrounded general-knowledge answers.
        if not grounding_chunks:
            logger.info("No grounding chunks retrieved; returning out-of-scope fallback.")
            return AssistantAnswer(
                question=cleaned_question,
                answer_text=NO_GROUNDED_INFO_MESSAGE,
                citations=(),
                grounding_chunks=(),
                model=self.model,
                grounded=False,
            )

        verified_url_set = set(verified_citations)
        cleaned_body = _strip_unverified_citation_lines(raw_text, verified_url_set)
        if not cleaned_body:
            cleaned_body = NO_GROUNDED_INFO_MESSAGE

        return AssistantAnswer(
            question=cleaned_question,
            answer_text=cleaned_body,
            citations=verified_citations,
            grounding_chunks=grounding_chunks,
            model=self.model,
            grounded=True,
        )
