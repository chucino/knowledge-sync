"""Simple CLI demo for asking OptiBot questions grounded in Gemini File Search."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

from src.assistant import (
    DEFAULT_ARTICLES_DIR,
    DEFAULT_MODEL,
    AssistantAnswer,
    AssistantError,
    OptiBotAssistant,
)


def _configure_stdout() -> None:
    """Ensure UTF-8 output does not crash on Windows PowerShell consoles."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def format_answer(result: AssistantAnswer, *, debug: bool = False) -> str:
    """Format an AssistantAnswer for clean CLI display."""
    lines = [
        "OptiBot",
        "=======",
        f"Question: {result.question}",
        "",
        result.answer_text,
    ]
    if result.citations:
        lines.append("")
        for url in result.citations:
            lines.append(f"Article URL: {url}")

    if debug:
        lines.extend(
            [
                "",
                "--- Debug: Grounding Metadata ---",
                f"Model: {result.model}",
                f"Grounded: {result.grounded}",
                f"Retrieved chunks: {len(result.grounding_chunks)}",
            ]
        )
        for idx, ch in enumerate(result.grounding_chunks, 1):
            lines.append(
                f"  [{idx}] doc={ch.title} | verified_url={ch.article_url or 'N/A'} | preview={ch.text_preview}"
            )

    return "\n".join(lines)


def build_assistant() -> OptiBotAssistant:
    """Load environment variables and initialize OptiBotAssistant."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    store_name = os.getenv("FILE_SEARCH_STORE_NAME", "").strip()
    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    articles_dir = Path(os.getenv("ARTICLES_DIR", str(DEFAULT_ARTICLES_DIR)))

    return OptiBotAssistant(
        store_name=store_name,
        api_key=api_key,
        model=model,
        articles_dir=articles_dir,
    )


def main(argv: list[str] | None = None) -> int:
    """Run one-shot or interactive CLI Q&A with OptiBot."""
    _configure_stdout()

    parser = argparse.ArgumentParser(
        description="Ask OptiBot a customer-support question grounded in OptiSigns docs."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Single question to ask. Omit to start interactive mode.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show grounding metadata and retrieved document details.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.debug else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("google_genai").setLevel(logging.WARNING)

    try:
        assistant = build_assistant()
    except AssistantError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    if args.question:
        try:
            result = assistant.ask(args.question)
        except AssistantError as exc:
            print(f"OptiBot error: {exc}", file=sys.stderr)
            return 1
        print(format_answer(result, debug=args.debug))
        return 0

    # Interactive mode
    print("OptiBot Interactive CLI (type 'exit' or 'quit' to stop)")
    print("------------------------------------------------------")
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            return 0

        try:
            result = assistant.ask(user_input)
            print()
            print(format_answer(result, debug=args.debug))
        except AssistantError as exc:
            print(f"OptiBot error: {exc}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
