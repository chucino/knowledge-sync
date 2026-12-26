"""Local HTTP interface tests without Gemini or Zendesk calls."""

import json
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import threading

import pytest

import web


@pytest.fixture
def studio():
    server = web.ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join()


def post(base, path, payload, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Local-Token"] = token
    return urlopen(Request(base + path, data=json.dumps(payload).encode(), headers=headers))


def test_studio_serves_page_and_rejects_untrusted_posts(studio):
    with urlopen(studio) as response:
        page = response.read().decode()
    assert "Knowledge Sync Studio" in page
    assert web._token in page
    with pytest.raises(HTTPError) as exc:
        post(studio, "/api/ask", {"question": "Hello"})
    assert exc.value.code == 403


def test_studio_returns_grounded_answer(studio, monkeypatch):
    answer = SimpleNamespace(
        answer_text="Open Apps.", citations=("https://support.optisigns.com/example",),
        grounded=True, model="test-model",
    )
    monkeypatch.setattr(web, "build_assistant", lambda: SimpleNamespace(ask=lambda _: answer))
    with post(studio, "/api/ask", {"question": "How?"}, web._token) as response:
        result = json.load(response)
    assert result["grounded"] is True
    assert result["citations"] == ["https://support.optisigns.com/example"]


def test_studio_rejects_empty_question(studio):
    with pytest.raises(HTTPError) as exc:
        post(studio, "/api/ask", {"question": " "}, web._token)
    assert exc.value.code == 400
