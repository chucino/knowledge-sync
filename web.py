"""Local web interface for the OptiBot demo and synchronization job."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

from dotenv import load_dotenv

from ask import build_assistant
from src.assistant import AssistantError

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "web"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
_lock = threading.Lock()
_job: dict = {"state": "idle", "output": "", "exit_code": None}
_token = secrets.token_urlsafe(32)


def _redact(text: str) -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return text.replace(key, "[redacted]") if key else text


def _run_job(dry_run: bool) -> None:
    command = [sys.executable, "-u", str(ROOT / "main.py")]
    if dry_run:
        command.append("--dry-run")
    process = None
    timer = None
    try:
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        timer = threading.Timer(1800, process.kill)
        timer.start()
        assert process.stdout is not None
        with process.stdout:
            for line in process.stdout:
                with _lock:
                    _job["output"] = (_job["output"] + _redact(line))[-60000:]
        code = process.wait()
        with _lock:
            output = _job["output"]
    except OSError as exc:
        output, code = _redact(str(exc)), 1
    finally:
        if timer is not None:
            timer.cancel()
    with _lock:
        _job.update(state="complete" if code == 0 else "failed", output=output,
                    exit_code=code, finished_at=time.time())


class Handler(BaseHTTPRequestHandler):
    server_version = "KnowledgeSync"

    def log_request(self, code="-", size="-") -> None:
        if urlsplit(self.path).path != "/api/status":
            super().log_request(code, size)

    def _send(self, status: int, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status: int, data: dict) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _local_host(self) -> bool:
        return self.headers.get("Host", "").lower() in {
            f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"
        }

    def do_GET(self) -> None:
        if not self._local_host():
            self._json(403, {"error": "Local access only."})
            return
        path = urlsplit(self.path).path
        if path in ASSETS:
            filename, content_type = ASSETS[path]
            data = (STATIC / filename).read_bytes()
            if path == "/":
                data = data.replace(b"__LOCAL_TOKEN__", _token.encode())
            self._send(200, data, content_type)
        elif path == "/api/status":
            with _lock:
                job = dict(_job)
            self._json(200, {"job": job, "configured": bool(
                os.getenv("GEMINI_API_KEY") and os.getenv("FILE_SEARCH_STORE_NAME")
            )})
        else:
            self._json(404, {"error": "Not found."})

    def do_POST(self) -> None:
        origin = self.headers.get("Origin")
        if (not self._local_host() or self.headers.get("X-Local-Token") != _token
                or (origin and origin != f"http://{self.headers.get('Host')}")):
            self._json(403, {"error": "Local request required."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192 or self.headers.get_content_type() != "application/json":
                raise ValueError
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError
        except (ValueError, UnicodeDecodeError):
            self._json(400, {"error": "Invalid request."})
            return
        path = urlsplit(self.path).path
        if path == "/api/ask":
            question = body.get("question")
            if not isinstance(question, str) or not 1 <= len(question.strip()) <= 2000:
                self._json(400, {"error": "Enter a question of up to 2,000 characters."})
                return
            try:
                answer = build_assistant().ask(question)
                self._json(200, {"answer": answer.answer_text, "citations": answer.citations,
                                 "grounded": answer.grounded, "model": answer.model})
            except AssistantError as exc:
                self._json(502, {"error": _redact(str(exc))})
            except Exception:
                self._json(502, {"error": "Could not reach Gemini. Check your configuration and connection."})
        elif path == "/api/sync":
            dry_run = body.get("dry_run", True)
            if not isinstance(dry_run, bool):
                self._json(400, {"error": "dry_run must be a boolean."})
                return
            with _lock:
                if _job["state"] == "running":
                    self._json(409, {"error": "A job is already running."})
                    return
                _job.update(state="running", output="", exit_code=None, dry_run=dry_run,
                            started_at=time.time(), finished_at=None)
            threading.Thread(target=_run_job, args=(dry_run,), daemon=True).start()
            self._json(202, {"state": "running"})
        else:
            self._json(404, {"error": "Not found."})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    os.chdir(ROOT)
    load_dotenv()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Knowledge Sync Studio: http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
