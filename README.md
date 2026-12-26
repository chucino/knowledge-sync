# Knowledge Sync

An OptiBot mini-clone that converts OptiSigns Zendesk articles to Markdown, syncs changes to Gemini File Search through its Python API, and answers support questions using retrieved documents.

## Setup

```bash
git clone https://github.com/chucino/knowledge-sync.git
cd knowledge-sync
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` on PowerShell. Then run

```bash
python -m pip install -r requirements-dev.txt
cp .env.sample .env
```

Set `GEMINI_API_KEY` in `.env` using [Google AI Studio](https://aistudio.google.com/). Create a File Search Store and set `FILE_SEARCH_STORE_NAME` to the returned resource name.

```bash
python -c "from dotenv import load_dotenv; from google import genai; load_dotenv(); print(genai.Client().file_search_stores.create(config={'display_name': 'knowledge-sync'}).name)"
python main.py --dry-run
python main.py
python ask.py "How do I add a YouTube video?"
python -m pytest -q
```

The assistant uses the system prompt from the brief and the File Search tool. The CLI displays up to three URLs verified against the local Markdown files. Run `main.py` first to populate those files.

## Local web studio

With the same environment and `.env` configured, run

```bash
python web.py
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Use **OptiBot chat** to ask questions and view source links. **Sync pipeline** runs a dry-run or, after confirmation, a live sync and displays job output. Stop the server with Ctrl+C. The studio binds to the local machine only and is intended for demonstrations.

## Daily job

```bash
docker build -t knowledge-sync:local .
docker run --rm --env-file .env -e ARTICLES_DIR=/data/articles -e STATE_PATH=/data/upload_manifest.json -v "$(pwd)/docker-data:/data" knowledge-sync:local
```

The container runs once and exits. Mount persistent storage at `/data` and configure the environment variables in Railway. The configured daily cron is `0 19 * * *` (19:00 UTC). [Railway execution logs](docs/evidence/railway-run-log.txt) show three manual runs. An unattended run has not been verified here.

## Sync and retrieval

The scraper initially targets 50 articles, plus required IDs. Subsequent runs continue discovery until a tracked article is encountered and re-fetch tracked IDs individually. Markdown preserves headings, links and code blocks while removing navigation and ads. SHA-256 hashes and article IDs are stored in Gemini document metadata. Changed documents are indexed before old versions are removed. Logs report added, updated, skipped and recovered counts.

Gemini whitespace chunking uses 500 tokens with 50 tokens of overlap. Logs report estimated chunks using four characters per token. Actual server-side chunk counts are unavailable in the current implementation.

## Evidence

The repository contains 46 Markdown files. The [cloud log](docs/evidence/railway-run-log.txt) records 50 active articles in the deployed store and successful idempotent runs. The image below is a browser-rendered capture of a live CLI response with its citation. The assistant is configured through the Gemini API. An AI Studio Playground screenshot and UI configuration have not been verified.

![Live OptiBot CLI answer with Article URL](docs/evidence/optibot-youtube-cli.png)
