# Docker Usage Guide

## 1. Build Image

```powershell
docker build -t knowledge-sync:local .
```

## 2. Bootstrap Persistent Storage (Local Bind Mount)

Create a local runtime directory outside the container and copy existing state/articles safely without moving original files:

```powershell
New-Item -ItemType Directory -Force -Path ".\docker-data\articles" | Out-Null
Copy-Item ".\upload_manifest.json" ".\docker-data\upload_manifest.json"
Copy-Item ".\articles\*.md" ".\docker-data\articles\"
```

> On a fresh cloud volume where `/data/upload_manifest.json` does not exist yet, `main.py` automatically inspects remote `custom_metadata` (`article_id`, `content_hash`) on the configured `FILE_SEARCH_STORE_NAME` and recovers state without re-uploading unchanged documents.

## 3. Run Dry-Run Verification

```powershell
docker run --rm --env-file .env `
  -e STATE_PATH=/data/upload_manifest.json `
  -e ARTICLES_DIR=/data/articles `
  -v "${PWD}\docker-data:/data" `
  knowledge-sync:local --dry-run
Write-Output "Exit code: $LASTEXITCODE"
```

## 4. Run Live Incremental Sync (Single-Run)

```powershell
docker run --rm --env-file .env `
  -e STATE_PATH=/data/upload_manifest.json `
  -e ARTICLES_DIR=/data/articles `
  -v "${PWD}\docker-data:/data" `
  knowledge-sync:local
Write-Output "Exit code: $LASTEXITCODE"
```

## 5. Verify Persistent Manifest After Container Exits

```powershell
Get-FileHash ".\docker-data\upload_manifest.json" -Algorithm SHA256
Get-Item ".\docker-data\upload_manifest.json"
```
