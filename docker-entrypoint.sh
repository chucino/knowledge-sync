#!/bin/sh
set -eu

ARTICLES_PATH="${ARTICLES_DIR:-/data/articles}"
STATE_FILE="${STATE_PATH:-/data/upload_manifest.json}"
STATE_DIR="$(dirname "$STATE_FILE")"

safe_prepare_dir() {
    target="$1"
    case "$target" in
        /data|/data/*|/app/articles|/app/articles/*)
            mkdir -p "$target"
            chown -R appuser:appuser "$target"
            ;;
        *)
            echo "Refusing to chown path outside allowed runtime scope (/data, /app/articles): $target" >&2
            exit 1
            ;;
    esac
}

if [ "$(id -u)" -eq 0 ]; then
    safe_prepare_dir "$STATE_DIR"
    safe_prepare_dir "$ARTICLES_PATH"
    exec setpriv --reuid=1000 --regid=1000 --init-groups -- "$@"
fi

exec "$@"
