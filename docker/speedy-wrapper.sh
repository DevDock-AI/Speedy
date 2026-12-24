#!/bin/sh
# `speedy` inside the container: the Terminal, with the address and the API key of the server this container runs, so that
# `docker exec <name> speedy monitor --once`, `speedy status` and `speedy connect opencode` work without typing either.
# A key or address you set yourself (SPEEDY_API_KEY, SPEEDY_URL, --url) always wins.
KEY_FILE="${SPEEDY_KEY_FILE:-/data/state/api-key}"
if [ -z "${SPEEDY_API_KEY:-}" ] && [ -r "$KEY_FILE" ]; then
  SPEEDY_API_KEY=$(cat "$KEY_FILE"); export SPEEDY_API_KEY
fi
SPEEDY_URL="${SPEEDY_URL:-http://127.0.0.1:${PORT:-8080}}"; export SPEEDY_URL
exec /opt/speedy/terminal/bin/speedy "$@"
