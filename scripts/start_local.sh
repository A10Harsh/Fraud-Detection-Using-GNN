#!/bin/sh
# Keep execution independent of the caller's working directory.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
if [ ! -x "$ROOT/.venv/bin/python" ]; then
    echo "Missing .venv. Run uv sync --locked --group backend --group dashboard." >&2
    exit 1
fi
exec "$ROOT/.venv/bin/python" "$ROOT/scripts/local_app.py" start "$@"
