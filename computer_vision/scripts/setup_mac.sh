#!/usr/bin/env bash
# macOS setup: checks what exists first, installs only what is missing.
# Usage:  bash scripts/setup_mac.sh            (core + tests)
#         bash scripts/setup_mac.sh train      (also training libraries)
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== Checks =="
if ! command -v python3 >/dev/null; then
  echo "python3 not found. Install Python 3.11+ from python.org or 'brew install python@3.12'."
  exit 1
fi
PYV=$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
echo "python3: $PYV"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
  || { echo "Python 3.11+ required."; exit 1; }

if [ -d .venv ]; then
  echo ".venv: already exists"
else
  echo ".venv: missing -> creating"
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

EXTRAS="dev,infer"
[ "${1:-}" = "train" ] && EXTRAS="dev,infer,train"

if python -c "import smartbin_vision" 2>/dev/null; then
  echo "smartbin-vision: already installed (re-checking extras: $EXTRAS)"
fi
python -m pip install --upgrade pip -q
python -m pip install -e ".[${EXTRAS}]" -q

echo "== Verify =="
python -m pytest -q
smartbin doctor
echo "Done. Activate later with: source .venv/bin/activate"
