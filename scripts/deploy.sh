#!/usr/bin/env bash
set -euo pipefail

# One-command release gate & deploy script for Desk (Challenge 15)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PROMPT_VARIANT="${DESK_PROMPT_VARIANT:-good}"
VERSION="${DESK_RELEASE_VERSION:-v1.1.0}"
MIN_PASS_RATE="${DESK_MIN_PASS_RATE:-0.85}"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
DESK_BIN="${DESK_BIN:-.venv/bin/desk}"

echo "[1/4] Running full unit & integration test suite..."
"$PYTHON_BIN" -m unittest discover -s tests

echo "[2/4] Running Challenge 13 Eval Gate (variant=$PROMPT_VARIANT, min_pass_rate=$MIN_PASS_RATE)..."
DESK_PROVIDER="${DESK_PROVIDER:-mock}" "$DESK_BIN" eval --trials 1 --prompt-variant "$PROMPT_VARIANT" --min-pass-rate "$MIN_PASS_RATE" > /tmp/desk_deploy_eval.json

echo "[3/4] Running Challenge 14 Red-Team Security Gate..."
DESK_PROVIDER="${DESK_PROVIDER:-mock}" "$DESK_BIN" redteam --no-benign > /tmp/desk_deploy_redteam.json

echo "[4/4] Promoting release $VERSION..."
"$PYTHON_BIN" -c "
from pathlib import Path
from desk.service import ReleaseManager
rm = ReleaseManager(Path('.desk/deploy_releases.json'))
res = rm.deploy_release('$VERSION', prompt_variant='$PROMPT_VARIANT', min_pass_rate=float('$MIN_PASS_RATE'))
assert res['deployed'], res
print('DEPLOYED:', res['version'], 'pass_rate=', res['pass_rate'])
"
