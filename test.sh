#!/usr/bin/env bash
# Umvikana's tests.
#
#   ./test.sh           unit tests, then the live checks (needs ./run.sh running)
#   ./test.sh --fast    unit tests only: no network, no LiveKit, ~3 s
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1

.venv/bin/python -m pytest -q -p no:cacheprovider -W ignore::DeprecationWarning tests/test_umvikana.py
[ "${1:-}" = "--fast" ] && exit 0

curl -fsk https://127.0.0.1:8600/api/health >/dev/null || curl -fs http://127.0.0.1:8600/api/health >/dev/null \
  || { echo "Start ./run.sh first for the live checks." >&2; exit 1; }
# ./run.sh --local serves plain HTTP on 127.0.0.1 only; point the checks there.
curl -fsk https://127.0.0.1:8600/api/health >/dev/null || export UMVIKANA_URL=http://127.0.0.1:8600
echo; echo "== live conversation over LiveKit (scripted caller) =="
.venv/bin/python tests/live_check.py
echo; echo "== the page in Chromium, fake microphone =="
[ -f var/browser-probe.wav ] || .venv/bin/python tests/make_probe.py
node tests/browser_check.cjs
