#!/usr/bin/env bash
# THI-895: small-tier CPU bench smoke. YAML installs toolchains, then calls this.
# Timing is recorded in the report; this script fails on generate/convert/query/spec errors.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

LOG="${BENCH_SMOKE_LOG:-bench-smoke.log}"
RUN_ID="${BENCH_SMOKE_RUN_ID:-bench-smoke}"

set -o pipefail
uv run --directory fixtures bench-large --tier small --ops default --tet-device cpu --run-id "$RUN_ID" 2>&1 | tee "$LOG"

BENCH_SMOKE_RUN_ID="$RUN_ID" python3 .github/scripts/bench-smoke-check.py
