#!/usr/bin/env python3
"""Fail bench smoke if reports, convert, query, spec, or values are bad."""

from __future__ import annotations

import json
import os
import pathlib
import sys

LOG_PATH = pathlib.Path(os.environ.get("BENCH_SMOKE_LOG", "bench-smoke.log"))
RUN_ID = os.environ.get("BENCH_SMOKE_RUN_ID", "bench-smoke")
RESULTS = pathlib.Path("fixtures/bench_results")
LATEST_MD = RESULTS / "latest.md"
REPORT_JSON = RESULTS / "runs" / RUN_ID / "report.json"
REPORT_MD = RESULTS / "runs" / RUN_ID / "report.md"
CHART_JSON = RESULTS / "runs" / RUN_ID / "chart.json"


def main() -> int:
    errors: list[str] = []

    if not LATEST_MD.is_file():
        errors.append(f"missing {LATEST_MD}")
    if not REPORT_MD.is_file():
        errors.append(f"missing {REPORT_MD}")
    if not REPORT_JSON.is_file():
        errors.append(f"missing {REPORT_JSON}")
    if not CHART_JSON.is_file():
        errors.append(f"missing {CHART_JSON}")
    if LOG_PATH.is_file() and "spec verify failed" in LOG_PATH.read_text(encoding="utf-8"):
        errors.append(f"spec value check failed (see {LOG_PATH})")

    if REPORT_JSON.is_file():
        payload = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
        convert_rows = payload.get("convert") or []
        if len(convert_rows) != 3:
            errors.append(f"expected 3 convert rows, got {len(convert_rows)}")
        for row in convert_rows:
            if row.get("convert_s") is None:
                errors.append(f"convert failed for {row.get('format')}/{row.get('tier')}")
        for op, rows in (payload.get("operations") or {}).items():
            if len(rows) != 3:
                errors.append(f"expected 3 {op} rows, got {len(rows)}")
            for row in rows:
                loc = f"{row.get('format')}/{row.get('tier')} {op}"
                if row.get("tet_s") is None:
                    errors.append(f"query failed for {loc}")
                for key in ("source_s_par", "tet_s_st", "tet_s_par"):
                    if row.get(key) is None:
                        errors.append(f"missing {key} for {loc}")
                if row.get("mismatch"):
                    errors.append(f"value mismatch for {loc}")

    if CHART_JSON.is_file() and REPORT_JSON.is_file():
        chart = json.loads(CHART_JSON.read_text(encoding="utf-8"))
        names = {entry.get("name") for entry in chart if isinstance(entry, dict)}
        payload = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
        for row in payload.get("convert") or []:
            if (row.get("convert_s") or 0) > 0:
                name = f"{row.get('format')}/{row.get('tier')} convert"
                if name not in names:
                    errors.append(f"chart.json missing {name}")
        for op, rows in (payload.get("operations") or {}).items():
            for row in rows:
                prefix = f"{row.get('format')}/{row.get('tier')}"
                for suffix in (f"{op} ST", f"{op} par", f"source {op} ST", f"source {op} par"):
                    name = f"{prefix} {suffix}"
                    if name not in names:
                        errors.append(f"chart.json missing {name}")

    if errors:
        print("bench smoke failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("bench smoke checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
