"""Append-only structured event log."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEMO_TIMESTAMP = "2026-01-01T00:00:00Z"


def record_event(run_dir: str | Path, stage: str, status: str, **details: Any) -> None:
    event = {
        "schema_version": "1.0",
        "timestamp": DEMO_TIMESTAMP,
        "stage": stage,
        "status": status,
        "details": details,
    }
    target = Path(run_dir) / "events.ndjson"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")
