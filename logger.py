"""Request history helpers."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


FIELDS = ["timestamp", "task_type", "model", "escalated", "reason", "confidence", "confidence_source", "confidence_rationale", "cost_usd", "latency_ms", "success"]


def log_request(path: str | Path, record: dict[str, Any]) -> None:
	file_path = Path(path)
	exists = file_path.exists() and file_path.stat().st_size > 0
	row = {field: record.get(field, "") for field in FIELDS}
	row["timestamp"] = row["timestamp"] or datetime.now(timezone.utc).isoformat()
	with file_path.open("a", newline="", encoding="utf-8") as file:
		writer = csv.DictWriter(file, fieldnames=FIELDS)
		if not exists:
			writer.writeheader()
		writer.writerow(row)
