"""Held-out evaluation dataset and local benchmark logic."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from claude_client import complete
from router import HAIKU, SONNET, estimate_cost, should_escalate


def evaluate_dataset(path: str | Path) -> dict[str, Any]:
	rows = list(csv.DictReader(Path(path).open(newline="", encoding="utf-8")))
	results = []
	for row in rows:
		fast = complete(row["prompt"], HAIKU, row["task_type"])
		escalated = should_escalate(float(fast.get("confidence", 0.0)), bool(fast.get("flagged_complex", True)))
		chosen = SONNET if escalated else HAIKU
		final = complete(row["prompt"], chosen, row["task_type"]) if escalated else fast
		predicted = str(final.get("answer", "")).lower()
		expected = row["expected"].lower()
		correct = expected in predicted
		actual_cost = estimate_cost(chosen, int(final["input_tokens"]), int(final["output_tokens"]))
		expensive_cost = estimate_cost(SONNET, int(final["input_tokens"]), int(final["output_tokens"]))
		results.append({"prompt": row["prompt"], "model": chosen.name, "escalated": escalated, "correct": correct, "cost_usd": actual_cost, "savings_usd": expensive_cost - actual_cost})
	total = len(results)
	return {"total": total, "accuracy": sum(item["correct"] for item in results) / total if total else 0, "savings_usd": sum(item["savings_usd"] for item in results), "results": results}
