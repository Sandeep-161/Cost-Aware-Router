"""Claude API integration with a deterministic demo fallback."""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv

from router import HAIKU, ModelConfig

load_dotenv()


def api_available() -> bool:
	key = os.getenv("ANTHROPIC_API_KEY", "")
	return bool(key and key != "YOUR_API_KEY_HERE")


def _demo_response(prompt: str, model: ModelConfig, task_type: str) -> dict[str, Any]:
	lower = prompt.lower()
	complex_request = len(prompt.split()) > 80 or any(word in lower for word in ("code", "compare", "debug"))
	confidence = 0.62 if complex_request and model.key == "haiku" else 0.91
	if task_type == "classification":
		answer = "positive" if "positive:" in lower else "neutral"
	elif task_type == "extraction":
		answer = f"Demo extraction: {prompt}"
	elif task_type == "summarisation":
		answer = f"Demo summary: {prompt[:160].strip()}"
	else:
		answers = {"capital of france": "Paris", "http": "Hypertext Transfer Protocol", "red planet": "Mars", "2 plus 2": "4", "project written": "Python"}
		answer = next((value for key, value in answers.items() if key in lower), f"Demo answer from {model.key.title()}: {prompt[:220].strip()}")
	return {
		"answer": answer,
		"task_type": task_type,
		"confidence": confidence,
		"confidence_source": "demo heuristic",
		"confidence_rationale": "No live Claude response was available; this is a local demonstration estimate.",
		"flagged_complex": complex_request,
		"input_tokens": max(1, len(prompt.split()) * 2),
		"output_tokens": max(20, len(answer.split()) * 2),
	}


def complete(prompt: str, model: ModelConfig, task_type: str) -> dict[str, Any]:
	"""Return an answer and Haiku's self-assessed confidence when live API access works."""
	if not api_available():
		return _demo_response(prompt, model, task_type)

	from anthropic import Anthropic

	instruction = (
		"Return only valid JSON with keys: answer (string), task_type (one of classification, "
		"extraction, summarisation, q&a), confidence (number 0 to 1), confidence_rationale (string), "
		"flagged_complex (boolean). Confidence must reflect your uncertainty about the correctness "
		"of your answer, not how easy the prompt looks. Use lower confidence when facts are missing, "
		"the request is ambiguous, or the task needs multi-step reasoning. "
		f"Perform this {task_type} task.\n\nUser task: {prompt}"
	)
	try:
		response = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]).messages.create(
			model=model.name,
			max_tokens=600,
			temperature=0,
			messages=[{"role": "user", "content": instruction}],
		)
	except Exception:
		return _demo_response(prompt, model, task_type)
	text = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
	try:
		result = json.loads(text)
	except json.JSONDecodeError:
		result = {"answer": text, "task_type": task_type, "confidence": 0.5, "confidence_rationale": "The model response was not valid JSON.", "flagged_complex": True}
	result["confidence"] = max(0.0, min(1.0, float(result.get("confidence", 0.0))))
	result["confidence_source"] = "live Claude assessment"
	result.setdefault("confidence_rationale", "Haiku did not provide a rationale.")
	result["input_tokens"] = response.usage.input_tokens
	result["output_tokens"] = response.usage.output_tokens
	return result
