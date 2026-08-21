"""Routing policy for the cost-aware multi-model router."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
	key: str
	name: str
	input_cost_per_million: float
	output_cost_per_million: float


HAIKU = ModelConfig("haiku", "claude-3-5-haiku-latest", 0.80, 4.00)
SONNET = ModelConfig("sonnet", "claude-3-5-sonnet-latest", 3.00, 15.00)


@dataclass
class RouteResult:
	answer: str
	task_type: str
	confidence: float
	confidence_source: str
	confidence_rationale: str
	flagged_complex: bool
	model: ModelConfig
	escalated: bool
	escalation_reason: str
	input_tokens: int
	output_tokens: int
	cost_usd: float


def estimate_cost(model: ModelConfig, input_tokens: int, output_tokens: int) -> float:
	return (
		input_tokens * model.input_cost_per_million
		+ output_tokens * model.output_cost_per_million
	) / 1_000_000


def complexity_flag(prompt: str, task_type: str) -> bool:
	words = len(prompt.split())
	signals = ("compare", "design", "debug", "calculate", "multi-step", "code", "contract")
	return words > 80 or task_type == "q&a" and ("why" in prompt.lower() or "how" in prompt.lower()) or any(
		signal in prompt.lower() for signal in signals
	)


def escalation_reason(confidence: float, flagged_complex: bool) -> str:
	reasons = []
	if confidence < 0.72:
		reasons.append(f"Haiku confidence {confidence:.0%} was below 72%")
	if flagged_complex:
		reasons.append("the request was flagged as complex")
	return " and ".join(reasons) + "."


def should_escalate(confidence: float, flagged_complex: bool, threshold: float = 0.72) -> bool:
	return confidence < threshold or flagged_complex
