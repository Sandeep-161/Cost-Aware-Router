"""Streamlit dashboard for the cost-aware multi-model router."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import streamlit as st

from claude_client import api_available, complete
from evaluator import evaluate_dataset
from logger import log_request
from router import HAIKU, SONNET, RouteResult, complexity_flag, estimate_cost, escalation_reason, should_escalate


ROOT = Path(__file__).parent


def route_request(prompt: str, task_type: str, threshold: float) -> RouteResult:
	started = time.perf_counter()
	fast = complete(prompt, HAIKU, task_type)
	confidence = float(fast.get("confidence", 0.0))
	flagged = bool(fast.get("flagged_complex", complexity_flag(prompt, task_type)))
	escalated = should_escalate(confidence, flagged, threshold)
	reason = escalation_reason(confidence, flagged) if escalated else "Haiku confidence passed and request was not flagged."
	final = complete(prompt, SONNET, task_type) if escalated else fast
	model = SONNET if escalated else HAIKU
	cost = estimate_cost(model, int(final.get("input_tokens", 0)), int(final.get("output_tokens", 0)))
	return RouteResult(
		answer=str(final["answer"]),
		task_type=task_type,
		confidence=confidence,
		confidence_source=str(fast.get("confidence_source", "unknown")),
		confidence_rationale=str(fast.get("confidence_rationale", "")),
		flagged_complex=flagged,
		model=model,
		escalated=escalated,
		escalation_reason=reason,
		input_tokens=int(final.get("input_tokens", 0)),
		output_tokens=int(final.get("output_tokens", 0)),
		cost_usd=cost,
	)


st.set_page_config(page_title="Cost-Aware Router", page_icon="CA", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root { --ink:#10202b; --muted:#53656f; --paper:#f4f6f8; --line:#d4dde2; --teal:#087f72; --teal-dark:#05665c; --navy:#102b3a; --white:#ffffff; }
.stApp { background:var(--paper); color:var(--ink); font-family:'Segoe UI', Arial, sans-serif; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:var(--navy); border-right:0; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span { color:#f4f8fa !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div { background:#183b4b; border:1px solid #52717d; }
[data-testid="stSidebar"] [data-baseweb="select"] * { color:#ffffff !important; }
[data-testid="stSidebar"] [data-testid="stSlider"] { background:transparent; }
h1, h2, h3 { font-family:'Segoe UI', Arial, sans-serif; letter-spacing:0; color:var(--ink); font-weight:700; }
h1 { font-size:2.45rem; line-height:1.08; margin-bottom:.35rem; }
h2 { font-size:1.25rem; }
.eyebrow { color:var(--teal-dark); text-transform:uppercase; letter-spacing:.12em; font-size:.72rem; font-weight:700; margin-bottom:.65rem; }
.hero { padding:1.8rem 0 1.15rem; border-bottom:1px solid var(--line); margin-bottom:1.25rem; }
.hero-copy { color:var(--muted); font-size:1rem; max-width:680px; }
.status-pill { display:inline-block; padding:.35rem .65rem; border-radius:999px; background:#d9f0e8; color:#126b5e; font-size:.75rem; font-weight:700; }
.status-pill.warn { background:#fff0df; color:#a35327; }
.workbench { background:var(--white); border:1px solid var(--line); border-radius:10px; padding:1.1rem 1.2rem .8rem; box-shadow:0 8px 26px rgba(16,32,43,.05); }
.section-label { color:var(--muted); font-size:.72rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; margin:.25rem 0 .65rem; }
.result-panel { background:var(--navy); color:#f3f7f4; border-radius:10px; padding:1.25rem 1.35rem; min-height:188px; }
.result-panel h3 { color:#ffffff; margin-top:0; }
.result-panel p { color:#e5eef1; line-height:1.65; }
.route-tag { color:#8ed8c9; text-transform:uppercase; letter-spacing:.1em; font-size:.7rem; font-weight:700; }
[data-baseweb="textarea"] { background:var(--white); border:1px solid #b9c7ce; border-radius:7px; }
[data-baseweb="textarea"] textarea { background:#ffffff !important; color:var(--ink) !important; caret-color:var(--teal); font-family:'Segoe UI', Arial, sans-serif; font-size:1rem; line-height:1.5; }
[data-baseweb="textarea"] textarea::placeholder { color:#71828b !important; opacity:1; }
[data-testid="stMetric"] { background:var(--white); border:1px solid var(--line); border-radius:8px; padding:.8rem 1rem; }
[data-testid="stMetricLabel"] { color:var(--muted); }
[data-testid="stMetricValue"] { color:var(--ink); font-family:'Segoe UI', Arial, sans-serif; }
div.stButton > button { border-radius:6px; font-weight:700; min-height:2.7rem; color:var(--ink); border-color:#b9c7ce; background:#ffffff; }
div.stButton > button[kind="primary"] { background:var(--teal); border-color:var(--teal); color:#ffffff; }
div.stButton > button:hover { border-color:var(--teal); color:var(--teal-dark); }
.small-note { color:var(--muted); font-size:.82rem; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><div class="eyebrow">Inference control room / v1.0</div><h1>Cost-Aware Router</h1><div class="hero-copy">Route every request to the cheapest model that can actually handle it. Haiku moves fast; Sonnet steps in when the work needs more depth.</div></div>', unsafe_allow_html=True)

with st.sidebar:
	st.markdown("### ROUTER CONTROL")
	st.caption("Tune the policy, then send a task through the workbench.")
	task_type = st.selectbox("Task type", ["classification", "extraction", "summarisation", "q&a"])
	threshold = st.slider("Haiku confidence threshold", 0.50, 0.95, 0.72, 0.01)
	if api_available():
		st.markdown('<span class="status-pill">CLAUDE KEY CONFIGURED</span>', unsafe_allow_html=True)
	else:
		st.markdown('<span class="status-pill warn">DEMO MODE ACTIVE</span>', unsafe_allow_html=True)
	st.markdown("---")
	st.markdown("**Model economics**")
	st.caption("Haiku  ·  $0.80 / $4.00 per 1M tokens")
	st.caption("Sonnet  ·  $3.00 / $15.00 per 1M tokens")

if "requests" not in st.session_state:
	st.session_state.requests = []


left, right = st.columns([1.05, .95], gap="large")
with left:
	st.markdown('<div class="workbench">', unsafe_allow_html=True)
	st.markdown('<div class="section-label">01 / Submit a task</div>', unsafe_allow_html=True)
	prompt = st.text_area("Your task", height=185, label_visibility="collapsed", placeholder="Classify this review...\nExtract names, dates, or locations...\nSummarise a report...\nAnswer a question...")
	st.markdown('<div class="small-note">The router always tests Haiku first, then escalates only when the confidence or complexity policy requires it.</div>', unsafe_allow_html=True)
	if st.button("Run request", type="primary", use_container_width=True, disabled=not prompt.strip()):
		with st.spinner("Routing request..."):
			result = route_request(prompt.strip(), task_type, threshold)
		st.session_state.requests.append(result)
		log_request(ROOT / "request_logs.csv", {"task_type": result.task_type, "model": result.model.name, "escalated": result.escalated, "reason": result.escalation_reason, "confidence": result.confidence, "confidence_source": result.confidence_source, "confidence_rationale": result.confidence_rationale, "cost_usd": result.cost_usd, "latency_ms": 0, "success": True})
	st.markdown('</div>', unsafe_allow_html=True)

with right:
	st.markdown('<div class="section-label">02 / Latest response</div>', unsafe_allow_html=True)
	if st.session_state.requests:
		latest = st.session_state.requests[-1]
		st.markdown(f'<div class="result-panel"><div class="route-tag">{latest.model.key} handled this request</div><h3>Answer</h3><p>{latest.answer}</p></div>', unsafe_allow_html=True)
		if latest.escalated:
			st.warning(f"Escalated: {latest.escalation_reason}")
		st.caption(f"Confidence source: {latest.confidence_source} | {latest.confidence_rationale}")
	else:
		st.markdown('<div class="result-panel"><div class="route-tag">Awaiting task</div><h3>Your result will appear here</h3><p>Submit a classification, extraction, summary, or Q&A request to see the routing decision and cost.</p></div>', unsafe_allow_html=True)

st.markdown("### Operating picture")
requests = st.session_state.requests
total_cost = sum(item.cost_usd for item in requests)
always_sonnet = sum(estimate_cost(SONNET, item.input_tokens, item.output_tokens) for item in requests)
a, b, c, d = st.columns(4)
a.metric("Requests handled", len(requests))
b.metric("Cumulative savings", f"${always_sonnet - total_cost:.6f}")
c.metric("Haiku share", f"{sum(not item.escalated for item in requests) / len(requests):.0%}" if requests else "0%")
d.metric("Current spend", f"${total_cost:.6f}")

eval_col, _ = st.columns([1, 2])
with eval_col:
	if st.button("Run held-out evaluation", use_container_width=True):
		with st.spinner("Evaluating test set..."):
			report = evaluate_dataset(ROOT / "test_data.csv")
		e1, e2, e3 = st.columns(3)
		e1.metric("Held-out inputs", report["total"])
		e2.metric("Accuracy", f"{report['accuracy']:.0%}")
		e3.metric("Evaluation savings", f"${report['savings_usd']:.6f}")
		st.dataframe(pd.DataFrame(report["results"]), use_container_width=True, hide_index=True)

if requests:
	st.markdown("### Request history")
	st.dataframe(pd.DataFrame([{"task": item.task_type, "model": item.model.key, "confidence": f"{item.confidence:.0%}", "source": item.confidence_source, "escalated": item.escalated, "cost": f"${item.cost_usd:.6f}", "reason": item.escalation_reason} for item in requests]), use_container_width=True, hide_index=True)
