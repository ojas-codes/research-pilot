"""ResearchPilot web UI.

streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import anthropic
import pandas as pd
import streamlit as st

from research_pilot import __version__
from research_pilot.agent import (
    CITATION_RE,
    AgentResult,
    Completed,
    Conversation,
    DemoResearchAgent,
    ResearchAgent,
    TextDelta,
    ToolCall,
    ToolResult,
    TraceStore,
)
from research_pilot.config import Settings, get_settings
from research_pilot.retrieval import KnowledgeBase, build_knowledge_base

st.set_page_config(
    page_title="ResearchPilot — Agentic RAG Workspace",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

BRAND_SVG = """
<svg width="26" height="26" viewBox="0 0 28 28" fill="none" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">
  <rect width="28" height="28" rx="8" fill="url(#rp_grad)"/>
  <path d="M8.5 19.5V8.5H14.8C17.2 8.5 18.8 9.9 18.8 12.1C18.8 13.7 17.9 14.9 16.4 15.4
           L19.4 19.5H16.5L13.9 15.8H11.1V19.5H8.5ZM11.1 13.7H14.5C15.6 13.7 16.2 13.1
           16.2 12.1C16.2 11.1 15.6 10.6 14.5 10.6H11.1V13.7Z" fill="white"/>
  <circle cx="20.5" cy="8.5" r="2.1" fill="#5eead4"/>
  <defs>
    <linearGradient id="rp_grad" x1="0" y1="0" x2="28" y2="28" gradientUnits="userSpaceOnUse">
      <stop stop-color="#4338ca"/>
      <stop offset="1" stop-color="#0d9488"/>
    </linearGradient>
  </defs>
</svg>
"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
  --in-oklab: ;
  --rp-bg: #f8fafc;
  --rp-surface: #ffffff;
  --rp-surface-alt: #f1f5f9;
  --rp-ink: #0f172a;
  --rp-body: #334155;
  --rp-muted: #475569;
  --rp-border: #cbd5e1;
  --rp-border-soft: #e2e8f0;
  --rp-accent: #4338ca;
  --rp-accent-bright: #4f46e5;
  --rp-accent-soft: #eef2ff;
  --rp-teal: #0f766e;
  --rp-teal-soft: #f0fdfa;
  --rp-ok: #047857;
  --rp-ok-soft: #ecfdf5;
  --rp-warn: #92400e;
  --rp-warn-border: #d97706;
  --rp-warn-soft: #fffbeb;
  --rp-err: #be123c;
  --rp-err-soft: #fff1f2;
  --rp-font: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  --rp-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  --rp-shadow-xs: 0 1px 2px rgba(15, 23, 42, 0.05);
  --rp-shadow-sm: 0 1px 3px rgba(15, 23, 42, 0.06), 0 4px 12px rgba(15, 23, 42, 0.04);
  --rp-shadow-md: 0 4px 10px rgba(15, 23, 42, 0.06), 0 12px 28px rgba(67, 56, 202, 0.08);
  --rp-radius: 14px;
}

@supports (background: linear-gradient(in oklab, white, black)) {
  :root {
    --in-oklab: in oklab;
  }
}

/* Global typography & chrome cleanup */
html, body, [class*="css"], .stApp {
  font-family: var(--rp-font);
  color: var(--rp-ink);
  line-height: 1.55;
}

.stApp {
  background:
    radial-gradient(ellipse 80% 45% at 50% -10%, rgba(67, 56, 202, 0.08), transparent 65%),
    radial-gradient(ellipse 55% 40% at 92% 4%, rgba(15, 118, 110, 0.06), transparent 60%),
    var(--rp-bg);
}

#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
  visibility: hidden;
  height: 0;
}

header[data-testid="stHeader"] {
  background: transparent;
  backdrop-filter: none;
}

.block-container {
  padding-top: 2.6rem;
  padding-bottom: 3rem;
  max-width: 1200px;
}

[data-testid="stSliderThumbValue"],
[data-testid="stTickBarMin"],
[data-testid="stTickBarMax"] {
  white-space: nowrap;
}

h1, h2, h3, h4 {
  font-family: var(--rp-font);
  letter-spacing: -0.02em;
  text-wrap: balance;
  color: var(--rp-ink);
}

p, li {
  text-wrap: pretty;
  overflow-wrap: break-word;
}

/* Compositor-only entrance animations (respecting reduced motion) */
@keyframes rpFadeSlideUp {
  from {
    opacity: 0;
    transform: translateY(10px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

@keyframes rpGentlePulse {
  0%, 100% {
    opacity: 1;
    transform: scale(1);
  }
  50% {
    opacity: 0.45;
    transform: scale(0.86);
  }
}

@keyframes rpCaretPulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.15; }
}

/* Sidebar styling */
[data-testid="stSidebar"] {
  background: var(--rp-surface);
  border-right: 1px solid var(--rp-border-soft);
}

[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.25rem;
}

.rp-brand-lockup {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  padding: 0.25rem 0 0.35rem;
}

.rp-brand-title {
  font-weight: 800;
  font-size: 1.18rem;
  letter-spacing: -0.025em;
  color: var(--rp-ink);
  line-height: 1.15;
}

.rp-brand-title span {
  color: var(--rp-accent);
}

.rp-brand-sub {
  color: var(--rp-muted);
  font-size: 0.78rem;
  font-weight: 500;
  margin-top: 0.1rem;
}

.rp-section-label {
  font-size: 0.72rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--rp-muted);
  margin: 0.25rem 0 0.5rem;
}

/* Hero banner */
.rp-hero {
  position: relative;
  border: 1px solid var(--rp-border-soft);
  border-radius: 18px;
  padding: 1.35rem 1.6rem;
  margin-bottom: 1.25rem;
  background: linear-gradient(
    135deg var(--in-oklab),
    #ffffff 0%,
    #f5f7ff 58%,
    #f0fdfa 100%
  );
  box-shadow: var(--rp-shadow-sm);
  overflow: hidden;
  @media (prefers-reduced-motion: no-preference) {
    animation: rpFadeSlideUp 0.42s cubic-bezier(0.16, 1, 0.3, 1) both;
  }
}

.rp-hero::before {
  content: "";
  position: absolute;
  inset: 0 0 auto 0;
  height: 3px;
  background: linear-gradient(90deg var(--in-oklab), var(--rp-accent), var(--rp-teal));
}

.rp-hero-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
}

.rp-hero h1 {
  font-size: clamp(1.45rem, 1.15rem + 1.1vw, 1.95rem);
  font-weight: 800;
  margin: 0;
  line-height: 1.2;
}

.rp-hero p {
  color: var(--rp-muted);
  font-size: 0.94rem;
  margin: 0.35rem 0 0;
  max-width: 68ch;
}

.rp-badge-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem;
}

.rp-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  border-radius: 999px;
  padding: 0.28rem 0.75rem;
  font-size: 0.76rem;
  font-weight: 600;
  border: 1px solid var(--rp-border-soft);
  background: var(--rp-surface);
  color: var(--rp-body);
  box-shadow: var(--rp-shadow-xs);
}

.rp-badge.live {
  background: var(--rp-ok-soft);
  border-color: #a7f3d0;
  color: var(--rp-ok);
}

.rp-badge.demo {
  background: var(--rp-accent-soft);
  border-color: #c7d2fe;
  color: var(--rp-accent);
}

.rp-badge.mode {
  background: var(--rp-teal-soft);
  border-color: #99f6e4;
  color: var(--rp-teal);
}

.rp-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: currentColor;
  display: inline-block;
  @media (prefers-reduced-motion: no-preference) {
    animation: rpGentlePulse 2.4s ease-in-out infinite;
  }
}

/* Metric / KPI stat tiles */
.rp-stat {
  border: 1px solid var(--rp-border-soft);
  border-radius: var(--rp-radius);
  padding: 0.85rem 1rem;
  background: var(--rp-surface);
  box-shadow: var(--rp-shadow-xs);
  transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s cubic-bezier(0.16, 1, 0.3, 1);
  @media (prefers-reduced-motion: no-preference) {
    animation: rpFadeSlideUp 0.38s cubic-bezier(0.16, 1, 0.3, 1) both;
  }
}

.rp-stat:hover {
  border-color: #a5b4fc;
  box-shadow: var(--rp-shadow-md);
  @media (prefers-reduced-motion: no-preference) {
    transform: translateY(-2px);
  }
}

.rp-stat .l {
  color: var(--rp-muted);
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
}

.rp-stat .v {
  font-weight: 800;
  font-size: 1.25rem;
  color: var(--rp-ink);
  letter-spacing: -0.02em;
  margin-top: 0.15rem;
}

.rp-stat.delay-1 { animation-delay: 0.05s; }
.rp-stat.delay-2 { animation-delay: 0.10s; }
.rp-stat.delay-3 { animation-delay: 0.15s; }

/* Source & retrieval cards */
.rp-source {
  border: 1px solid var(--rp-border-soft);
  border-left: 3px solid var(--rp-accent);
  border-radius: 12px;
  padding: 0.85rem 1rem;
  margin: 0.55rem 0;
  background: var(--rp-surface);
  font-size: 0.88rem;
  box-shadow: var(--rp-shadow-xs);
  transition: border-color 0.18s ease, box-shadow 0.2s ease, transform 0.2s cubic-bezier(0.16, 1, 0.3, 1);
  @media (prefers-reduced-motion: no-preference) {
    animation: rpFadeSlideUp 0.34s cubic-bezier(0.16, 1, 0.3, 1) both;
  }
}

.rp-source:hover {
  border-color: #818cf8;
  box-shadow: var(--rp-shadow-md);
  @media (prefers-reduced-motion: no-preference) {
    transform: translateY(-2px);
  }
}

.rp-source .hdr {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  align-items: center;
  margin-bottom: 0.45rem;
}

.rp-source .n {
  background: linear-gradient(135deg var(--in-oklab), var(--rp-accent), var(--rp-accent-bright));
  color: #ffffff;
  border-radius: 6px;
  padding: 0.1rem 0.48rem;
  font-size: 0.74rem;
  font-weight: 700;
}

.rp-source .t {
  font-weight: 700;
  color: var(--rp-ink);
}

.rp-source .id {
  color: var(--rp-muted);
  font-family: var(--rp-mono);
  font-size: 0.72rem;
  margin-left: auto;
  background: var(--rp-surface-alt);
  padding: 0.1rem 0.45rem;
  border-radius: 6px;
}

.rp-source .x {
  color: var(--rp-body);
  line-height: 1.55;
}

.rp-score-bar-wrap {
  margin-top: 0.55rem;
  display: flex;
  align-items: center;
  gap: 0.55rem;
}

.rp-score-track {
  flex: 1;
  height: 5px;
  border-radius: 999px;
  background: var(--rp-surface-alt);
  overflow: hidden;
}

.rp-score-fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg var(--in-oklab), var(--rp-accent), var(--rp-teal));
}

/* Inline citation pills */
.rp-cite {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: var(--rp-accent-soft);
  color: var(--rp-accent);
  border: 1px solid #c7d2fe;
  border-radius: 6px;
  padding: 0 0.4rem;
  margin: 0 0.12rem;
  font-size: 0.76em;
  font-weight: 700;
  vertical-align: baseline;
  transition: background-color 0.15s ease, color 0.15s ease;
}

.rp-cite:hover {
  background: var(--rp-accent);
  color: #ffffff;
}

.rp-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  align-items: center;
  color: var(--rp-muted);
  font-size: 0.76rem;
  font-family: var(--rp-mono);
  margin-top: 0.7rem;
  padding-top: 0.55rem;
  border-top: 1px dashed var(--rp-border-soft);
}

.rp-step {
  font-family: var(--rp-mono);
  font-size: 0.79rem;
  padding: 0.35rem 0.55rem;
  margin: 0.25rem 0;
  border-radius: 8px;
  background: var(--rp-surface-alt);
  color: var(--rp-body);
  border: 1px solid var(--rp-border-soft);
}

.rp-step .ok { color: var(--rp-ok); font-weight: 700; }
.rp-step .err { color: var(--rp-err); font-weight: 700; }

.rp-pill {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 1.55rem;
  border: 1px solid var(--rp-border-soft);
  border-radius: 999px;
  padding: 0.05rem 0.5rem;
  font-size: 0.72rem;
  font-weight: 700;
  font-family: var(--rp-mono);
  color: var(--rp-accent);
  margin-right: 0.45rem;
  background: var(--rp-accent-soft);
}

.rp-doc-row {
  display: flex;
  align-items: center;
  padding: 0.28rem 0;
  font-size: 0.81rem;
  color: var(--rp-body);
  border-bottom: 1px solid #f1f5f9;
}

.rp-doc-row:last-child {
  border-bottom: none;
}

/* Info / Demo / Warning banner */
.rp-banner {
  display: flex;
  align-items: flex-start;
  gap: 0.65rem;
  border: 1px solid #c7d2fe;
  border-left: 4px solid var(--rp-accent);
  background: linear-gradient(90deg var(--in-oklab), var(--rp-accent-soft), #ffffff);
  color: var(--rp-ink);
  padding: 0.75rem 1rem;
  border-radius: 12px;
  font-size: 0.87rem;
  margin-bottom: 1rem;
  box-shadow: var(--rp-shadow-xs);
}

.rp-banner.warn {
  border-color: #fde68a;
  border-left-color: var(--rp-warn-border);
  background: linear-gradient(90deg var(--in-oklab), var(--rp-warn-soft), #ffffff);
  color: var(--rp-warn);
}

.rp-banner-icon {
  font-weight: 800;
  font-size: 0.95rem;
  line-height: 1.4;
}

/* Mode header pill in Retrieval Lab */
.rp-mode-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.5rem 0.8rem;
  border-radius: 10px;
  background: var(--rp-surface);
  border: 1px solid var(--rp-border-soft);
  font-weight: 700;
  font-size: 0.82rem;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--rp-ink);
  margin-bottom: 0.5rem;
  box-shadow: var(--rp-shadow-xs);
}

.rp-mode-tag {
  font-size: 0.7rem;
  font-weight: 600;
  text-transform: none;
  letter-spacing: 0;
  color: var(--rp-accent);
  background: var(--rp-accent-soft);
  padding: 0.1rem 0.5rem;
  border-radius: 999px;
}

/* Polished Streamlit Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 0.35rem;
  background: var(--rp-surface);
  border: 1px solid var(--rp-border-soft);
  border-radius: 12px;
  padding: 0.3rem;
  box-shadow: var(--rp-shadow-xs);
}

.stTabs [data-baseweb="tab"] {
  border-radius: 9px;
  padding: 0.48rem 1rem;
  font-weight: 600;
  font-size: 0.88rem;
  color: var(--rp-muted);
  transition: background-color 0.18s ease, color 0.18s ease;
}

.stTabs [data-baseweb="tab"]:hover {
  background: var(--rp-surface-alt);
  color: var(--rp-ink);
}

.stTabs [aria-selected="true"] {
  background: var(--rp-accent-soft) !important;
  color: var(--rp-accent) !important;
}

.stTabs [data-baseweb="tab-highlight"] {
  display: none;
}

/* Interactive prompt buttons */
.stButton > button {
  border-radius: 12px;
  border: 1px solid var(--rp-border-soft);
  background: var(--rp-surface);
  color: var(--rp-ink);
  font-family: var(--rp-font);
  font-weight: 500;
  text-align: left;
  height: auto;
  min-block-size: 3rem;
  white-space: normal;
  align-items: flex-start;
  justify-content: flex-start;
  padding: 0.8rem 1rem;
  box-shadow: var(--rp-shadow-xs);
  transition: border-color 0.18s ease, background-color 0.18s ease, box-shadow 0.2s ease,
    transform 0.2s cubic-bezier(0.16, 1, 0.3, 1);
}

.stButton > button p {
  white-space: normal;
  text-align: left;
  line-height: 1.45;
}

.stButton > button:hover {
  border-color: var(--rp-accent);
  background: #fafbff;
  color: var(--rp-accent);
  box-shadow: var(--rp-shadow-md);
  @media (prefers-reduced-motion: no-preference) {
    transform: translateY(-2px);
  }
}

.stButton > button:focus-visible {
  outline: 2px solid var(--rp-accent);
  outline-offset: 2px;
}

/* Chat messages */
[data-testid="stChatMessage"] {
  background: var(--rp-surface);
  border: 1px solid var(--rp-border-soft);
  border-radius: 16px;
  padding: 1rem 1.2rem;
  margin-bottom: 0.85rem;
  box-shadow: var(--rp-shadow-xs);
  @media (prefers-reduced-motion: no-preference) {
    animation: rpFadeSlideUp 0.32s cubic-bezier(0.16, 1, 0.3, 1) both;
  }
}

[data-testid="stChatInput"] textarea {
  font-family: var(--rp-font);
}

.rp-cursor {
  display: inline-block;
  color: var(--rp-accent);
  font-weight: 700;
  @media (prefers-reduced-motion: no-preference) {
    animation: rpCaretPulse 0.95s ease-in-out infinite;
  }
}

/* Expander cards */
[data-testid="stExpander"] {
  border: 1px solid var(--rp-border-soft);
  border-radius: 12px;
  background: var(--rp-surface);
  overflow: hidden;
}

/* Forced Colors Mode accessibility fallback */
@media (forced-colors: active) {
  .rp-hero, .rp-stat, .rp-source, .rp-badge, .rp-banner, .rp-cite {
    border: 1px solid CanvasText;
    box-shadow: none;
  }
  .rp-hero::before {
    background: Highlight;
  }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

EXAMPLES: list[tuple[str, str]] = [
    ("Incident Analysis", "What caused the Lakeside General outage, and what changed afterwards?"),
    ("Pricing & Math", "What do 30 Courier C3 robots cost in 2026 after the volume discount?"),
    ("Recall Verification", "How can a customer tell if a robot is affected by the battery recall?"),
    ("Compliance Policy", "How long are delivery logs kept, and can that be extended?"),
]

MODE_DESCRIPTIONS: dict[str, str] = {
    "bm25": "Lexical",
    "dense": "Semantic ONNX",
    "hybrid": "RRF Fusion",
    "rerank": "Cross-Encoder",
}


# ------------------------------------------------------------------ state & resources


@st.cache_resource(show_spinner="Indexing knowledge base...")
def load_kb(docs_dir: str, mode: str, signature: tuple[Any, ...]) -> KnowledgeBase:
    return build_knowledge_base(get_settings(), docs_dir=Path(docs_dir), mode=mode)  # type: ignore[arg-type]


def init_state() -> None:
    st.session_state.setdefault("sid", uuid.uuid4().hex[:12])
    st.session_state.setdefault("conversation", Conversation())
    st.session_state.setdefault("turns", [])  # list of {"question": str, "result": AgentResult}


def api_configured() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


def stat(label: str, value: str, delay_idx: int = 0) -> str:
    cls = f"rp-stat delay-{delay_idx}" if delay_idx else "rp-stat"
    return (
        f'<div class="{cls}"><div class="l">{html.escape(label)}</div><div class="v">{html.escape(value)}</div></div>'
    )


# ------------------------------------------------------------------ rendering helpers


def number_citations(answer: str, citations: list[str]) -> str:
    """Replace [chunk_id] markers with numbered badges that match the source list."""
    index = {cid: i for i, cid in enumerate(citations, start=1)}

    def repl(m: re.Match[str]) -> str:
        n = index.get(m.group(1))
        return f'<span class="rp-cite">{n}</span>' if n else ""

    return CITATION_RE.sub(repl, answer)


def render_sources(kb: KnowledgeBase, citations: list[str]) -> None:
    for i, cid in enumerate(citations, start=1):
        chunk = kb.get_chunk(cid)
        if chunk is None:
            continue
        snippet = html.escape(chunk.text[:340]) + ("..." if len(chunk.text) > 340 else "")
        st.markdown(
            f'<div class="rp-source"><div class="hdr"><span class="n">{i}</span>'
            f'<span class="t">{html.escape(chunk.citation_label)}</span>'
            f'<span class="id">{html.escape(cid)}</span></div><div class="x">{snippet}</div></div>',
            unsafe_allow_html=True,
        )


def render_meta(r: AgentResult) -> None:
    cost = f"${r.cost_usd:.4f}" if r.cost_usd is not None else "n/a"
    n_tools = len(r.steps)
    tool_lbl = "tool" if n_tools == 1 else "tools"
    call_lbl = "LLM call" if r.model_calls == 1 else "LLM calls"
    parts = [
        f"status: {r.status.replace('_', ' ')}",
        f"{n_tools} {tool_lbl}",
        f"{r.model_calls} {call_lbl}",
        f"{r.usage.total_tokens:,} tok",
        cost,
        f"{r.latency_s:.1f}s",
        f"trace {r.trace_id}",
    ]
    st.markdown(f'<div class="rp-meta">{" · ".join(parts)}</div>', unsafe_allow_html=True)
    if r.invalid_citations:
        st.caption(f"Unverified citations removed: {', '.join(r.invalid_citations)}")


def step_line(name: str, args: dict[str, Any], ok: bool, detail: str) -> str:
    a = html.escape(", ".join(f"{k}={v!r}" for k, v in args.items()))
    cls, mark = ("ok", "✓") if ok else ("err", "✗")
    return (
        f'<div class="rp-step"><span class="{cls}">{mark}</span> '
        f"<b>{html.escape(name)}</b>({a}) · {html.escape(detail)}</div>"
    )


def render_turn(kb: KnowledgeBase, question: str, r: AgentResult) -> None:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        st.markdown(number_citations(r.answer, r.citations), unsafe_allow_html=True)
        if r.citations:
            with st.expander(f"Verified Sources ({len(r.citations)})", expanded=False):
                render_sources(kb, r.citations)
        if r.steps:
            n_steps = len(r.steps)
            step_lbl = "step" if n_steps == 1 else "steps"
            with st.expander(f"Execution Trace ({n_steps} {step_lbl})", expanded=False):
                for s in r.steps:
                    detail = "error" if s.is_error else f"{s.duration_ms:.0f} ms"
                    st.markdown(step_line(s.name, s.input, not s.is_error, detail), unsafe_allow_html=True)
        render_meta(r)


# ------------------------------------------------------------------ sidebar


def sidebar(settings: Settings) -> tuple[KnowledgeBase, Settings]:
    with st.sidebar:
        st.markdown(
            f'<div class="rp-brand-lockup">{BRAND_SVG}'
            f'<div><div class="rp-brand-title">Research<span>Pilot</span></div>'
            f'<div class="rp-brand-sub">Agentic RAG · v{__version__}</div></div></div>',
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown('<div class="rp-section-label">Knowledge Base</div>', unsafe_allow_html=True)
        uploads = st.file_uploader(
            "Upload documents",
            type=["md", "txt", "pdf"],
            accept_multiple_files=True,
            help="Uploaded files replace the sample corpus for this session only.",
        )
        retrieval_options = ["hybrid", "rerank", "bm25", "dense"]
        default_idx = (
            retrieval_options.index(settings.retrieval_mode) if settings.retrieval_mode in retrieval_options else 0
        )
        mode = st.selectbox(
            "Retrieval strategy",
            retrieval_options,
            index=default_idx,
            help="Hybrid fuses BM25 + ONNX embeddings (RRF); Rerank adds second-stage cross-encoder scoring.",
        )

        if uploads:
            folder = Path(tempfile.gettempdir()) / f"rp_uploads_{st.session_state['sid']}"
            if folder.exists():
                shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True, exist_ok=True)
            hashes = []
            for f in uploads:
                raw = f.getvalue()
                safe_name = Path(f.name).name
                (folder / safe_name).write_bytes(raw)
                hashes.append((safe_name, hashlib.sha256(raw).hexdigest()[:16]))
            docs_dir, sig = str(folder), tuple(sorted(hashes))
        else:
            docs_dir, sig = str(settings.docs_dir), ()
        kb = load_kb(docs_dir, mode, sig)

        c1, c2 = st.columns(2)
        c1.markdown(stat("Documents", str(len(kb.documents))), unsafe_allow_html=True)
        c2.markdown(stat("Chunks", str(len(kb.chunks)), delay_idx=1), unsafe_allow_html=True)
        for w in kb.warnings:
            st.markdown(
                f'<div class="rp-banner warn"><span class="rp-banner-icon" aria-hidden="true">!</span>'
                f"<div>{html.escape(w.split('. ')[0])}.</div></div>",
                unsafe_allow_html=True,
            )
        with st.expander("Indexed Documents"):
            rows_html = "".join(
                f'<div class="rp-doc-row"><span class="rp-pill">{n}</span><span>{html.escape(doc_id)}</span></div>'
                for doc_id, n in kb.document_stats().items()
            )
            st.markdown(rows_html, unsafe_allow_html=True)

        st.divider()
        st.markdown('<div class="rp-section-label">Agent Controls</div>', unsafe_allow_html=True)
        demo_default = settings.demo_mode or not api_configured()
        demo_mode = st.toggle(
            "Offline Demo Mode",
            value=demo_default,
            help="Runs real retrieval + calculator tools with extractive citations and zero API calls.",
        )
        effort_options = ["low", "medium", "high", "xhigh", "max"]
        effort = st.selectbox(
            "Reasoning effort",
            effort_options,
            index=effort_options.index(settings.effort) if settings.effort in effort_options else 1,
        )
        max_steps = st.slider("Max model calls", 2, 15, settings.max_steps)
        if st.button("New conversation", width="stretch"):
            st.session_state.conversation = Conversation()
            st.session_state.turns = []
            st.rerun()
        st.caption(f"Active engine: `{'demo-extractive' if demo_mode else settings.model}`")
    return kb, settings.model_copy(update={"effort": effort, "max_steps": max_steps, "demo_mode": demo_mode})


# ------------------------------------------------------------------ tabs


def assistant_tab(kb: KnowledgeBase, settings: Settings) -> None:
    if settings.demo_mode:
        st.markdown(
            '<div class="rp-banner"><span class="rp-banner-icon" aria-hidden="true">✦</span>'
            "<div><strong>Offline Demo Mode active.</strong> Answers run real hybrid retrieval, "
            "the AST calculator, and verified citations with zero API calls. Set <code>ANTHROPIC_API_KEY</code> "
            "and toggle off Demo Mode in the sidebar for live Claude synthesis.</div></div>",
            unsafe_allow_html=True,
        )
    elif not api_configured():
        st.markdown(
            '<div class="rp-banner warn"><span class="rp-banner-icon" aria-hidden="true">!</span>'
            "<div><strong>No API key detected.</strong> Enable <strong>Offline Demo Mode</strong> in the sidebar "
            "or set <code>ANTHROPIC_API_KEY</code> and restart to chat.</div></div>",
            unsafe_allow_html=True,
        )

    for turn in st.session_state.turns:
        render_turn(kb, turn["question"], turn["result"])

    pending = None
    if not st.session_state.turns:
        st.markdown('<div class="rp-section-label">Suggested Research Prompts</div>', unsafe_allow_html=True)
        cols = st.columns(2)
        for i, (tag, q) in enumerate(EXAMPLES):
            if cols[i % 2].button(f"**{tag}**\n\n{q}", key=f"ex{i}", width="stretch"):
                pending = q

    question = st.chat_input("Ask a question about your documents...") or pending
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)
    store = TraceStore(settings.trace_dir)
    agent: ResearchAgent | DemoResearchAgent = (
        DemoResearchAgent(kb, settings, trace_store=store)
        if settings.demo_mode
        else ResearchAgent(kb, settings, trace_store=store)
    )
    with st.chat_message("assistant"):
        status = st.status("Researching knowledge base...", expanded=True)
        answer_box = st.empty()
        buffer, result = "", None
        call_inputs: dict[str, dict[str, Any]] = {}
        try:
            for ev in agent.run(question, st.session_state.conversation):
                if isinstance(ev, TextDelta):
                    buffer += ev.text
                    answer_box.markdown(buffer + ' <span class="rp-cursor">▌</span>', unsafe_allow_html=True)
                elif isinstance(ev, ToolCall):
                    call_inputs[ev.tool_use_id] = ev.input
                    buffer = ""
                    answer_box.empty()
                elif isinstance(ev, ToolResult):
                    detail = "error" if ev.is_error else f"{len(ev.chunk_ids)} passages · {ev.duration_ms:.0f} ms"
                    if ev.name == "calculator" and not ev.is_error:
                        detail = f"= {ev.output}"
                    args = call_inputs.get(ev.tool_use_id, {})
                    status.markdown(step_line(ev.name, args, not ev.is_error, detail), unsafe_allow_html=True)
                elif isinstance(ev, Completed):
                    result = ev.result
        except anthropic.AuthenticationError:
            status.update(label="Authentication failed", state="error")
            st.error("The Claude API rejected the API key. Check ANTHROPIC_API_KEY.")
            return
        except anthropic.APIError as e:
            status.update(label="Request failed", state="error")
            st.error(f"Claude API error: {e}")
            return
        assert result is not None
        status.update(label=f"Completed with {len(result.steps)} tool calls", state="complete", expanded=False)
        answer_box.empty()
    st.session_state.turns.append({"question": question, "result": result})
    st.rerun()


def retrieval_tab(kb: KnowledgeBase) -> None:
    st.markdown(
        '<div class="rp-banner"><span class="rp-banner-icon" aria-hidden="true">⌕</span>'
        "<div><strong>Side-by-side Retrieval Lab.</strong> Inspect exact scores and per-retriever ranks across "
        "every enabled strategy in real time with zero API calls.</div></div>",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns([4, 1])
    query = c1.text_input("Search query", value="firmware update elevator failure", label_visibility="collapsed")
    k = c2.number_input("Top k", 1, 10, 5, label_visibility="collapsed")
    if not query:
        return
    modes = kb.available_modes
    cols = st.columns(len(modes))
    for col, mode in zip(cols, modes, strict=True):
        with col:
            tag = MODE_DESCRIPTIONS.get(mode, "Retriever")
            st.markdown(
                f'<div class="rp-mode-hdr"><span>{html.escape(mode)}</span>'
                f'<span class="rp-mode-tag">{html.escape(tag)}</span></div>',
                unsafe_allow_html=True,
            )
            hits = kb.search(query, k=int(k), mode=mode)
            max_score = max((abs(h.score) for h in hits), default=1.0) or 1.0
            for i, r in enumerate(hits, start=1):
                ranks = " · ".join(f"{n} #{rk}" for n, rk in r.ranks.items())
                pct = max(8, min(100, round((max(r.score, 0.0) / max_score) * 100)))
                st.markdown(
                    f'<div class="rp-source"><div class="hdr"><span class="n">{i}</span>'
                    f'<span class="t">{html.escape(r.chunk.citation_label)}</span></div>'
                    f'<div class="x">{html.escape(r.chunk.text[:195])}...</div>'
                    f'<div class="rp-score-bar-wrap">'
                    f'<div class="rp-score-track" aria-hidden="true">'
                    f'<div class="rp-score-fill" style="width:{pct}%"></div></div>'
                    f'<span style="font-family:var(--rp-mono);font-size:0.74rem;color:var(--rp-muted);">'
                    f"{r.score:.3f}</span></div>"
                    f'<div class="rp-meta">{html.escape(ranks)} · {html.escape(r.chunk.chunk_id)}</div></div>',
                    unsafe_allow_html=True,
                )


def traces_tab(settings: Settings) -> None:
    rows = TraceStore(settings.trace_dir).load(200)
    if not rows:
        st.markdown(
            '<div class="rp-banner"><span class="rp-banner-icon" aria-hidden="true">◎</span>'
            "<div><strong>No traces recorded yet.</strong> Ask a question in the Assistant tab to inspect "
            "per-span timings, tool inputs, token usage, and cost here.</div></div>",
            unsafe_allow_html=True,
        )
        return
    df = pd.DataFrame(
        [
            {
                "trace": t["trace_id"],
                "started": t["started_at"],
                "status": t["status"],
                "tool calls": sum(s["kind"] == "tool" for s in t["spans"]),
                "tokens": t["usage"]["total_tokens"],
                "cost $": t.get("cost_usd") or 0.0,
                "latency s": round(t["latency_s"], 2),
                "question": t["question"],
            }
            for t in rows
        ]
    )
    c = st.columns(4)
    c[0].markdown(stat("Total Queries", str(len(df))), unsafe_allow_html=True)
    c[1].markdown(stat("Median Latency", f"{df['latency s'].median():.2f}s", delay_idx=1), unsafe_allow_html=True)
    c[2].markdown(stat("p95 Latency", f"{df['latency s'].quantile(0.95):.2f}s", delay_idx=2), unsafe_allow_html=True)
    c[3].markdown(stat("Total Cost", f"${df['cost $'].sum():.4f}", delay_idx=3), unsafe_allow_html=True)
    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={"cost $": st.column_config.NumberColumn(format="$%.4f")},
    )
    chosen = st.selectbox("Inspect trace spans", df["trace"])
    trace = next(t for t in rows if t["trace_id"] == chosen)
    spans = pd.DataFrame(
        [
            {
                "kind": s["kind"],
                "name": s["name"],
                "start ms": round(s["start"] * 1000),
                "duration ms": round((s["end"] - s["start"]) * 1000),
                "details": json.dumps({k: v for k, v in s["attributes"].items() if k != "chunk_ids"}, default=str),
            }
            for s in trace["spans"]
        ]
    )
    st.dataframe(spans, hide_index=True, width="stretch")
    with st.expander("Recorded Answer"):
        st.markdown(trace["answer"])


def evaluation_tab() -> None:
    reports = Path("reports")
    shown = False
    for name, title in [("agent", "End-to-End Agent Evaluation"), ("retrieval", "Retrieval Ablation Benchmark")]:
        path = reports / f"{name}.json"
        if not path.exists():
            continue
        shown = True
        data = json.loads(path.read_text(encoding="utf-8"))
        st.markdown(f"#### {title}")
        meta = data.get("metadata", {})
        st.caption(" · ".join(f"{k}: {v}" for k, v in meta.items()))
        s = data["summary"]
        table = {"overall": s["overall"], **s["by_category"]} if "overall" in s else s
        df = pd.DataFrame(table).T.round(3)

        if "overall" not in s and not df.empty:
            best_recall = df["recall@5"].max() if "recall@5" in df.columns else 0.0
            best_mrr = df["mrr"].max() if "mrr" in df.columns else 0.0
            best_ndcg = df["ndcg@5"].max() if "ndcg@5" in df.columns else 0.0
            cols = st.columns(4)
            cols[0].markdown(stat("Questions", str(data.get("questions", "-"))), unsafe_allow_html=True)
            cols[1].markdown(stat("Recall@5", f"{best_recall:.3f}", delay_idx=1), unsafe_allow_html=True)
            cols[2].markdown(stat("Best MRR", f"{best_mrr:.3f}", delay_idx=2), unsafe_allow_html=True)
            cols[3].markdown(stat("Best nDCG", f"{best_ndcg:.3f}", delay_idx=3), unsafe_allow_html=True)
            st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

        st.dataframe(df, width="stretch")
        if "overall" in s and "accuracy" in df.columns:
            st.bar_chart(df[["accuracy", "strict_accuracy"]], stack=False, color=["#4338ca", "#0f766e"])
        elif "overall" not in s and len(df) > 1:
            metric_cols = [c for c in df.columns if not c.endswith("_ms")]
            palette = ["#4338ca", "#0f766e", "#6366f1", "#14b8a6"][: len(metric_cols)]
            st.bar_chart(df[metric_cols], stack=False, color=palette)
    if not shown:
        st.info("No reports yet. Run `rp eval retrieval --rerank` (offline) or `rp eval agent`.")
    else:
        st.caption("Regenerate benchmarks with `rp eval retrieval --rerank` and `rp eval agent`.")


# ------------------------------------------------------------------ main


def main() -> None:
    init_state()
    kb, settings = sidebar(get_settings())
    mode_cls = "demo" if settings.demo_mode else "live"
    mode_label = "Offline Demo Mode" if settings.demo_mode else "Live Claude API"
    st.markdown(
        f'<div class="rp-hero">'
        f'<div class="rp-hero-top">'
        f"<div><h1>ResearchPilot Workspace</h1>"
        f"<p>Multi-step agentic search, exact AST arithmetic, and verifiable passage-level citations.</p></div>"
        f'<div class="rp-badge-row">'
        f'<span class="rp-badge {mode_cls}"><span class="rp-dot" aria-hidden="true"></span>{mode_label}</span>'
        f'<span class="rp-badge mode">{html.escape(kb.default_mode.upper())} · {len(kb.documents)} docs</span>'
        f"</div></div></div>",
        unsafe_allow_html=True,
    )
    tabs = st.tabs(["Assistant", "Retrieval Lab", "Traces", "Evaluation"])
    with tabs[0]:
        assistant_tab(kb, settings)
    with tabs[1]:
        retrieval_tab(kb)
    with tabs[2]:
        traces_tab(settings)
    with tabs[3]:
        evaluation_tab()


main()
