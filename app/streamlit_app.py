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

st.set_page_config(page_title="ResearchPilot", layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
:root { --rp-accent:#3b5bdb; --rp-muted:#6b7280; --rp-border:#e5e7eb; --rp-soft:#f8f9fb; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility:hidden; height:0; }
.block-container { padding-top:2.2rem; max-width:1180px; }
h1, h2, h3 { letter-spacing:-0.01em; }
.rp-brand { font-weight:700; font-size:1.15rem; letter-spacing:-0.01em; }
.rp-brand span { color:var(--rp-accent); }
.rp-sub { color:var(--rp-muted); font-size:0.85rem; margin-top:-0.2rem; }
.rp-header h1 { font-size:1.6rem; margin-bottom:0.1rem; }
.rp-header p { color:var(--rp-muted); margin-top:0; }
.rp-stat { border:1px solid var(--rp-border); border-radius:10px; padding:10px 12px; background:#fff; }
.rp-stat .v { font-weight:650; font-size:1.05rem; }
.rp-stat .l { color:var(--rp-muted); font-size:0.75rem; text-transform:uppercase; letter-spacing:0.04em; }
.rp-source { border:1px solid var(--rp-border); border-radius:10px; padding:10px 14px; margin:6px 0;
             background:var(--rp-soft); font-size:0.88rem; }
.rp-source .hdr { display:flex; gap:8px; align-items:baseline; margin-bottom:4px; }
.rp-source .n { background:var(--rp-accent); color:#fff; border-radius:6px; padding:0 7px;
                font-size:0.75rem; font-weight:600; }
.rp-source .t { font-weight:600; }
.rp-source .id { color:var(--rp-muted); font-family:ui-monospace,monospace; font-size:0.75rem; margin-left:auto; }
.rp-source .x { color:#374151; line-height:1.45; }
.rp-cite { background:#e7ecff; color:var(--rp-accent); border-radius:5px; padding:0 5px;
           font-size:0.78em; font-weight:600; }
.rp-meta { color:var(--rp-muted); font-size:0.78rem; margin-top:6px; }
.rp-step { font-family:ui-monospace,monospace; font-size:0.8rem; padding:3px 0; color:#374151; }
.rp-step .ok { color:#2b8a3e; } .rp-step .err { color:#c92a2a; }
.rp-pill { display:inline-block; border:1px solid var(--rp-border); border-radius:999px; padding:1px 9px;
           font-size:0.75rem; color:#374151; margin-right:6px; background:#fff; }
.rp-warn { border-left:3px solid #f59f00; background:#fff9db; padding:8px 12px; border-radius:6px;
           font-size:0.85rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

EXAMPLES = [
    "What caused the Lakeside General outage, and what changed afterwards?",
    "What do 30 Courier C3 robots cost in 2026 after the volume discount?",
    "How can a customer tell if a robot is affected by the battery recall?",
    "How long are delivery logs kept, and can that be extended?",
]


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


def stat(label: str, value: str) -> str:
    return f'<div class="rp-stat"><div class="v">{value}</div><div class="l">{label}</div></div>'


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
        snippet = html.escape(chunk.text[:320]) + ("..." if len(chunk.text) > 320 else "")
        st.markdown(
            f'<div class="rp-source"><div class="hdr"><span class="n">{i}</span>'
            f'<span class="t">{html.escape(chunk.citation_label)}</span>'
            f'<span class="id">{html.escape(cid)}</span></div><div class="x">{snippet}</div></div>',
            unsafe_allow_html=True,
        )


def render_meta(r: AgentResult) -> None:
    cost = f"${r.cost_usd:.4f}" if r.cost_usd is not None else "n/a"
    parts = [
        r.status.replace("_", " "),
        f"{len(r.steps)} tool calls",
        f"{r.model_calls} model calls",
        f"{r.usage.total_tokens:,} tokens",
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
    return f'<div class="rp-step"><span class="{cls}">{mark}</span> <b>{name}</b>({a}) · {detail}</div>'


def render_turn(kb: KnowledgeBase, question: str, r: AgentResult) -> None:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        st.markdown(number_citations(r.answer, r.citations), unsafe_allow_html=True)
        if r.citations:
            with st.expander(f"Sources ({len(r.citations)})", expanded=False):
                render_sources(kb, r.citations)
        if r.steps:
            with st.expander(f"Agent steps ({len(r.steps)})", expanded=False):
                for s in r.steps:
                    detail = "error" if s.is_error else f"{s.duration_ms:.0f} ms"
                    st.markdown(step_line(s.name, s.input, not s.is_error, detail), unsafe_allow_html=True)
        render_meta(r)


# ------------------------------------------------------------------ sidebar


def sidebar(settings: Settings) -> tuple[KnowledgeBase, Settings]:
    with st.sidebar:
        st.markdown(
            f'<div class="rp-brand">Research<span>Pilot</span></div>'
            f'<div class="rp-sub">Agentic RAG · v{__version__}</div>',
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown("**Knowledge base**")
        uploads = st.file_uploader(
            "Add documents",
            type=["md", "txt", "pdf"],
            accept_multiple_files=True,
            help="Uploaded files replace the sample corpus for this session.",
        )
        retrieval_options = ["hybrid", "rerank", "bm25", "dense"]
        default_idx = (
            retrieval_options.index(settings.retrieval_mode) if settings.retrieval_mode in retrieval_options else 0
        )
        mode = st.selectbox(
            "Retrieval",
            retrieval_options,
            index=default_idx,
            help="Hybrid fuses BM25 + embeddings (RRF); Rerank adds second-stage cross-reranking.",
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
        c1.markdown(stat("documents", str(len(kb.documents))), unsafe_allow_html=True)
        c2.markdown(stat("chunks", str(len(kb.chunks))), unsafe_allow_html=True)
        for w in kb.warnings:
            st.markdown(f'<div class="rp-warn">{html.escape(w.split(". ")[0])}.</div>', unsafe_allow_html=True)
        with st.expander("Documents"):
            for doc_id, n in kb.document_stats().items():
                st.markdown(f"<span class='rp-pill'>{n}</span>{html.escape(doc_id)}", unsafe_allow_html=True)

        st.divider()
        st.markdown("**Agent**")
        demo_default = settings.demo_mode or not api_configured()
        demo_mode = st.toggle(
            "Offline Demo Mode",
            value=demo_default,
            help="Runs real retrieval + calculator tools with extractive citations and zero API calls.",
        )
        effort = st.select_slider("Reasoning effort", ["low", "medium", "high", "xhigh", "max"], value=settings.effort)
        max_steps = st.slider("Max model calls", 2, 15, settings.max_steps)
        if st.button("New conversation", use_container_width=True):
            st.session_state.conversation = Conversation()
            st.session_state.turns = []
            st.rerun()
        st.caption(f"Model: `{'demo-extractive' if demo_mode else settings.model}`")
    return kb, settings.model_copy(update={"effort": effort, "max_steps": max_steps, "demo_mode": demo_mode})


# ------------------------------------------------------------------ tabs


def assistant_tab(kb: KnowledgeBase, settings: Settings) -> None:
    if settings.demo_mode:
        st.markdown(
            '<div class="rp-warn"><b>Offline Demo Mode active.</b> Answers use real hybrid retrieval, '
            "the calculator tool, and verified citations with no API calls. Set <code>ANTHROPIC_API_KEY</code> "
            "and disable Demo Mode in the sidebar for full Claude synthesis.</div>",
            unsafe_allow_html=True,
        )
    elif not api_configured():
        st.markdown(
            '<div class="rp-warn">No API key found. Enable <b>Offline Demo Mode</b> in the sidebar or set '
            "<code>ANTHROPIC_API_KEY</code> and restart to chat.</div>",
            unsafe_allow_html=True,
        )

    for turn in st.session_state.turns:
        render_turn(kb, turn["question"], turn["result"])

    pending = None
    if not st.session_state.turns:
        st.markdown("##### Try a question")
        cols = st.columns(2)
        for i, q in enumerate(EXAMPLES):
            if cols[i % 2].button(q, key=f"ex{i}", use_container_width=True):
                pending = q

    question = st.chat_input("Ask a question about your documents") or pending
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
        status = st.status("Researching...", expanded=True)
        answer_box = st.empty()
        buffer, result = "", None
        call_inputs: dict[str, dict[str, Any]] = {}
        try:
            for ev in agent.run(question, st.session_state.conversation):
                if isinstance(ev, TextDelta):
                    buffer += ev.text
                    answer_box.markdown(buffer + " ▌")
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
        status.update(label=f"Researched with {len(result.steps)} tool calls", state="complete", expanded=False)
        answer_box.empty()
    st.session_state.turns.append({"question": question, "result": result})
    st.rerun()


def retrieval_tab(kb: KnowledgeBase) -> None:
    st.markdown("Compare retrieval strategies on any query. No API calls are made here.")
    c1, c2 = st.columns([4, 1])
    query = c1.text_input("Query", value="firmware update elevator failure", label_visibility="collapsed")
    k = c2.number_input("Top k", 1, 10, 5, label_visibility="collapsed")
    if not query:
        return
    modes = kb.available_modes
    cols = st.columns(len(modes))
    for col, mode in zip(cols, modes, strict=True):
        with col:
            st.markdown(f"**{mode.upper()}**")
            for i, r in enumerate(kb.search(query, k=int(k), mode=mode), start=1):
                ranks = " · ".join(f"{n} #{rk}" for n, rk in r.ranks.items())
                st.markdown(
                    f'<div class="rp-source"><div class="hdr"><span class="n">{i}</span>'
                    f'<span class="t">{html.escape(r.chunk.citation_label)}</span></div>'
                    f'<div class="x">{html.escape(r.chunk.text[:200])}...</div>'
                    f'<div class="rp-meta">score {r.score:.3f} · {ranks} · {html.escape(r.chunk.chunk_id)}</div></div>',
                    unsafe_allow_html=True,
                )


def traces_tab(settings: Settings) -> None:
    rows = TraceStore(settings.trace_dir).load(200)
    if not rows:
        st.info("No traces yet. Every question you ask is recorded here with its spans, tokens and cost.")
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
    c[0].markdown(stat("runs", str(len(df))), unsafe_allow_html=True)
    c[1].markdown(stat("median latency", f"{df['latency s'].median():.1f}s"), unsafe_allow_html=True)
    c[2].markdown(stat("avg tool calls", f"{df['tool calls'].mean():.1f}"), unsafe_allow_html=True)
    c[3].markdown(stat("total cost", f"${df['cost $'].sum():.3f}"), unsafe_allow_html=True)
    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True,
        column_config={"cost $": st.column_config.NumberColumn(format="$%.4f")},
    )
    chosen = st.selectbox("Inspect trace", df["trace"])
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
    st.dataframe(spans, hide_index=True, use_container_width=True)
    with st.expander("Answer"):
        st.markdown(trace["answer"])


def evaluation_tab() -> None:
    reports = Path("reports")
    shown = False
    for name, title in [("agent", "End-to-end agent"), ("retrieval", "Retrieval")]:
        path = reports / f"{name}.json"
        if not path.exists():
            continue
        shown = True
        data = json.loads(path.read_text())
        st.markdown(f"#### {title}")
        meta = data.get("metadata", {})
        st.caption(" · ".join(f"{k}: {v}" for k, v in meta.items()))
        s = data["summary"]
        table = {"overall": s["overall"], **s["by_category"]} if "overall" in s else s
        df = pd.DataFrame(table).T.round(3)
        st.dataframe(df, use_container_width=True)
        if "overall" in s and "accuracy" in df.columns:
            st.bar_chart(df[["accuracy", "strict_accuracy"]])
        elif "overall" not in s and len(df) > 1:
            st.bar_chart(df)
    if not shown:
        st.info("No reports yet. Run `rp eval retrieval` (offline) or `rp eval agent`.")
    else:
        st.caption("Regenerate with `rp eval retrieval` and `rp eval agent`.")


# ------------------------------------------------------------------ main


def main() -> None:
    init_state()
    kb, settings = sidebar(get_settings())
    st.markdown(
        '<div class="rp-header"><h1>Research assistant</h1>'
        "<p>Answers questions from your documents with multi-step search and verifiable citations.</p></div>",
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
