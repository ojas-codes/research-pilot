"""ResearchPilot command-line interface (``rp --help``)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from .agent import (
    Completed,
    Conversation,
    DemoResearchAgent,
    ResearchAgent,
    TextDelta,
    ToolCall,
    ToolResult,
    TraceStore,
)
from .config import Settings, get_settings
from .logging_setup import setup_logging
from .retrieval import KnowledgeBase, build_knowledge_base

app = typer.Typer(add_completion=False, help="Agentic RAG over your documents.", no_args_is_help=True)
eval_app = typer.Typer(help="Run evaluations.", no_args_is_help=True)
app.add_typer(eval_app, name="eval")
console = Console()
err = Console(stderr=True)

DocsOpt = Annotated[Optional[Path], typer.Option("--docs", help="Corpus directory.")]  # noqa: UP045
ModeOpt = Annotated[Optional[str], typer.Option("--mode", help="bm25 | dense | hybrid | rerank")]  # noqa: UP045
DemoOpt = Annotated[bool, typer.Option("--demo", help="Run offline extractive demo mode (no API key).")]


def _kb(settings: Settings, docs: Path | None, mode: str | None) -> KnowledgeBase:
    with err.status("Indexing documents..."):
        kb = build_knowledge_base(settings, docs_dir=docs, mode=mode)  # type: ignore[arg-type]
    for w in kb.warnings:
        err.print(f"[yellow]warning:[/] {w}")
    return kb


def _agent(settings: Settings, kb: KnowledgeBase, demo: bool = False) -> ResearchAgent | DemoResearchAgent:
    store = TraceStore(settings.trace_dir)
    if demo or settings.demo_mode:
        return DemoResearchAgent(kb, settings, trace_store=store)
    return ResearchAgent(kb, settings, trace_store=store)


@app.callback()
def main(log_level: Annotated[str, typer.Option(help="Logging level.")] = "WARNING") -> None:
    setup_logging(log_level)


@app.command()
def index(docs: DocsOpt = None, mode: ModeOpt = None) -> None:
    """Build the index and show corpus statistics."""
    kb = _kb(get_settings(), docs, mode)
    table = Table("Document", "Title", "Chunks", title=f"{len(kb.documents)} documents, {len(kb.chunks)} chunks")
    stats = kb.document_stats()
    for d in kb.documents:
        table.add_row(d.doc_id, d.title, str(stats.get(d.doc_id, 0)))
    console.print(table)
    console.print(f"Retrieval modes available: {', '.join(kb.available_modes)} (default: {kb.default_mode})")


@app.command()
def search(query: str, docs: DocsOpt = None, mode: ModeOpt = None, k: Annotated[int, typer.Option("-k")] = 5) -> None:
    """Run retrieval only (no LLM) and show ranked passages."""
    kb = _kb(get_settings(), docs, mode)
    table = Table("#", "Score", "Source", "Chunk", "Passage", show_lines=True)
    for i, r in enumerate(kb.search(query, k=k, mode=mode), start=1):
        table.add_row(str(i), f"{r.score:.3f}", r.chunk.citation_label, r.chunk.chunk_id, r.chunk.text[:220] + "...")
    console.print(table)


def _run_turn(agent: ResearchAgent | DemoResearchAgent, question: str, conversation: Conversation) -> None:
    buffer = ""
    for event in agent.run(question, conversation):
        if isinstance(event, TextDelta):
            buffer += event.text
        elif isinstance(event, ToolCall):
            buffer = ""  # text before a tool call is a preamble, not the answer
            args = ", ".join(f"{k}={v!r}" for k, v in event.input.items())
            err.print(f"  [cyan]→ {event.name}[/]({args})")
        elif isinstance(event, ToolResult):
            mark = "[red]error[/]" if event.is_error else f"{len(event.chunk_ids)} passages"
            err.print(f"    [dim]{mark}, {event.duration_ms:.0f} ms[/]")
        elif isinstance(event, Completed):
            r = event.result
            console.print()
            console.print(Markdown(r.answer))
            cost = f"${r.cost_usd:.4f}" if r.cost_usd is not None else "n/a"
            err.print(
                f"\n[dim]{r.status} · {len(r.steps)} tool calls · {r.model_calls} model calls · "
                f"{r.usage.total_tokens:,} tokens · {cost} · {r.latency_s:.1f}s · trace {r.trace_id}[/]"
            )
            if r.invalid_citations:
                err.print(f"[yellow]Unverified citations: {', '.join(r.invalid_citations)}[/]")


@app.command()
def ask(question: str, docs: DocsOpt = None, mode: ModeOpt = None, demo: DemoOpt = False) -> None:
    """Ask one question."""
    settings = get_settings()
    _run_turn(_agent(settings, _kb(settings, docs, mode), demo=demo), question, Conversation())


@app.command()
def chat(docs: DocsOpt = None, mode: ModeOpt = None, demo: DemoOpt = False) -> None:
    """Multi-turn chat. Follow-up questions keep the conversation context."""
    settings = get_settings()
    agent = _agent(settings, _kb(settings, docs, mode), demo=demo)
    conversation = Conversation()
    suffix = " [dim](demo mode)[/]" if (demo or settings.demo_mode) else ""
    console.print(f"[bold]ResearchPilot[/]{suffix} · type a question, or press Enter on an empty line to quit.")
    while True:
        question = console.input("\n[bold green]you ›[/] ").strip()
        if not question:
            break
        _run_turn(agent, question, conversation)


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind host.")] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="Bind port.")] = 8000,
    docs: DocsOpt = None,
    mode: ModeOpt = None,
    demo: DemoOpt = False,
) -> None:
    """Start the FastAPI REST and SSE streaming server."""
    try:
        import uvicorn

        from .api import create_app
    except ImportError as exc:
        err.print("[red]FastAPI extra not installed.[/] Run: pip install 'research-pilot[api]'")
        raise typer.Exit(code=1) from exc

    settings = get_settings()
    updates: dict[str, object] = {}
    if docs is not None:
        updates["docs_dir"] = docs
    if mode is not None:
        updates["retrieval_mode"] = mode
    if demo:
        updates["demo_mode"] = True
    if updates:
        settings = settings.model_copy(update=updates)

    api_app = create_app(settings=settings)
    console.print(f"[bold]ResearchPilot API[/] listening on http://{host}:{port} (docs: /docs)")
    uvicorn.run(api_app, host=host, port=port)


@app.command()
def traces(limit: Annotated[int, typer.Option("-n")] = 15) -> None:
    """List recent agent runs."""
    rows = TraceStore(get_settings().trace_dir).load(limit)
    table = Table("Trace", "Started", "Status", "Tools", "Tokens", "Cost", "Latency", "Question")
    for t in rows:
        tools = sum(1 for s in t["spans"] if s["kind"] == "tool")
        cost = f"${t['cost_usd']:.4f}" if t.get("cost_usd") is not None else "n/a"
        table.add_row(
            t["trace_id"],
            t["started_at"],
            t["status"],
            str(tools),
            f"{t['usage']['total_tokens']:,}",
            cost,
            f"{t['latency_s']:.1f}s",
            t["question"][:60],
        )
    console.print(table)


DatasetOpt = Annotated[Path, typer.Option("--dataset")]
ReportsOpt = Annotated[Path, typer.Option("--out", help="Report directory.")]


@eval_app.command("retrieval")
def eval_retrieval(
    dataset: DatasetOpt = Path("eval/datasets/nimbus_qa.jsonl"),
    docs: DocsOpt = None,
    mode: ModeOpt = None,
    k: Annotated[int, typer.Option("-k")] = 5,
    rerank: Annotated[bool, typer.Option(help="Include second-stage reranking in the benchmark.")] = False,
    min_hit: Annotated[float, typer.Option(help="Fail if default mode hit@k drops below threshold.")] = 0.0,
    min_recall: Annotated[float, typer.Option(help="Fail if default mode recall@k drops below threshold.")] = 0.0,
    min_mrr: Annotated[float, typer.Option(help="Fail if default mode MRR drops below threshold.")] = 0.0,
    out: ReportsOpt = Path("reports"),
) -> None:
    """Compare retrieval modes on the dataset (offline, no API calls). Hybrid mode evaluates all modes."""
    from .evaluation import evaluate_retrieval, load_dataset, write_report

    settings = get_settings()
    if rerank:
        settings = settings.model_copy(update={"rerank_enabled": True})
    kb = _kb(settings, docs, mode)
    result = evaluate_retrieval(kb, load_dataset(dataset), k=k)
    table = Table("Mode", *next(iter(result["summary"].values())).keys(), title=f"Retrieval ({result['questions']} q)")
    for m_name, m in result["summary"].items():
        table.add_row(
            m_name,
            *(f"{v:.1f}" if k_name.endswith("_ms") else f"{v:.3f}" for k_name, v in m.items()),
        )
    console.print(table)
    path = write_report("retrieval", result, out, {"dataset": dataset.as_posix(), "chunk_size": settings.chunk_size})
    console.print(f"Report written to {path}")

    target_metrics = result["summary"].get(kb.default_mode, next(iter(result["summary"].values())))
    failures = []
    if min_hit > 0 and target_metrics[f"hit@{k}"] < min_hit:
        failures.append(f"hit@{k}={target_metrics[f'hit@{k}']:.3f} < {min_hit:.3f}")
    if min_recall > 0 and target_metrics[f"recall@{k}"] < min_recall:
        failures.append(f"recall@{k}={target_metrics[f'recall@{k}']:.3f} < {min_recall:.3f}")
    if min_mrr > 0 and target_metrics["mrr"] < min_mrr:
        failures.append(f"mrr={target_metrics['mrr']:.3f} < {min_mrr:.3f}")
    if failures:
        err.print(f"[red]Retrieval regression gate failed ({kb.default_mode}):[/] " + ", ".join(failures))
        raise typer.Exit(code=1)


@eval_app.command("agent")
def eval_agent(
    dataset: DatasetOpt = Path("eval/datasets/nimbus_qa.jsonl"),
    docs: DocsOpt = None,
    mode: ModeOpt = None,
    limit: Annotated[int, typer.Option(help="Only the first N cases (0 = all).")] = 0,
    category: Annotated[Optional[str], typer.Option(help="Only this category.")] = None,  # noqa: UP045
    judge: Annotated[bool, typer.Option(help="Grade with an LLM judge (else keyword match).")] = True,
    workers: Annotated[int, typer.Option(help="Concurrent evaluation workers.")] = 1,
    out: ReportsOpt = Path("reports"),
) -> None:
    """End-to-end agent evaluation (calls the Claude API)."""
    from .evaluation import LLMJudge, evaluate_agent, load_dataset, write_report

    settings = get_settings()
    kb = _kb(settings, docs, mode)
    cases = load_dataset(dataset)
    if category:
        cases = [c for c in cases if c.category == category]
    if limit:
        cases = cases[:limit]
    if not cases:
        err.print(f"[red]No evaluation cases matched[/] (category={category!r}, limit={limit}).")
        raise typer.Exit(code=1)

    def progress(r: object) -> None:
        mark = {"correct": "[green]✓[/]", "partially_correct": "[yellow]~[/]"}.get(r.grade, "[red]✗[/]")  # type: ignore[attr-defined]
        console.print(f"{mark} {r.id:<9} {r.question[:70]}  [dim]{r.tool_calls} tools, {r.latency_s:.1f}s[/]")  # type: ignore[attr-defined]

    result = evaluate_agent(
        lambda: ResearchAgent(kb, settings, trace_store=TraceStore(settings.trace_dir)),
        cases,
        LLMJudge(settings.judge_model) if judge else None,
        progress,
        workers=workers,
    )
    overall = result["summary"]["overall"]
    table = Table("Segment", "n", "Accuracy", "Strict", "Recall", "Citations", "Tools", "p50 s", "Cost $")
    for seg, m in {"overall": overall, **result["summary"]["by_category"]}.items():
        table.add_row(
            seg,
            str(m["n"]),
            f"{m['accuracy']:.2f}",
            f"{m['strict_accuracy']:.2f}",
            f"{m['retrieval_recall']:.2f}",
            f"{m['citation_rate']:.2f}",
            f"{m['avg_tool_calls']:.1f}",
            f"{m['latency_p50_s']:.1f}",
            f"{m['total_cost_usd']:.3f}",
        )
    console.print(table)
    meta = {
        "dataset": str(dataset),
        "model": settings.model,
        "effort": settings.effort,
        "retrieval_mode": kb.default_mode,
        "judge": settings.judge_model if judge else "keyword",
    }
    console.print(f"Report written to {write_report('agent', result, out, meta)}")


if __name__ == "__main__":
    app()
