"""Tests for the Typer CLI (`rp`)."""

from __future__ import annotations

from rich.console import Console
from typer.testing import CliRunner

from research_pilot import cli
from research_pilot.retrieval import RerankerUnavailable, index

runner = CliRunner()


def _wide_consoles(monkeypatch):
    monkeypatch.setattr(cli, "console", Console(width=200, force_terminal=False))
    monkeypatch.setattr(cli, "err", Console(stderr=True, width=200, force_terminal=False))


def test_cli_index_and_search(tmp_path, monkeypatch):
    _wide_consoles(monkeypatch)
    monkeypatch.setenv("RP_RETRIEVAL_MODE", "bm25")
    monkeypatch.setenv("RP_TRACE_DIR", str(tmp_path / "traces"))
    cli.get_settings.cache_clear()

    res = runner.invoke(cli.app, ["index", "--mode", "bm25"])
    assert res.exit_code == 0
    assert "12 documents" in res.output

    s = runner.invoke(cli.app, ["search", "B-2207", "--mode", "bm25", "-k", "3"])
    assert s.exit_code == 0
    assert "battery_recall" in s.output


def test_cli_ask_demo_and_traces(tmp_path, monkeypatch):
    _wide_consoles(monkeypatch)
    monkeypatch.setenv("RP_RETRIEVAL_MODE", "bm25")
    monkeypatch.setenv("RP_TRACE_DIR", str(tmp_path / "traces"))
    cli.get_settings.cache_clear()

    res = runner.invoke(cli.app, ["ask", "How long does a Courier C3 run?", "--mode", "bm25", "--demo"])
    assert res.exit_code == 0
    assert "Offline Demo Mode" in res.output

    tr = runner.invoke(cli.app, ["traces", "-n", "5"])
    assert tr.exit_code == 0
    assert "completed" in tr.output


def test_cli_eval_retrieval_and_regression_gate(tmp_path, monkeypatch):
    _wide_consoles(monkeypatch)
    monkeypatch.setenv("RP_RETRIEVAL_MODE", "bm25")
    cli.get_settings.cache_clear()

    def no_onnx(*a, **k):
        raise RerankerUnavailable("offline test")

    monkeypatch.setattr(index, "FastEmbedReranker", no_onnx)

    ok = runner.invoke(
        cli.app,
        [
            "eval",
            "retrieval",
            "--mode",
            "bm25",
            "--rerank",
            "--min-hit",
            "0.9",
            "--min-recall",
            "0.85",
            "--out",
            str(tmp_path),
        ],
    )
    assert ok.exit_code == 0
    assert (tmp_path / "retrieval.md").exists()
    assert "| rerank |" in (tmp_path / "retrieval.md").read_text()

    fail = runner.invoke(
        cli.app,
        ["eval", "retrieval", "--mode", "bm25", "--min-mrr", "1.01", "--out", str(tmp_path)],
    )
    assert fail.exit_code == 1
