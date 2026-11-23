import anthropic
import httpx2
import pytest
from tests.conftest import FakeClaude, response, text_block, tool_block

from research_pilot.agent import (
    Completed,
    Conversation,
    ResearchAgent,
    TextDelta,
    ToolCall,
    ToolResult,
    TraceStore,
)


def make_agent(kb, settings, script, store=None):
    client = FakeClaude(script)
    return ResearchAgent(kb, settings, client=client, trace_store=store), client


def test_tool_loop_with_parallel_calls_and_valid_citation(kb, settings, tmp_path):
    cid = kb.search("Pro plan 420", k=1)[0].chunk.chunk_id
    agent, client = make_agent(
        kb,
        settings,
        [
            response(
                [
                    text_block("Let me check."),
                    tool_block("t1", "search_knowledge_base", {"query": "Pro plan 420"}),
                    tool_block("t2", "calculator", {"expression": "8*420*12"}),
                ],
                "tool_use",
            ),
            response([text_block(f"It costs 40,320 dollars [{cid}] [made/up.md#9].")], "end_turn"),
        ],
        store=TraceStore(tmp_path),
    )

    events = list(agent.run("Pro cost for 8 robots per year?"))
    kinds = [type(e) for e in events]
    assert kinds.count(ToolCall) == 2 and kinds.count(ToolResult) == 2 and kinds[-1] is Completed
    assert any(isinstance(e, TextDelta) for e in events)

    r = events[-1].result
    assert r.status == "completed" and r.model_calls == 2
    assert r.citations == [cid] and r.invalid_citations == ["made/up.md#9"]
    assert r.usage.input_tokens == 2000 and r.cost_usd and r.cost_usd > 0

    # Both tool results return in one user message, matched by id.
    last = client.calls[1]["messages"][-1]
    assert [b["tool_use_id"] for b in last["content"]] == ["t1", "t2"]
    # Request carries the production settings.
    call = client.calls[0]
    assert call["thinking"] == {"type": "adaptive"} and call["fallbacks"] == "default"
    assert all(t["eager_input_streaming"] for t in call["tools"])

    saved = TraceStore(tmp_path).load()
    assert saved[0]["trace_id"] == r.trace_id and saved[0]["status"] == "completed"


def test_invalid_tool_input_is_reported_not_executed(kb, settings):
    agent, client = make_agent(
        kb,
        settings,
        [
            response([tool_block("t1", "search_knowledge_base", {"top_k": 3})], "tool_use"),
            response([text_block("Sorry.")], "end_turn"),
        ],
    )
    r = agent.ask("q")
    assert r.steps[0].is_error and "Invalid input" in r.steps[0].output
    assert client.calls[1]["messages"][-1]["content"][0]["is_error"] is True


def test_step_budget_forces_final_answer(kb, settings):
    loop = response([tool_block("t", "list_documents", {})], "tool_use")
    agent, client = make_agent(kb, settings, [loop, loop, loop, response([text_block("Best effort.")], "end_turn")])
    r = agent.ask("q")
    assert r.status == "step_limit" and r.answer == "Best effort."
    assert client.calls[-1]["tool_choice"] == {"type": "none"}
    assert "tool_choice" not in client.calls[0]


def test_refusal_rolls_back_conversation(kb, settings):
    agent, _ = make_agent(kb, settings, [response([], "refusal")])
    conv = Conversation()
    r = agent.ask("bad", conv)
    assert r.status == "refused" and conv.messages == []


def test_truncated_tool_call_is_not_executed(kb, settings):
    agent, _ = make_agent(kb, settings, [response([tool_block("t", "calculator", {"expression": "1+"})], "max_tokens")])
    r = agent.ask("q")
    assert r.status == "truncated" and r.steps == []


def test_multi_turn_conversation_keeps_history(kb, settings):
    agent, client = make_agent(
        kb,
        settings,
        [
            response([text_block("First answer.")], "end_turn"),
            response([text_block("Follow-up answer.")], "end_turn"),
        ],
    )
    conv = Conversation()
    agent.ask("What is the C3?", conv)
    agent.ask("And its battery?", conv)
    sent = client.calls[1]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert len(conv.messages) == 4


def test_unparseable_tool_json_is_retried(kb, settings):
    agent, client = make_agent(kb, settings, [ValueError("bad json"), response([text_block("ok")], "end_turn")])
    assert agent.ask("q").answer == "ok" and len(client.calls) == 2


def test_api_error_rolls_back_and_raises(kb, settings):
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    err = anthropic.APIConnectionError(request=req)
    agent, _ = make_agent(kb, settings, [err])
    conv = Conversation()
    with pytest.raises(anthropic.APIConnectionError):
        agent.ask("q", conv)
    assert conv.messages == []
