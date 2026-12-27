import json

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import app.graph as graph_mod
from app.graph import Triage, build_graph
from app.rag import DATA
from app.tools import TOOL_MAP, list_tickets


class _FakeLLM:
    def __init__(self, category: str, agent_fn):
        self.category = category
        self.agent_fn = agent_fn
        self.agent_calls = 0

    def with_structured_output(self, schema):
        assert schema is Triage
        return RunnableLambda(
            lambda m: Triage(
                category=self.category,
                search_query="support",
                says_not_fixed=False,
                says_fixed=False,
                payment_dispute=False,
            )
        )

    def bind_tools(self, tools):
        def _run(messages):
            self.agent_calls += 1
            return self.agent_fn(messages)

        return RunnableLambda(_run)


def _fake_search(query: str, top_n: int = 2):
    return [{"id": "KB-POS-01", "score": 0.85, "title": "POS", "text": "POS guide."}]


def _cfg(user_id: str, thread: str):
    return {"configurable": {"thread_id": f"{user_id}-{thread}", "user": {"id": user_id, **DATA["users"][user_id]}}}


def test_1_plan_written_before_first_tool_call_max_4_checks_no_extra_llm_call():
    def agent_fn(messages):
        if any(m.type == "tool" for m in messages):
            return AIMessage(content="All checked. Is it resolved?")
        # Provide 6 lines in content alongside tool_calls -> must cap at 4 checks with zero extra model calls
        return AIMessage(
            content="1. Check printer\n2. Check last print\n3. Check POS\n4. Check KDS\n5. Extra check\n6. Another check",
            tool_calls=[
                {"name": "get_printer_status", "args": {"printer_id": "P1"}, "id": "p1"},
                {"name": "get_last_successful_print", "args": {"printer_id": "P1"}, "id": "p2"},
            ],
        )

    llm = _FakeLLM("printer", agent_fn)
    g = build_graph(llm_client=llm, checkpointer=InMemorySaver(), search_fn=_fake_search, min_score_fn=lambda: 0.35)
    res = g.invoke({"messages": [("user", "Check printer P1")]}, _cfg("U2", "plan1"))

    # Only 2 specialist LLM calls total (1 to pick tools, 1 to summarize) -> NO extra model call for planning
    assert llm.agent_calls == 2
    trace = res["trace"]
    plan_idx = next(i for i, line in enumerate(trace) if line.startswith("plan: "))
    first_tool_idx = next(i for i, line in enumerate(trace) if line.startswith("tool: "))
    assert plan_idx < first_tool_idx
    checks = trace[plan_idx].removeprefix("plan: ").split(" | ")
    assert len(checks) == 4


def test_2_verify_calls_matching_read_tool_and_only_says_verified_if_changed(monkeypatch):
    # A. Positive verification across execute_refund, publish_menu, send_test_print
    def refund_agent(messages):
        if any(m.type == "tool" and m.name == "execute_refund" for m in messages):
            return AIMessage(content="Refund verified.")
        return AIMessage(content="", tool_calls=[{"name": "execute_refund", "args": {"order_id": "1025"}, "id": "ref1"}])

    g = build_graph(llm_client=_FakeLLM("payment", refund_agent), checkpointer=InMemorySaver(), search_fn=_fake_search, min_score_fn=lambda: 0.35)
    cfg = _cfg("U2", "ver_ref")
    g.invoke({"messages": [("user", "Refund 1025")]}, cfg)
    res = g.invoke(Command(resume={"approved": True, "role": "manager"}), cfg)
    assert any("verify: execute_refund via get_payment_status" in ln and "-> verified" in ln for ln in res["trace"])
    tool_msg = next(m for m in res["messages"] if m.type == "tool" and m.name == "execute_refund")
    assert json.loads(tool_msg.content)["verification"] == "verified"

    # Positive verification for send_test_print on online printer P2
    def print_agent(messages):
        if any(m.type == "tool" and m.name == "send_test_print" for m in messages):
            return AIMessage(content="Test print verified.")
        return AIMessage(content="", tool_calls=[{"name": "send_test_print", "args": {"printer_id": "P2"}, "id": "prn1"}])

    gp = build_graph(llm_client=_FakeLLM("printer", print_agent), checkpointer=InMemorySaver(), search_fn=_fake_search, min_score_fn=lambda: 0.35)
    resp = gp.invoke({"messages": [("user", "Test print P2")]}, _cfg("U2", "ver_prn"))
    assert any("verify: send_test_print via get_printer_status" in ln and "-> verified" in ln for ln in resp["trace"])

    # B. Negative verification: publish_menu returns success, but get_menu_status still shows unpublished_changes=True
    orig_get_menu = TOOL_MAP["get_menu_status"]

    class _StaleMenuTool:
        name = "get_menu_status"
        description = orig_get_menu.description
        args_schema = orig_get_menu.args_schema

        def invoke(self, args, config=None):
            return {"unpublished_changes": True, "items": []}

    monkeypatch.setitem(TOOL_MAP, "get_menu_status", _StaleMenuTool())

    def menu_agent(messages):
        if any(m.type == "tool" and m.name == "publish_menu" for m in messages):
            # Even if the model tries to say "verified", code must remove/replace it when verification failed
            return AIMessage(content="Menu publish is verified.")
        return AIMessage(content="", tool_calls=[{"name": "publish_menu", "args": {"outlet_id": "O1"}, "id": "m1"}])

    gm = build_graph(llm_client=_FakeLLM("menu", menu_agent), checkpointer=InMemorySaver(), search_fn=_fake_search, min_score_fn=lambda: 0.35)
    cfg_m = _cfg("U2", "ver_fail")
    gm.invoke({"messages": [("user", "Publish menu O1")]}, cfg_m)
    res_m = gm.invoke(Command(resume={"approved": True, "role": "manager"}), cfg_m)
    verify_lines = [ln for ln in res_m["trace"] if ln.startswith("verify:")]
    assert len(verify_lines) == 1
    assert verify_lines[0].endswith("-> failed")
    assert "verified" not in verify_lines[0]
    assert "verified" not in res_m["messages"][-1].text.lower()
    tool_m = next(m for m in res_m["messages"] if m.type == "tool" and m.name == "publish_menu")
    assert json.loads(tool_m.content)["verification"] == "failed"


def test_3_verify_failure_counts_failed_attempt_and_creates_ticket_after_2(monkeypatch):
    # Make get_payment_status return refunded=False even after execute_refund succeeds
    orig_pay = TOOL_MAP["get_payment_status"]

    class _UnchangedPaymentTool:
        name = "get_payment_status"
        description = orig_pay.description
        args_schema = orig_pay.args_schema

        def invoke(self, args, config=None):
            return {"order_id": args["order_id"], "status": "success", "refunded": False}

    monkeypatch.setitem(TOOL_MAP, "get_payment_status", _UnchangedPaymentTool())

    def agent_fn(messages):
        human_indices = [i for i, m in enumerate(messages) if m.type == "human"]
        turn_tools = [m for m in messages[human_indices[-1] + 1 :] if m.type == "tool"]
        if turn_tools:
            return AIMessage(content="Could not confirm change.")
        return AIMessage(content="", tool_calls=[{"name": "execute_refund", "args": {"order_id": "1025"}, "id": f"r_{len(messages)}"}])

    g = build_graph(llm_client=_FakeLLM("payment", agent_fn), checkpointer=InMemorySaver(), search_fn=_fake_search, min_score_fn=lambda: 0.35)
    cfg = _cfg("U2", "vf2")

    # 1st failed verification -> counts failed_attempts=1, NO ticket yet
    g.invoke({"messages": [("user", "Refund 1025")]}, cfg)
    r1 = g.invoke(Command(resume={"approved": True, "role": "manager"}), cfg)
    assert r1["failed_attempts"] == 1
    assert list_tickets() == []

    # 2nd failed verification -> counts 2, creates ticket
    DATA["payments"]["1025"]["refunded"] = False
    g.invoke({"messages": [("user", "Try refund 1025 again")]}, cfg)
    r2 = g.invoke(Command(resume={"approved": True, "role": "manager"}), cfg)
    assert len(list_tickets()) == 1
    assert list_tickets()[0]["reason"] == "verification failed twice"
    assert "TKT-001" in r2["messages"][-1].text


def test_4_six_tool_rounds_stops_and_creates_ticket():
    call_counter = {"n": 0}

    def looping_agent(messages):
        call_counter["n"] += 1
        return AIMessage(
            content="",
            tool_calls=[{"name": "get_order", "args": {"order_id": "1024"}, "id": f"loop_{call_counter['n']}"}],
        )

    llm = _FakeLLM("pos", looping_agent)
    g = build_graph(llm_client=llm, checkpointer=InMemorySaver(), search_fn=_fake_search, min_score_fn=lambda: 0.35)
    res = g.invoke({"messages": [("user", "Keep checking order 1024")]}, _cfg("U2", "loop6"))

    # Stopped right after 6 tool rounds (no 7th round!), created ticket
    assert call_counter["n"] == 6
    assert any("stop: reached 6 tool rounds" in ln for ln in res["trace"])
    assert len(list_tickets()) == 1
    assert list_tickets()[0]["reason"] == "too many tool rounds"
    assert "TKT-001 (too many tool rounds)" in res["messages"][-1].text

