import json
import socket
import threading
import time
from pathlib import Path

import httpx
import uvicorn
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from streamlit.testing.v1 import AppTest

import app.config as app_config
from app.graph import (
    SPECIALIST_PROMPTS,
    SPECIALIST_TOOLS,
    Triage,
    build_graph,
    trim_messages_at_user_boundary,
)
from app.main import create_app
from app.rag import DATA
from app.tools import list_tickets


class _RecordingLLM:
    def __init__(self, category: str, reply_text: str = "Checked.", tool_calls=None, usage=None):
        self.category = category
        self.reply_text = reply_text
        self.tool_calls = tool_calls or []
        self.usage = usage
        self.bound_tool_names = []
        self.system_prompts = []
        self.seen_message_counts = []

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
        self.bound_tool_names.append([t.name for t in tools])

        def _invoke(messages):
            self.system_prompts.append(messages[0].content)
            self.seen_message_counts.append(len(messages) - 1)
            assert messages[1].type == "human"  # Trimmed history must always start on a user message
            if self.tool_calls and not any(m.type == "tool" for m in messages):
                return AIMessage(content="", tool_calls=self.tool_calls, usage_metadata=self.usage)
            return AIMessage(content=self.reply_text, usage_metadata=self.usage)

        return RunnableLambda(_invoke)


def _fake_search(query: str, top_n: int = 2):
    return [{"id": "KB-POS-01", "score": 0.85, "title": "POS", "text": "POS guide."}]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_supervisor_routes_to_correct_specialist_with_scoped_tools():
    expectations = [
        ("printer", "devices", {"get_printer_status", "send_test_print"}, {"execute_refund", "publish_menu"}),
        ("menu", "ordering", {"get_menu_status", "publish_menu"}, {"execute_refund", "send_test_print"}),
        ("payment", "payments", {"get_payment_status", "execute_refund"}, {"publish_menu", "send_test_print"}),
        ("setup", "account", {"get_restaurant", "get_outlet"}, {"execute_refund", "get_printer_status", "publish_menu"}),
    ]
    for category, expected_spec, must_have, must_not_have in expectations:
        llm = _RecordingLLM(category=category)
        g = build_graph(
            llm_client=llm,
            checkpointer=InMemorySaver(),
            search_fn=_fake_search,
            min_score_fn=lambda: 0.35,
        )
        cfg = {"configurable": {"thread_id": f"U2-{category}", "user": {"id": "U2", **DATA["users"]["U2"]}}}
        res = g.invoke({"messages": [("user", "Help with this")]}, cfg)
        assert res["specialist"] == expected_spec
        seen_tools = set(llm.bound_tool_names[-1])
        assert must_have <= seen_tools
        assert not (must_not_have & seen_tools)
        assert len(SPECIALIST_PROMPTS[expected_spec]) < 350


def test_specialist_still_enforces_permission_checks():
    # Staff U1 routed to payments specialist -> execute_refund still denied + escalated
    llm_u1 = _RecordingLLM(
        category="payment",
        tool_calls=[{"name": "execute_refund", "args": {"order_id": "1026"}, "id": "p_u1"}],
    )
    g1 = build_graph(llm_client=llm_u1, checkpointer=InMemorySaver(), search_fn=_fake_search, min_score_fn=lambda: 0.35)
    res1 = g1.invoke(
        {"messages": [("user", "Refund order 1026")]},
        {"configurable": {"thread_id": "U1-spec", "user": {"id": "U1", **DATA["users"]["U1"]}}},
    )
    assert res1["specialist"] == "payments"
    assert len(list_tickets()) == 1
    assert list_tickets()[0]["reason"] == "refund needs approval"

    # U2 routed to ordering specialist -> publish_menu pauses on confirm interrupt, then resumes on approve
    llm_u2 = _RecordingLLM(
        category="menu",
        reply_text="Menu published and verified.",
        tool_calls=[{"name": "publish_menu", "args": {"outlet_id": "O1"}, "id": "o_u2"}],
    )
    g2 = build_graph(llm_client=llm_u2, checkpointer=InMemorySaver(), search_fn=_fake_search, min_score_fn=lambda: 0.35)
    cfg2 = {"configurable": {"thread_id": "U2-spec", "user": {"id": "U2", **DATA["users"]["U2"]}}}
    res2 = g2.invoke({"messages": [("user", "Publish menu for O1")]}, cfg2)
    assert "__interrupt__" in res2
    assert res2["__interrupt__"][0].value["tool"] == "publish_menu"

    res2_done = g2.invoke(Command(resume={"approved": True, "role": "manager"}), cfg2)
    assert "__interrupt__" not in res2_done
    assert res2_done["specialist"] == "ordering"
    assert DATA["menus"]["O1"]["unpublished_changes"] is False

    # U2 routed to devices specialist for O2 POS outage -> urgent escalation rule still fires
    llm_pos = _RecordingLLM(
        category="pos",
        reply_text="All Vesu POS terminals are offline.",
        tool_calls=[{"name": "get_pos_status", "args": {"outlet_id": "O2"}, "id": "d_u2"}],
    )
    g3 = build_graph(llm_client=llm_pos, checkpointer=InMemorySaver(), search_fn=_fake_search, min_score_fn=lambda: 0.35)
    res3 = g3.invoke(
        {"messages": [("user", "All POS offline at Vesu")]},
        {"configurable": {"thread_id": "U2-pos-spec", "user": {"id": "U2", **DATA["users"]["U2"]}}},
    )
    assert res3["specialist"] == "devices"
    tickets = list_tickets()
    assert any(t["reason"] == "critical POS outage" and t["priority"] == "urgent" for t in tickets)


def test_trim_messages_at_user_boundary_never_cuts_mid_turn(monkeypatch):
    msgs = [
        HumanMessage("Turn 1"),
        AIMessage(content="", tool_calls=[{"name": "get_order", "args": {"order_id": "1023"}, "id": "1"}]),
        ToolMessage(content="{}", tool_call_id="1", name="get_order"),
        AIMessage("Reply 1"),
        HumanMessage("Turn 2"),
        AIMessage("Reply 2"),
        HumanMessage("Turn 3"),
        AIMessage(content="", tool_calls=[{"name": "get_order", "args": {"order_id": "1024"}, "id": "2"}]),
        ToolMessage(content="{}", tool_call_id="2", name="get_order"),
        AIMessage("Reply 3"),
        HumanMessage("Turn 4"),
    ]
    trimmed = trim_messages_at_user_boundary(msgs, max_messages=6)
    assert trimmed[0].type == "human"
    assert trimmed[0].content == "Turn 1"
    # Keeps earlier user + final answers (no tool calls) from Turn 1-3, plus Turn 4
    assert [m.content for m in trimmed] == ["Turn 1", "Reply 1", "Turn 2", "Reply 2", "Turn 3", "Reply 3", "Turn 4"]
    assert all(not getattr(m, "tool_calls", None) and m.type != "tool" for m in trimmed[:-1])

    # Keep full current turn (including its tool calls & tool messages) plus earlier clean history
    long_last = [
        HumanMessage("Old"),
        AIMessage(content="", tool_calls=[{"name": "get_order", "args": {"order_id": "1023"}, "id": "old1"}]),
        ToolMessage(content="{}", tool_call_id="old1", name="get_order"),
        AIMessage("Old reply"),
        HumanMessage("Current"),
        AIMessage(content="", tool_calls=[{"name": "get_order", "args": {"order_id": "1024"}, "id": "3"}]),
        ToolMessage(content="{}", tool_call_id="3", name="get_order"),
    ]
    trimmed2 = trim_messages_at_user_boundary(long_last, max_messages=2)
    assert [m.type for m in trimmed2] == ["human", "ai", "human", "ai", "tool"]
    assert trimmed2[0].content == "Old"
    assert trimmed2[1].content == "Old reply"
    assert trimmed2[2].content == "Current"

    # End-to-end graph trimming with MAX_HISTORY_MESSAGES = 3
    monkeypatch.setattr(app_config, "MAX_HISTORY_MESSAGES", 3)
    llm = _RecordingLLM(category="pos")
    g = build_graph(llm_client=llm, checkpointer=InMemorySaver(), search_fn=_fake_search, min_score_fn=lambda: 0.35)
    cfg = {"configurable": {"thread_id": "U2-trim", "user": {"id": "U2", **DATA["users"]["U2"]}}}
    g.invoke({"messages": [("user", "Msg 1")]}, cfg)
    g.invoke({"messages": [("user", "Msg 2")]}, cfg)
    g.invoke({"messages": [("user", "Msg 3")]}, cfg)
    # Full state has 6 messages (3 human + 3 AI), but model only saw <= 3 messages starting at human
    assert llm.seen_message_counts[-1] == 3
    assert len(g.get_state(cfg).values["messages"]) == 6


def test_token_logging_totals_and_dashboard_display(tmp_path, monkeypatch):
    llm = _RecordingLLM(
        category="printer",
        reply_text="Checked printer.",
        usage={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
    )
    log_file = tmp_path / "tok.jsonl"
    api = create_app(
        llm_client=llm,
        db_path=tmp_path / "tok.db",
        log_path=log_file,
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )

    with TestClient(api) as client:
        r1 = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "t1", "message": "Printer 1"}).json()
        r2 = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "t1", "message": "Printer 2"}).json()
        assert r1["specialist"] == "devices"
        assert r1["tokens"]["output_tokens"] >= 30
        assert r2["token_totals"]["total_tokens"] > r1["token_totals"]["total_tokens"]

        conv = client.get("/conversations/t1", headers={"X-User-Id": "U2"}).json()
        assert conv["specialist"] == "devices"
        assert conv["token_totals"]["total_tokens"] == r2["token_totals"]["total_tokens"]

    entries = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 2
    assert all(e["specialist"] == "devices" and e["input_tokens"] > 0 and e["output_tokens"] > 0 for e in entries)

    # Dashboard displays Specialist and Token totals
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{port}"
    monkeypatch.setenv("FOODCHOW_SUPPORT_API_URL", url)
    try:
        for _ in range(50):
            try:
                if httpx.get(f"{url}/health", timeout=0.5, trust_env=False).status_code == 200:
                    break
            except Exception:
                time.sleep(0.05)

        app_path = Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        at.chat_input[0].set_value("Printer offline").run()
        assert not at.exception
        captions = " ".join(c.value for c in at.caption)
        assert "Specialist: `devices`" in captions
        assert "Tokens:" in captions
    finally:
        server.should_exit = True
        t.join(timeout=3)

