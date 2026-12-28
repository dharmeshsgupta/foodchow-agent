import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import uvicorn
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from streamlit.testing.v1 import AppTest

from app.config import SafeLLM
from app.graph import Triage, build_graph
from app.main import create_app
from app.rag import DATA
from app.tools import list_tickets


class FakeLLM:
    def __init__(self, classify_fn, agent_fn):
        self.classify_fn = classify_fn
        self.agent_fn = agent_fn

    def with_structured_output(self, schema):
        assert schema is Triage
        return RunnableLambda(lambda messages: self.classify_fn(messages))

    def bind_tools(self, tools):
        return RunnableLambda(lambda messages: self.agent_fn(messages))


def _fake_search(query: str, top_n: int = 2):
    return [{"id": "KB-PAY-03", "score": 0.85, "title": "Refunds", "text": "Refund rules"}]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_api(api):
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            if httpx.get(f"{url}/health", timeout=0.5, trust_env=False).status_code == 200:
                break
        except Exception:
            time.sleep(0.05)
    return url, server, t


def test_1_approve_only_owner_or_support(tmp_path):
    def classify_fn(m):
        return Triage(category="payment", search_query="refund", says_not_fixed=False, says_fixed=False, payment_dispute=False)

    def agent_fn(m):
        if m[-1].type == "tool":
            return AIMessage(content="Refund done.")
        return AIMessage(content="", tool_calls=[{"name": "execute_refund", "args": {"order_id": "1025"}, "id": "r1"}])

    api = create_app(
        llm_client=FakeLLM(classify_fn, agent_fn),
        db_path=tmp_path / "r1.db",
        log_path=tmp_path / "r1.jsonl",
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    with TestClient(api) as client:
        r = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "own1", "message": "Refund 1025"})
        assert r.json()["status"] == "needs_approval"

        # Same-restaurant staff U1 and other-restaurant U3 must get 403 and leave approval waiting
        assert client.post(
            "/approve",
            headers={"X-User-Id": "U1"},
            json={"conversation_user_id": "U2", "thread_id": "own1", "approved": True},
        ).status_code == 403
        assert client.post(
            "/approve",
            headers={"X-User-Id": "U3"},
            json={"conversation_user_id": "U2", "thread_id": "own1", "approved": True},
        ).status_code == 403
        conv = client.get("/conversations/own1", headers={"X-User-Id": "U2"}).json()
        assert conv["pending_approval"] is not None

        # Owner U2 can answer
        ok = client.post(
            "/approve",
            headers={"X-User-Id": "U2"},
            json={"conversation_user_id": "U2", "thread_id": "own1", "approved": True},
        )
        assert ok.status_code == 200
        assert DATA["payments"]["1025"]["refunded"] is True


def test_2_chat_blocked_while_approval_waiting_and_ui_disables_chat(tmp_path, monkeypatch):
    agent_calls = []

    def classify_fn(m):
        return Triage(category="payment", search_query="refund", says_not_fixed=False, says_fixed=False, payment_dispute=False)

    def agent_fn(m):
        agent_calls.append(1)
        if m[-1].type == "tool":
            return AIMessage(content="Done.")
        return AIMessage(content="", tool_calls=[{"name": "execute_refund", "args": {"order_id": "1025"}, "id": "r2"}])

    api = create_app(
        llm_client=FakeLLM(classify_fn, agent_fn),
        db_path=tmp_path / "r2.db",
        log_path=tmp_path / "r2.jsonl",
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    url, server, t = _start_api(api)
    monkeypatch.setenv("FOODCHOW_SUPPORT_API_URL", url)

    try:
        r1 = httpx.post(f"{url}/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "blk1", "message": "Refund 1025"}, trust_env=False).json()
        assert r1["status"] == "needs_approval"
        assert len(agent_calls) == 1

        # Second /chat while waiting must NOT invoke agent and must keep approval
        r2 = httpx.post(f"{url}/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "blk1", "message": "Hello?"}, trust_env=False).json()
        assert len(agent_calls) == 1
        assert r2["reply"] == "Please answer the approval first"
        assert r2["status"] == "needs_approval"
        assert r2["approval"] is not None

        # Dashboard chat input must be disabled while approval is waiting
        app_path = Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        at.chat_input[0].set_value("Refund 1025").run()
        assert at.chat_input[0].disabled is True
    finally:
        server.should_exit = True
        t.join(timeout=3)


def test_3_dashboard_support_default_owner_send_to_support_and_user_switch(tmp_path, monkeypatch):
    def classify_fn(m):
        return Triage(category="payment", search_query="refund", says_not_fixed=False, says_fixed=False, payment_dispute=False)

    def agent_fn(m):
        if m[-1].type == "tool":
            return AIMessage(content="Refund status updated.")
        return AIMessage(content="", tool_calls=[{"name": "execute_refund", "args": {"order_id": "1026"}, "id": "r3"}])

    api = create_app(
        llm_client=FakeLLM(classify_fn, agent_fn),
        db_path=tmp_path / "r3.db",
        log_path=tmp_path / "r3.jsonl",
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    url, server, t = _start_api(api)
    monkeypatch.setenv("FOODCHOW_SUPPORT_API_URL", url)

    try:
        app_path = Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py"

        # Part A: U2 hits support_approval -> sees ONLY "Send to FoodChow support" button
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        at.chat_input[0].set_value("Refund 1026").run()
        labels = [b.label for b in at.button]
        assert "Send to FoodChow support" in labels
        assert "Approve" not in labels and "Reject" not in labels

        # Clicking "Send to FoodChow support" sends approved=False and escalates
        next(b for b in at.button if b.label == "Send to FoodChow support").click().run()
        assert DATA["payments"]["1026"]["refunded"] is False
        assert any("TKT-" in c.value for c in at.caption)

        # Part B: U3 starts a support_approval chat, then switching to S1 defaults Conversation owner to U3
        at2 = AppTest.from_file(str(app_path), default_timeout=15)
        at2.run()
        at2.selectbox[0].set_value("U3").run()
        # Inject pending approval for U3 via /chat API on U3's current thread
        at2.chat_input[0].set_value("Refund 1026").run()
        # Simulate support_approval state on U3's thread (U3 cannot see 1026 so use direct chat or U2)
        at2.selectbox[0].set_value("U2").run()
        # Switching non-support user U3 -> U2 starts a new chat (messages cleared)
        assert len(at2.chat_message) == 0

        at2.chat_input[0].set_value("Refund 1026").run()
        assert at2.session_state["approval_owner_id"] == "U2"
        # Switch to S1: Conversation owner selectbox defaults to U2 (waiting approval owner)
        at2.selectbox[0].set_value("S1").run()
        owner_box = next(s for s in at2.selectbox if "Conversation owner" in s.label)
        assert owner_box.value == "U2"
        assert "Approve" in [b.label for b in at2.button]
    finally:
        server.should_exit = True
        t.join(timeout=3)


def test_4_human_or_ticket_request_creates_ticket_even_if_other_or_no_tool():
    # Case A: classifier says "other" when user asks for a human
    g1 = build_graph(
        llm_client=FakeLLM(
            lambda m: Triage(category="other", search_query="human", says_not_fixed=False, says_fixed=False, payment_dispute=False),
            lambda m: AIMessage(content="Should not even need tool."),
        ),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    cfg = {"configurable": {"thread_id": "U2-humA", "user": {"id": "U2", **DATA["users"]["U2"]}}}
    res1 = g1.invoke({"messages": [("user", "I want to talk to a human")]}, cfg)
    assert len(list_tickets()) == 1
    assert "TKT-001" in res1["messages"][-1].text

    # Case B: classifier says "printer", agent replies WITHOUT calling create_support_ticket
    g2 = build_graph(
        llm_client=FakeLLM(
            lambda m: Triage(category="printer", search_query="ticket", says_not_fixed=False, says_fixed=False, payment_dispute=False),
            lambda m: AIMessage(content="I noted your request."),
        ),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    cfg2 = {"configurable": {"thread_id": "U2-humB", "user": {"id": "U2", **DATA["users"]["U2"]}}}
    res2 = g2.invoke({"messages": [("user", "Please open a ticket for my printer")]}, cfg2)
    assert len(list_tickets()) == 2
    assert "TKT-002" in res2["messages"][-1].text


def test_5_weak_search_asks_followup_first_then_escalates_on_second_weak_turn():
    g = build_graph(
        llm_client=FakeLLM(
            lambda m: Triage(category="pos", search_query="unclear", says_not_fixed=False, says_fixed=False, payment_dispute=False),
            lambda m: AIMessage(content="Which outlet or feature are you asking about?"),
        ),
        checkpointer=InMemorySaver(),
        search_fn=lambda q, top_n=2: [{"id": "KB-POS-01", "score": 0.20, "title": "POS", "text": "POS"}],
        min_score_fn=lambda: 0.35,
    )
    cfg = {"configurable": {"thread_id": "U2-weak1", "user": {"id": "U2", **DATA["users"]["U2"]}}}

    # First weak message with no tool -> follow-up only, NO ticket
    r1 = g.invoke({"messages": [("user", "Something looks odd")]}, cfg)
    assert list_tickets() == []
    assert "Which outlet" in r1["messages"][-1].text

    # Second consecutive weak message with no tool -> low confidence ticket created
    r2 = g.invoke({"messages": [("user", "Still unclear stuff")]}, cfg)
    assert len(list_tickets()) == 1
    assert list_tickets()[0]["reason"] == "low confidence"
    assert "TKT-001 (low confidence)" in r2["messages"][-1].text


def test_6_all_models_fail_returns_busy_message_not_500(tmp_path):
    class FailingModel:
        def invoke(self, m):
            raise RuntimeError("quota exceeded")

        def bind_tools(self, tools):
            return self

        def with_structured_output(self, schema, **kwargs):
            return self

    safe_llm = SafeLLM([("Gemini", FailingModel()), ("Groq", FailingModel())])
    api = create_app(
        llm_client=safe_llm,
        db_path=tmp_path / "busy.db",
        log_path=tmp_path / "busy.jsonl",
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    with TestClient(api) as client:
        res = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "b1", "message": "Printer broken"})
        assert res.status_code == 200
        assert res.json()["reply"] == "The assistant is busy, please try again in a minute"


def test_7_demo_offline_no_retrieval_score_and_readme_localhost():
    root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, "scripts/demo.py", "--offline"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Correct article in top 2" not in proc.stdout
    assert "MIN_SCORE" not in proc.stdout
    assert "(0.88)" not in proc.stdout

    readme_bytes = (root / "README.md").read_bytes()
    assert b"\x00" not in readme_bytes
    readme = readme_bytes.decode("utf-8")
    assert "streamlit.exe run ui/streamlit_app.py --server.address localhost" in readme

