import socket
import threading
import time
from pathlib import Path

import httpx
import uvicorn
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from streamlit.testing.v1 import AppTest

from app.graph import Triage, build_graph
from app.main import create_app
from app.rag import DATA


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


def test_1_dashboard_new_chat_and_switching_users(tmp_path, monkeypatch):
    def classify_fn(m):
        return Triage(category="payment", search_query="refund", says_not_fixed=False, says_fixed=False, payment_dispute=False)

    def agent_fn(m):
        if m[-1].type == "tool":
            return AIMessage(content="Refund status checked.")
        return AIMessage(content="", tool_calls=[{"name": "execute_refund", "args": {"order_id": "1026"}, "id": "r_ui1"}])

    api = create_app(
        llm_client=FakeLLM(classify_fn, agent_fn),
        db_path=tmp_path / "ui_cb.db",
        log_path=tmp_path / "ui_cb.jsonl",
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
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
        assert not at.exception

        # U2 chats -> hits support_approval
        at.chat_input[0].set_value("Refund order 1026").run()
        assert not at.exception
        assert len(at.chat_message) > 0
        old_thread = at.text_input(key="thread_id").value

        # Click New chat -> no crash, new thread, cleared messages
        next(b for b in at.button if b.label == "New chat").click().run()
        assert not at.exception
        assert at.text_input(key="thread_id").value != old_thread
        assert len(at.chat_message) == 0

        # U2 chats again -> switch to S1 keeps thread/approval, switch to U1 resets to new chat
        at.chat_input[0].set_value("Refund order 1026").run()
        t_u2 = at.text_input(key="thread_id").value
        at.selectbox(key="selected_user").set_value("S1").run()
        assert not at.exception
        assert at.text_input(key="thread_id").value == t_u2
        assert at.selectbox(key="support_target_user").value == "U2"

        at.selectbox(key="selected_user").set_value("U1").run()
        assert not at.exception
        assert at.text_input(key="thread_id").value != t_u2
        assert len(at.chat_message) == 0
    finally:
        server.should_exit = True
        t.join(timeout=3)


def test_2_eligible_refund_auto_adds_execute_refund_once_and_runs_approval():
    """If model checks eligibility (True) and only talks about approval, code adds execute_refund once."""
    agent_turns = []

    def classify_fn(m):
        return Triage(category="payment", search_query="refund 1026", says_not_fixed=False, says_fixed=False, payment_dispute=False)

    def agent_fn(m):
        agent_turns.append(len(m))
        tool_names = [msg.name for msg in m if msg.type == "tool"]
        if "execute_refund" in tool_names:
            return AIMessage(content="Refund processed after approval.")
        if "check_refund_eligibility" in tool_names:
            # Model forgets to call execute_refund and only talks about approval
            return AIMessage(content="Order 1026 is Rs 1250 and needs FoodChow support approval.")
        return AIMessage(
            content="",
            tool_calls=[
                {"name": "check_refund_eligibility", "args": {"order_id": "1026"}, "id": "e1"},
                {"name": "calculate_refund", "args": {"order_id": "1026"}, "id": "c1"},
            ],
        )

    g = build_graph(
        llm_client=FakeLLM(classify_fn, agent_fn),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    cfg = {"configurable": {"thread_id": "U2-auto1026", "user": {"id": "U2", **DATA["users"]["U2"]}}}

    r1 = g.invoke({"messages": [("user", "Refund order 1026")]}, cfg)
    assert "__interrupt__" in r1
    assert r1["__interrupt__"][0].value["tool"] == "execute_refund"
    assert r1["__interrupt__"][0].value["level"] == "support_approval"

    # Resume as S1 -> executes refund and does NOT add execute_refund a second time
    r2 = g.invoke(Command(resume={"approved": True, "role": "support"}), cfg)
    assert "__interrupt__" not in r2
    assert DATA["payments"]["1026"]["refunded"] is True
    exec_calls = [m for m in r2["messages"] if m.type == "tool" and m.name == "execute_refund"]
    assert len(exec_calls) == 1

    # Also verify ineligible refund (1027 already refunded) does NOT add execute_refund
    def agent_ineligible(m):
        tool_names = [msg.name for msg in m if msg.type == "tool"]
        if "check_refund_eligibility" in tool_names:
            return AIMessage(content="Order 1027 was already refunded.")
        return AIMessage(
            content="",
            tool_calls=[{"name": "check_refund_eligibility", "args": {"order_id": "1027"}, "id": "e2"}],
        )

    g2 = build_graph(
        llm_client=FakeLLM(classify_fn, agent_ineligible),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    cfg2 = {"configurable": {"thread_id": "U2-auto1027", "user": {"id": "U2", **DATA["users"]["U2"]}}}
    r3 = g2.invoke({"messages": [("user", "Refund order 1027")]}, cfg2)
    assert "__interrupt__" not in r3
    assert [m for m in r3["messages"] if m.type == "tool" and m.name == "execute_refund"] == []


def test_3_refund_request_classified_as_payment_not_online_ordering():
    g = build_graph(
        llm_client=FakeLLM(
            # Simulate model wrongly picking online_ordering for a refund request
            lambda m: Triage(
                category="online_ordering",
                search_query="refund order 1026",
                says_not_fixed=False,
                says_fixed=False,
                payment_dispute=False,
            ),
            lambda m: AIMessage(content="Checked."),
        ),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    for text, thread in (("Refund order 1026", "cat1"), ("I want my money back for order 1025", "cat2")):
        cfg = {"configurable": {"thread_id": f"U2-{thread}", "user": {"id": "U2", **DATA["users"]["U2"]}}}
        res = g.invoke({"messages": [("user", text)]}, cfg)
        assert res["category"] == "payment"

