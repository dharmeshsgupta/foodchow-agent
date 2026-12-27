from pathlib import Path
import socket
import threading
import time

import httpx
import uvicorn
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

from app.graph import Triage
from app.main import create_app
from app.rag import DATA
from ui.streamlit_app import (
    check_health,
    fetch_conversation,
    fetch_ticket,
    fetch_tickets,
    load_users,
    send_approval,
    send_chat,
)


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
    return [{"id": "KB-PAY-03", "score": 0.85, "title": "Refunds", "text": "Refund guide."}]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_ui_api_helpers_end_to_end(tmp_path):
    users = load_users()
    assert set(users.keys()) >= {"U1", "U2", "U3", "S1"}

    def classify_fn(messages):
        text = messages[-1][1].lower()
        if "delete" in text:
            return Triage(category="account_security", search_query="delete", says_not_fixed=False, says_fixed=False, payment_dispute=False)
        return Triage(category="payment", search_query="refund", says_not_fixed=False, says_fixed=False, payment_dispute=False)

    def agent_fn(messages):
        if messages[-1].type == "tool":
            return AIMessage(content="Refund processed.")
        return AIMessage(content="", tool_calls=[{"name": "execute_refund", "args": {"order_id": "1025"}, "id": "r1"}])

    api = create_app(
        llm_client=FakeLLM(classify_fn, agent_fn),
        db_path=tmp_path / "ui.db",
        log_path=tmp_path / "ui.jsonl",
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )

    with TestClient(api) as client:
        assert check_health(client=client) == {"status": "ok"}

        # Chat triggers approval
        c1 = send_chat("U2", "ui_t1", "Refund order 1025", client=client)
        assert c1["status"] == "needs_approval"
        assert c1["approval"]["tool"] == "execute_refund"

        # Approve button call executes refund
        a1 = send_approval("U2", "U2", "ui_t1", True, client=client)
        assert a1["status"] == "answered"
        assert DATA["payments"]["1025"]["refunded"] is True

        # Conversation history endpoint
        conv = fetch_conversation("U2", "ui_t1", client=client)
        assert len(conv["trace"]) > 0

        # Escalate to create ticket, then fetch list + full details as S1
        c2 = send_chat("U2", "ui_t2", "Delete my account", client=client)
        assert c2["status"] == "escalated"
        tickets = fetch_tickets("S1", client=client)
        assert len(tickets) == 1
        detail = fetch_ticket("S1", tickets[0]["ticket_id"], client=client)
        assert detail["issue"] == "Delete my account"
        assert "conversation_summary" in detail


def test_streamlit_apptest_chat_approve_trace_and_tickets(tmp_path, monkeypatch):
    port = _free_port()
    api_url = f"http://127.0.0.1:{port}"
    monkeypatch.setenv("FOODCHOW_SUPPORT_API_URL", api_url)

    def classify_fn(messages):
        text = messages[-1][1].lower()
        if "delete" in text:
            return Triage(category="account_security", search_query="delete", says_not_fixed=False, says_fixed=False, payment_dispute=False)
        return Triage(category="payment", search_query="refund", says_not_fixed=False, says_fixed=False, payment_dispute=False)

    def agent_fn(messages):
        if messages[-1].type == "tool":
            return AIMessage(content="Refund rejected or done.")
        return AIMessage(content="", tool_calls=[{"name": "execute_refund", "args": {"order_id": "1025"}, "id": "r_ui"}])

    api = create_app(
        llm_client=FakeLLM(classify_fn, agent_fn),
        db_path=tmp_path / "apptest.db",
        log_path=tmp_path / "apptest.jsonl",
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    server = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()

    try:
        for _ in range(50):
            try:
                if httpx.get(f"{api_url}/health", timeout=0.5, trust_env=False).status_code == 200:
                    break
            except Exception:
                time.sleep(0.05)

        app_path = Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        assert not at.exception
        assert any("Support API online" in s.value for s in at.success)

        # User U2 sends refund request -> shows Approve and Reject buttons + trace
        at.chat_input[0].set_value("Refund 1025").run()
        assert not at.exception
        button_labels = [b.label for b in at.button]
        assert "Approve" in button_labels and "Reject" in button_labels
        assert len(at.code) > 0  # Trace view populated

        # Click Reject -> refund does not happen
        reject_btn = next(b for b in at.button if b.label == "Reject")
        reject_btn.click().run()
        assert not at.exception
        assert DATA["payments"]["1025"]["refunded"] is False

        # Send escalation to create a ticket, then switch user picker to S1 to see ticket details
        at.chat_input[0].set_value("Delete my account").run()
        assert not at.exception
        at.selectbox[0].set_value("S1").run()
        assert not at.exception
        assert len(at.dataframe) == 1
        assert any("TKT-001" in m.value for m in at.markdown)
        # Switch back to U2 and click "New chat" -> must not raise StreamlitWidgetAlreadyInstantiatedError
        at.selectbox(key="selected_user").set_value("U2").run()
        assert not at.exception
        old_thread = at.text_input(key="thread_id").value
        next(b for b in at.button if b.label == "New chat").click().run()
        assert not at.exception
        assert at.text_input(key="thread_id").value != old_thread
    finally:
        server.should_exit = True
        t.join(timeout=3)

