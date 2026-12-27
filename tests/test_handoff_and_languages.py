import socket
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
from app.graph import (
    CLOSE_MESSAGES,
    OFFTOPIC_MESSAGES,
    Triage,
    build_graph,
    detect_language,
)
from app.main import APPROVAL_WAIT_MESSAGES, BUSY_MESSAGES, create_app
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
    return [{"id": "KB-POS-03", "score": 0.88, "title": "POS offline", "text": "Check POS."}]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_support_opens_ticket_replies_appears_in_user_chat_and_resolves(tmp_path):
    def classify_fn(m):
        return Triage(category="pos", search_query="pos offline", says_not_fixed=False, says_fixed=False, payment_dispute=False)

    def agent_fn(m):
        if m[-1].type == "tool":
            return AIMessage(content="All POS terminals at Vesu are offline.")
        return AIMessage(content="", tool_calls=[{"name": "get_pos_status", "args": {"outlet_id": "O2"}, "id": "pos_h"}])

    api = create_app(
        llm_client=FakeLLM(classify_fn, agent_fn),
        db_path=tmp_path / "handoff.db",
        log_path=tmp_path / "handoff.jsonl",
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    with TestClient(api) as client:
        r = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "pos_help", "message": "POS at Vesu is offline"})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "escalated"
        tid = body["ticket_id"]

        # Non-support user cannot reply to ticket
        assert client.post(
            f"/tickets/{tid}/reply",
            headers={"X-User-Id": "U2"},
            json={"message": "Hi", "resolve": True},
        ).status_code == 403

        # Support opens ticket with full context
        detail = client.get(f"/tickets/{tid}", headers={"X-User-Id": "S1"}).json()
        assert detail["issue"] == "POS at Vesu is offline"
        assert detail["thread_id"] == "U2-pos_help"
        assert len(detail["steps_and_tool_results"]) > 0
        assert "conversation_summary" in detail

        # Support sends reply and marks resolved
        rep = client.post(
            f"/tickets/{tid}/reply",
            headers={"X-User-Id": "S1"},
            json={"message": "We restarted your Vesu router, please check now.", "resolve": True},
        )
        assert rep.status_code == 200
        updated = rep.json()
        assert updated["status"] == "resolved"
        assert updated["resolved_by"] == "S1"
        assert updated["replies"][0]["message"] == "We restarted your Vesu router, please check now."

        # Reply appears in the user's chat
        conv = client.get("/conversations/pos_help", headers={"X-User-Id": "U2"}).json()
        ai_msgs = [m["content"] for m in conv["messages"] if m["type"] == "ai"]
        assert any("We restarted your Vesu router, please check now." in msg for msg in ai_msgs)


def test_streamlit_support_ticket_reply_and_resolve_and_load_in_user_chat(tmp_path, monkeypatch):
    def classify_fn(m):
        return Triage(category="account_security", search_query="delete", says_not_fixed=False, says_fixed=False, payment_dispute=False)

    api = create_app(
        llm_client=FakeLLM(classify_fn, lambda m: AIMessage(content="unused")),
        db_path=tmp_path / "ui_handoff.db",
        log_path=tmp_path / "ui_handoff.jsonl",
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

        # U2 creates a ticket
        at.chat_input[0].set_value("Delete my account").run()
        user_thread = at.text_input(key="thread_id").value

        # Switch to S1, open ticket, send reply & mark resolved
        at.selectbox(key="selected_user").set_value("S1").run()
        assert not at.exception
        at.text_area(key="ticket_reply_text_TKT-001").set_value("Account verified and locked safely.").run()
        at.button(key="send_reply_TKT-001").click().run()
        assert not at.exception
        assert any("Status:** `resolved`" in m.value for m in at.markdown)

        # Switch to U2, load that thread -> support reply appears in user's chat
        at.selectbox(key="selected_user").set_value("U2").run()
        at.text_input(key="thread_id").set_value(user_thread).run()
        next(b for b in at.button if b.label == "Load thread").click().run()
        assert not at.exception
        assert any("Account verified and locked safely." in m.value for m in at.markdown)
    finally:
        server.should_exit = True
        t.join(timeout=3)


def test_hindi_and_gujarati_fixed_messages_and_agent_flow(tmp_path):
    assert detect_language("आज का क्रिकेट मैच कौन जीतेगा?") == "hi"
    assert detect_language("આજની ક્રિકેટ મેચ કોણ જીતશે?") == "gu"

    def classify_fn(m):
        text = m[-1][1]
        if "क्रिकेट" in text or "ક્રિકેટ" in text:
            return Triage(category="other", search_query="cricket", says_not_fixed=False, says_fixed=False, payment_dispute=False)
        if "डिलीट" in text or "ડિલીટ" in text:
            return Triage(category="account_security", search_query="account security", says_not_fixed=False, says_fixed=False, payment_dispute=False)
        return Triage(category="printer", search_query="printer", says_not_fixed=False, says_fixed=True, payment_dispute=False)

    g = build_graph(
        llm_client=FakeLLM(classify_fn, lambda m: AIMessage(content="ok")),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    cfg = lambda tid: {"configurable": {"thread_id": f"U2-{tid}", "user": {"id": "U2", **DATA["users"]["U2"]}}}

    # Hindi: off-topic, ticket note, close
    hi_off = g.invoke({"messages": [("user", "आज का क्रिकेट मैच कौन जीतेगा?")]}, cfg("hi_off"))
    assert hi_off["messages"][-1].text == OFFTOPIC_MESSAGES["hi"]

    hi_sec = g.invoke({"messages": [("user", "मेरा अकाउंट डिलीट कर दो")]}, cfg("hi_sec"))
    assert "टिकट TKT-001 (account security)" in hi_sec["messages"][-1].text

    hi_cls = g.invoke({"messages": [("user", "अब सब ठीक हो गया")]}, cfg("hi_cls"))
    assert hi_cls["messages"][-1].text == CLOSE_MESSAGES["hi"]

    # Gujarati: off-topic, ticket note, close
    gu_off = g.invoke({"messages": [("user", "આજની ક્રિકેટ મેચ કોણ જીતશે?")]}, cfg("gu_off"))
    assert gu_off["messages"][-1].text == OFFTOPIC_MESSAGES["gu"]

    gu_sec = g.invoke({"messages": [("user", "મારું એકાઉન્ટ ડિલીટ કરો")]}, cfg("gu_sec"))
    assert "ટિકિટ TKT-002 (account security)" in gu_sec["messages"][-1].text

    gu_cls = g.invoke({"messages": [("user", "હવે બધું બરાબર છે")]}, cfg("gu_cls"))
    assert gu_cls["messages"][-1].text == CLOSE_MESSAGES["gu"]

    # Also test localized API busy & pending-approval messages in Hindi and Gujarati
    class FailingModel:
        def invoke(self, m):
            raise RuntimeError("down")

        def bind_tools(self, tools):
            return self

        def with_structured_output(self, schema, **kwargs):
            return self

    busy_api = create_app(
        llm_client=SafeLLM([("Gemini", FailingModel())]),
        db_path=tmp_path / "lang_busy.db",
        log_path=tmp_path / "lang_busy.jsonl",
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    with TestClient(busy_api) as client:
        r_hi = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "hb", "message": "मेरा प्रिंटर काम नहीं कर रहा"})
        assert r_hi.json()["reply"] == BUSY_MESSAGES["hi"]
        r_gu = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "gb", "message": "મારું પ્રિન્ટર કામ કરતું નથી"})
        assert r_gu.json()["reply"] == BUSY_MESSAGES["gu"]

    # Localized waiting-approval message + /approve busy fallback
    call_count = {"n": 0}

    def wait_or_fail_agent(m):
        call_count["n"] += 1
        if m[-1].type == "tool":
            raise SafeLLM([("Gemini", FailingModel())]).invoke(m)
        return AIMessage(content="", tool_calls=[{"name": "execute_refund", "args": {"order_id": "1025"}, "id": f"w{call_count['n']}"}])

    wait_api = create_app(
        llm_client=FakeLLM(
            lambda m: Triage(category="payment", search_query="refund", says_not_fixed=False, says_fixed=False, payment_dispute=False),
            wait_or_fail_agent,
        ),
        db_path=tmp_path / "lang_wait.db",
        log_path=tmp_path / "lang_wait.jsonl",
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    with TestClient(wait_api) as client:
        client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "hw", "message": "ऑर्डर 1025 का रिफंड करें"})
        r_wait = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "hw", "message": "क्या हुआ?"})
        assert r_wait.json()["reply"] == APPROVAL_WAIT_MESSAGES["hi"]

        gu_wait = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "gw", "message": "ઓર્ડર 1025 નો રિફંડ કરો"})
        assert gu_wait.json()["status"] == "needs_approval"
        r_gu_wait = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "gw", "message": "શું થયું?"})
        assert r_gu_wait.json()["reply"] == APPROVAL_WAIT_MESSAGES["gu"]

        r_approve_busy = client.post(
            "/approve",
            headers={"X-User-Id": "U2"},
            json={"conversation_user_id": "U2", "thread_id": "hw", "approved": True},
        )
        assert r_approve_busy.json()["reply"] == BUSY_MESSAGES["hi"]

