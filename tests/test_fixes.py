from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from app.graph import Triage, build_graph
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
    return [{"id": "KB-PAY-01", "score": 0.85, "title": "Payment deducted", "text": "Check order, payment, POS, KDS."}]


def _config(user_id: str, thread: str):
    return {"configurable": {"thread_id": f"{user_id}-{thread}", "user": {"id": user_id, **DATA["users"][user_id]}}}


def test_deducted_not_confirmed_is_not_dispute_and_checks_without_ticket():
    """Fix 1: deducted-but-not-confirmed is not a payment_dispute; checks order/payment/POS/KDS and offers retry."""

    def classify_fn(messages):
        text = messages[-1][1].lower()
        # Simulate model mistakenly setting payment_dispute=True for deducted-not-confirmed,
        # and also verify real disputes ("charged twice") still escalate.
        return Triage(
            category="payment",
            search_query="deducted not confirmed",
            says_not_fixed=False,
            says_fixed=False,
            payment_dispute=True,
        )

    def agent_fn(messages):
        if messages[-1].type != "tool":
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "get_order", "args": {"order_id": "1024"}, "id": "t1"},
                    {"name": "get_payment_status", "args": {"order_id": "1024"}, "id": "t2"},
                    {"name": "get_pos_status", "args": {"outlet_id": "O1"}, "id": "t3"},
                    {"name": "get_kds_status", "args": {"outlet_id": "O1"}, "id": "t4"},
                ],
            )
        return AIMessage(
            content="Payment UPI-88231024 succeeded (Rs 780), order 1024 is pending/not_synced, POS & KDS are online. "
            "I can run retry_order_sync if you confirm. Is it resolved?"
        )

    g = build_graph(
        llm_client=FakeLLM(classify_fn, agent_fn),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )

    # Not a dispute -> no ticket created, offers retry_order_sync
    res = g.invoke({"messages": [("user", "Payment was deducted but order 1024 isn't confirmed")]}, _config("U2", "p1"))
    assert res["escalate_reason"] == ""
    assert list_tickets() == []
    assert "retry_order_sync" in res["messages"][-1].text

    # Actual charge dispute -> escalates with payment dispute ticket
    res2 = g.invoke({"messages": [("user", "I was charged twice for order 1024")]}, _config("U2", "p2"))
    assert res2["escalate_reason"] == "payment dispute"
    assert len(list_tickets()) == 1


def test_create_support_ticket_only_when_user_asks_for_human():
    """Fix 2: create_support_ticket is denied in code unless user asks for a human."""

    def classify_fn(messages):
        return Triage(
            category="printer",
            search_query="printer",
            says_not_fixed=False,
            says_fixed=False,
            payment_dispute=False,
        )

    def agent_fn(messages):
        if messages[-1].type == "tool":
            return AIMessage(content=f"Tool status: {messages[-1].content}")
        return AIMessage(
            content="",
            tool_calls=[{"name": "create_support_ticket", "args": {"issue": "Printer help", "priority": "normal"}, "id": "tk1"}],
        )

    g = build_graph(
        llm_client=FakeLLM(classify_fn, agent_fn),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )

    # User did NOT ask for a human -> denied, no ticket created
    r_denied = g.invoke({"messages": [("user", "My kitchen printer is offline")]}, _config("U2", "hum_no"))
    assert list_tickets() == []
    assert r_denied["permission_decisions"][0]["decision"] == "denied: user did not ask for a human"
    assert "denied" in r_denied["messages"][-1].text

    # User explicitly asks for a human -> allowed, ticket created
    r_allowed = g.invoke({"messages": [("user", "Please connect me to a human agent")]}, _config("U2", "hum_yes"))
    assert len(list_tickets()) == 1
    assert "Ticket TKT-001 (user asked for a human)" in r_allowed["messages"][-1].text


def test_escalated_reply_does_not_ask_is_it_resolved():
    """Fix 3: after escalating, the reply never asks 'Is it resolved?'."""

    def classify_fn(messages):
        return Triage(
            category="pos",
            search_query="pos offline",
            says_not_fixed=False,
            says_fixed=False,
            payment_dispute=False,
        )

    def agent_fn(messages):
        if messages[-1].type == "tool":
            # Even if the model appends "Is it resolved?", escalate must remove it
            return AIMessage(content="All POS terminals at Vesu are offline. Is it resolved?")
        return AIMessage(content="", tool_calls=[{"name": "get_pos_status", "args": {"outlet_id": "O2"}, "id": "pos1"}])

    g = build_graph(
        llm_client=FakeLLM(classify_fn, agent_fn),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    res = g.invoke({"messages": [("user", "Our whole POS at Vesu is offline")]}, _config("U2", "esc_no_ask"))
    final_text = res["messages"][-1].text
    assert "Ticket TKT-001 (critical POS outage)" in final_text
    assert "is it resolved?" not in final_text.lower()



def test_refund_request_wants_money_back_is_not_a_payment_dispute():
    """Fix 1: 'wants money back' and refund requests are NOT payment disputes."""

    def classify_fn(messages):
        return Triage(
            category="payment",
            search_query="refund",
            says_not_fixed=False,
            says_fixed=False,
            payment_dispute=True,  # simulate model over-flagging
        )

    def agent_fn(messages):
        return AIMessage(content="Let me check refund eligibility for you. Is it resolved?")

    g = build_graph(
        llm_client=FakeLLM(classify_fn, agent_fn),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )

    for text, thread in (
        ("I want my money back for order 1025", "mb1"),
        ("Please refund order 1025", "mb2"),
        ("Money deducted but order not confirmed", "mb3"),
    ):
        res = g.invoke({"messages": [("user", text)]}, _config("U2", thread))
        assert res["escalate_reason"] == ""
        assert list_tickets() == []

    res_wrong = g.invoke(
        {"messages": [("user", "You charged the wrong amount on order 1024")]},
        _config("U2", "mb4"),
    )
    assert res_wrong["escalate_reason"] == "payment dispute"
    assert len(list_tickets()) == 1


def test_ticket_created_via_human_request_strips_is_it_resolved():
    """Fix 2: whenever a ticket is created (including user asked for a human), reply never asks 'Is it resolved?'."""

    def classify_fn(messages):
        return Triage(
            category="printer",
            search_query="printer",
            says_not_fixed=False,
            says_fixed=False,
            payment_dispute=False,
        )

    def agent_fn(messages):
        if messages[-1].type == "tool":
            return AIMessage(content="Sure, handing this over now. Is it resolved?")
        return AIMessage(
            content="",
            tool_calls=[{"name": "create_support_ticket", "args": {"issue": "Need human", "priority": "normal"}, "id": "ht1"}],
        )

    g = build_graph(
        llm_client=FakeLLM(classify_fn, agent_fn),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    res = g.invoke({"messages": [("user", "Please let me talk to a human")]}, _config("U2", "hum_strip"))
    final_text = res["messages"][-1].text
    assert "Ticket TKT-001" in final_text
    assert "is it resolved" not in final_text.lower()


def test_support_api_loads_search_model_on_startup_and_ui_timeout(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    import app.main as main_mod
    import ui.streamlit_app as ui_mod

    called = []
    monkeypatch.setattr(main_mod, "init_rag", lambda: called.append(True) or 0.35)
    api = main_mod.create_app(db_path=tmp_path / "startup.db", log_path=tmp_path / "startup.jsonl")
    with TestClient(api):
        assert called == [True]

    assert ui_mod.REQUEST_TIMEOUT == 180.0
    client, close_after = ui_mod._client("http://127.0.0.1:8000")
    try:
        assert client.timeout.read == 180.0
    finally:
        if close_after:
            client.close()


def test_ticket_reply_removes_sentence_offering_or_asking_to_create_ticket(tmp_path):
    """When a ticket is created, remove any sentence offering or asking to create a ticket."""
    from fastapi.testclient import TestClient
    import app.main as main_mod

    def classify_fn(messages):
        return Triage(
            category="pos",
            search_query="pos offline",
            says_not_fixed=False,
            says_fixed=False,
            payment_dispute=False,
        )

    def agent_fn(messages):
        if messages[-1].type == "tool":
            return AIMessage(
                content=(
                    "All POS terminals at Vesu are offline. "
                    "Would you like me to create a support ticket? "
                    "I can also open a ticket for our team if needed. "
                    "Is it resolved?"
                )
            )
        return AIMessage(content="", tool_calls=[{"name": "get_pos_status", "args": {"outlet_id": "O2"}, "id": "pos_offer"}])

    api = main_mod.create_app(
        llm_client=FakeLLM(classify_fn, agent_fn),
        db_path=tmp_path / "strip_offer.db",
        log_path=tmp_path / "strip_offer.jsonl",
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    with TestClient(api) as client:
        res = client.post(
            "/chat",
            headers={"X-User-Id": "U2"},
            json={"thread_id": "strip_offer", "message": "POS at Vesu is down"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "escalated"
        reply = body["reply"]
        assert "All POS terminals at Vesu are offline." in reply
        assert f"Ticket {body['ticket_id']}" in reply
        assert "would you like me to create" not in reply.lower()
        assert "open a ticket" not in reply.lower()
        assert "is it resolved" not in reply.lower()


def test_all_models_fail_prints_each_models_real_error_without_keys(monkeypatch, tmp_path, capsys):
    """When all models fail, print each model's real error to stdout without leaking API keys."""
    from fastapi.testclient import TestClient
    import app.main as main_mod
    from app.config import SafeLLM

    fake_google_key = "AIzaSyTestFakeGoogleKey123456"
    fake_groq_key = "gsk_testFakeGroqSecret654321"
    monkeypatch.setenv("GOOGLE_API_KEY", fake_google_key)
    monkeypatch.setenv("GROQ_API_KEY", fake_groq_key)

    class _ErrModel:
        def __init__(self, exc):
            self.exc = exc

        def invoke(self, m):
            raise self.exc

        def bind_tools(self, tools):
            return self

        def with_structured_output(self, schema, **kwargs):
            return self

    safe_llm = SafeLLM([
        ("Gemini", _ErrModel(RuntimeError(f"429 quota exceeded at ?key={fake_google_key}"))),
        ("Groq", _ErrModel(TimeoutError(f"Request timed out with Bearer {fake_groq_key}"))),
    ])
    api = main_mod.create_app(
        llm_client=safe_llm,
        db_path=tmp_path / "fail_log.db",
        log_path=tmp_path / "fail_log.jsonl",
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    capsys.readouterr()
    with TestClient(api) as client:
        res = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "err1", "message": "Printer broken"})
        assert res.status_code == 200
        assert res.json()["reply"] == "The assistant is busy, please try again in a minute"

    out = capsys.readouterr().out
    assert "Gemini failed: RuntimeError: 429 quota exceeded" in out
    assert "Groq failed: TimeoutError: Request timed out" in out
    assert "[REDACTED]" in out
    assert fake_google_key not in out
    assert fake_groq_key not in out
