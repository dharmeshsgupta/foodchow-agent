import builtins
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.graph import Triage, build_graph, chat
from app.rag import DATA
from app.tools import FAIL, list_tickets


class FakeLLM:
    """Deterministic fake model for testing LangGraph without API quota."""

    def __init__(self, classify_fn, agent_fn):
        self.classify_fn = classify_fn
        self.agent_fn = agent_fn

    def with_structured_output(self, schema):
        assert schema is Triage
        return RunnableLambda(lambda messages: self.classify_fn(messages))

    def bind_tools(self, tools):
        return RunnableLambda(lambda messages: self.agent_fn(messages))


def _fake_search(query: str, top_n: int = 2):
    return [{"id": "KB-PAY-03", "score": 0.85, "title": "Refunds", "text": "Check eligibility then refund."}]


def _config(user_id: str, thread: str):
    return {"configurable": {"thread_id": f"{user_id}-{thread}", "user": {"id": user_id, **DATA["users"][user_id]}}}


def test_second_message_reaches_agent_and_reads_list_content():
    seen_human_counts = []

    def classify_fn(messages):
        return Triage(
            category="payment",
            search_query="order status",
            says_not_fixed=False,
            says_fixed=False,
            payment_dispute=False,
        )

    def agent_fn(messages):
        seen_human_counts.append(sum(m.type == "human" for m in messages))
        return AIMessage(content=[{"type": "text", "text": "Checked your order. Is it resolved?"}])

    g = build_graph(
        llm_client=FakeLLM(classify_fn, agent_fn),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    res1 = chat("Order #1024 is stuck", thread="mem1", graph_instance=g)
    res2 = chat("What about my previous order?", thread="mem1", graph_instance=g)
    assert seen_human_counts == [1, 2]
    assert sum(m.type == "human" for m in res2["messages"]) == 2
    assert "Checked your order" in res1["messages"][-1].text


def test_approval_interrupt_and_no_stops_refund(monkeypatch):
    def classify_fn(messages):
        return Triage(
            category="payment",
            search_query="refund order 1025",
            says_not_fixed=False,
            says_fixed=False,
            payment_dispute=False,
        )

    def agent_fn(messages):
        if messages[-1].type == "tool":
            return AIMessage(content="Refund was not approved. Is it resolved?")
        return AIMessage(
            content="",
            tool_calls=[{"name": "execute_refund", "args": {"order_id": "1025"}, "id": "call_1"}],
        )

    asked = []
    monkeypatch.setattr(builtins, "input", lambda prompt="": asked.append(prompt) or "no")

    g = build_graph(
        llm_client=FakeLLM(classify_fn, agent_fn),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    res = chat("Refund order 1025", thread="ref_no", graph_instance=g)
    assert len(asked) == 1
    assert DATA["payments"]["1025"]["refunded"] is False
    assert '"denied": "not approved"' in res["messages"][-2].content


def test_two_approvals_collect_first_and_no_stays_no():
    """Verify node re-run after interrupt does not re-execute or overwrite a 'no'."""

    def classify_fn(messages):
        return Triage(
            category="menu",
            search_query="sold out",
            says_not_fixed=False,
            says_fixed=False,
            payment_dispute=False,
        )

    def agent_fn(messages):
        if messages[-1].type == "tool":
            return AIMessage(content="Done. Is it resolved?")
        return AIMessage(
            content="",
            tool_calls=[
                {"name": "mark_item_sold_out", "args": {"outlet_id": "O1", "item_name": "Masala Dosa"}, "id": "c1"},
                {"name": "publish_menu", "args": {"outlet_id": "O1"}, "id": "c2"},
            ],
        )

    g = build_graph(
        llm_client=FakeLLM(classify_fn, agent_fn),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    cfg = _config("U2", "multi_int")
    r1 = g.invoke({"messages": [("user", "Mark Masala Dosa sold out and publish menu")]}, cfg)
    assert r1["__interrupt__"][0].value["tool"] == "mark_item_sold_out"

    r2 = g.invoke(Command(resume={"approved": False, "role": "manager"}), cfg)
    assert r2["__interrupt__"][0].value["tool"] == "publish_menu"

    r3 = g.invoke(Command(resume={"approved": True, "role": "manager"}), cfg)
    masala = next(i for i in DATA["menus"]["O1"]["items"] if i["name"] == "Masala Dosa")
    assert masala["stock"] == "in_stock"  # first 'no' stayed 'no'
    assert DATA["menus"]["O1"]["unpublished_changes"] is False  # second 'yes' ran
    assert "Done." in r3["messages"][-1].text


def test_offtopic_and_account_security_and_close_paths():
    def classify_fn(messages):
        text = messages[-1][1].lower()
        if "cricket" in text:
            return Triage(category="other", search_query="cricket", says_not_fixed=False, says_fixed=False, payment_dispute=False)
        if "delete my account" in text:
            return Triage(category="account_security", search_query="delete account", says_not_fixed=False, says_fixed=False, payment_dispute=False)
        return Triage(category="pos", search_query="pos", says_not_fixed=False, says_fixed=True, payment_dispute=False)

    g = build_graph(
        llm_client=FakeLLM(classify_fn, lambda m: AIMessage(content="unused")),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )

    off = g.invoke({"messages": [("user", "Who will win the cricket match?")]}, _config("U2", "off"))
    assert "I can only help with FoodChow restaurant support" in off["messages"][-1].text
    assert list_tickets() == []

    sec = g.invoke({"messages": [("user", "Delete my account")]}, _config("U2", "sec"))
    assert "Ticket TKT-001 (account security)" in sec["messages"][-1].text
    assert list_tickets()[0]["priority"] == "high"

    closed = g.invoke({"messages": [("user", "It works now")]}, _config("U2", "cls"))
    assert "closing this chat" in closed["messages"][-1].text


def test_critical_pos_outage_creates_urgent_ticket():
    def classify_fn(messages):
        return Triage(category="pos", search_query="pos offline", says_not_fixed=False, says_fixed=False, payment_dispute=False)

    def agent_fn(messages):
        if messages[-1].type == "tool":
            return AIMessage(content="All POS terminals at Vesu are offline.")
        return AIMessage(content="", tool_calls=[{"name": "get_pos_status", "args": {"outlet_id": "O2"}, "id": "p1"}])

    g = build_graph(
        llm_client=FakeLLM(classify_fn, agent_fn),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    res = g.invoke({"messages": [("user", "Whole POS at Vesu is offline")]}, _config("U2", "pos_o2"))
    assert "critical POS outage" in res["messages"][-1].text
    assert list_tickets()[0]["priority"] == "urgent"


def test_failed_twice_and_backend_failure_escalations():
    def classify_fn(messages):
        text = messages[-1][1].lower()
        return Triage(
            category="printer",
            search_query="printer",
            says_not_fixed="still not working" in text,
            says_fixed=False,
            payment_dispute=False,
        )

    def agent_fn(messages):
        if messages[-1].type == "tool":
            return AIMessage(content="Backend failed.")
        if "payment" in messages[-1].content.lower():
            return AIMessage(content="", tool_calls=[{"name": "get_payment_status", "args": {"order_id": "1023"}, "id": "pay1"}])
        return AIMessage(content="Try restarting the printer. Is it resolved?")

    g = build_graph(
        llm_client=FakeLLM(classify_fn, agent_fn),
        checkpointer=InMemorySaver(),
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )
    cfg = _config("U2", "fail2")
    g.invoke({"messages": [("user", "Still not working")]}, cfg)
    res = g.invoke({"messages": [("user", "Still not working")]}, cfg)
    assert "troubleshooting failed twice" in res["messages"][-1].text

    FAIL["mode"] = "timeout"
    res_err = g.invoke({"messages": [("user", "Check payment 1023")]}, _config("U2", "err1"))
    assert "backend failure" in res_err["messages"][-1].text

