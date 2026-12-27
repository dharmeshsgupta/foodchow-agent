import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import app.config as app_config
import mock_api.main as mock_api_main
from app.graph import Triage
from app.main import create_app
from app.rag import DATA
from app.tools import set_http_client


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
    return [{"id": "KB-PAY-01", "score": 0.88, "title": "Payment deducted", "text": "Compare order and payment."}]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_health_auth_and_ticket_role_enforcement(tmp_path):
    db_file = tmp_path / "api.db"
    log_file = tmp_path / "turns.jsonl"
    api = create_app(
        llm_client=FakeLLM(
            lambda m: Triage(
                category="account_security",
                search_query="delete",
                says_not_fixed=False,
                says_fixed=False,
                payment_dispute=False,
            ),
            lambda m: AIMessage(content="unused"),
        ),
        db_path=db_file,
        log_path=log_file,
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )

    with TestClient(api) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.post("/chat", json={"thread_id": "t1", "message": "hi"}).status_code == 401
        assert client.post("/chat", headers={"X-User-Id": "NOPE"}, json={"thread_id": "t1", "message": "hi"}).status_code == 401

        res = client.post(
            "/chat",
            headers={"X-User-Id": "U2"},
            json={"thread_id": "sec1", "message": "Delete my account"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "escalated"
        assert body["ticket_id"] == "TKT-001"

        assert client.get("/tickets", headers={"X-User-Id": "U1"}).status_code == 403
        assert client.get("/tickets", headers={"X-User-Id": "U2"}).status_code == 403
        assert client.get("/tickets/TKT-001", headers={"X-User-Id": "U2"}).status_code == 403

        tickets = client.get("/tickets", headers={"X-User-Id": "S1"}).json()["tickets"]
        assert len(tickets) == 1
        assert tickets[0]["ticket_id"] == "TKT-001"
        assert client.get("/tickets/TKT-001", headers={"X-User-Id": "S1"}).status_code == 200
        assert client.get("/tickets/TKT-999", headers={"X-User-Id": "S1"}).status_code == 404


def test_approve_uses_server_role_and_logs_jsonl(tmp_path):
    db_file = tmp_path / "approve.db"
    log_file = tmp_path / "turns.jsonl"

    def classify_fn(messages):
        return Triage(
            category="payment",
            search_query="refund 1026",
            says_not_fixed=False,
            says_fixed=False,
            payment_dispute=False,
        )

    def agent_fn(messages):
        if messages[-1].type == "tool":
            return AIMessage(content=f"Tool result: {messages[-1].content}")
        return AIMessage(
            content="",
            tool_calls=[{"name": "execute_refund", "args": {"order_id": "1026"}, "id": "ref_1"}],
        )

    api = create_app(
        llm_client=FakeLLM(classify_fn, agent_fn),
        db_path=db_file,
        log_path=log_file,
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )

    with TestClient(api) as client:
        # U2 asks for refund > 500 -> needs support_approval
        r1 = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "r1", "message": "Refund 1026"}).json()
        assert r1["status"] == "needs_approval"
        assert r1["approval"]["level"] == "support_approval"

        # U2 (manager) tries to approve -> server ignores body/trusts X-User-Id role -> refused + escalated
        r2 = client.post(
            "/approve",
            headers={"X-User-Id": "U2"},
            json={"conversation_user_id": "U2", "thread_id": "r1", "approved": True},
        ).json()
        assert r2["status"] == "escalated"
        assert r2["ticket_id"] == "TKT-001"
        assert DATA["payments"]["1026"]["refunded"] is False

        # U2 asks again on thread r2, S1 (support) approves -> succeeds
        r3 = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "r2", "message": "Refund 1026"}).json()
        assert r3["status"] == "needs_approval"
        r4 = client.post(
            "/approve",
            headers={"X-User-Id": "S1"},
            json={"conversation_user_id": "U2", "thread_id": "r2", "approved": True},
        ).json()
        assert r4["status"] == "answered"
        assert DATA["payments"]["1026"]["refunded"] is True

    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 4
    for entry in lines:
        assert {"category", "articles", "tool_calls", "tool_results", "permission_decisions", "ticket_id", "status"} <= set(entry.keys())
        assert entry["articles"][0]["id"] == "KB-PAY-01"
        assert isinstance(entry["articles"][0]["score"], float)
    assert lines[1]["ticket_id"] == "TKT-001"
    assert lines[3]["approver_id"] == "S1"
    assert lines[3]["permission_decisions"][0]["decision"] == "approved"


def test_sqlite_memory_survives_restart_and_conversations_endpoint(tmp_path):
    db_file = tmp_path / "memory.db"
    log_file = tmp_path / "turns.jsonl"
    seen_humans = []

    def classify_fn(messages):
        text = messages[-1][1].lower()
        return Triage(
            category="pos",
            search_query="pos",
            says_not_fixed=False,
            says_fixed="works now" in text,
            payment_dispute=False,
        )

    def agent_fn(messages):
        seen_humans.append(sum(m.type == "human" for m in messages))
        return AIMessage(content="Checked.")

    fake = FakeLLM(classify_fn, agent_fn)

    api1 = create_app(llm_client=fake, db_path=db_file, log_path=log_file, search_fn=_fake_search, min_score_fn=lambda: 0.35)
    with TestClient(api1) as c1:
        r1 = c1.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "m1", "message": "Order #1024 is stuck"})
        assert r1.json()["status"] == "answered"

    # Simulate server restart with a brand new FastAPI app + graph reading the same SQLite DB
    api2 = create_app(llm_client=fake, db_path=db_file, log_path=log_file, search_fn=_fake_search, min_score_fn=lambda: 0.35)
    with TestClient(api2) as c2:
        r2 = c2.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "m1", "message": "What about my previous order?"})
        assert r2.json()["status"] == "answered"
        assert seen_humans == [1, 2]

        conv = c2.get("/conversations/m1", headers={"X-User-Id": "U2"}).json()
        assert [m["content"] for m in conv["messages"] if m["type"] == "human"] == [
            "Order #1024 is stuck",
            "What about my previous order?",
        ]
        assert c2.get("/conversations/m1?user_id=U2", headers={"X-User-Id": "U3"}).status_code == 404
        assert c2.get("/conversations/m1?user_id=U2", headers={"X-User-Id": "S1"}).status_code == 200

        r3 = c2.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "m1", "message": "It works now"})
        assert r3.json()["status"] == "resolved"


def test_stuck_order_checks_payment_and_calls_live_mock_api(tmp_path, monkeypatch):
    """Verify real HTTP calls from Support API -> Mock API when LLM skips get_payment_status."""
    mock_port = _free_port()
    support_port = _free_port()
    mock_url = f"http://127.0.0.1:{mock_port}"
    support_url = f"http://127.0.0.1:{support_port}"

    hit_paths = []

    async def recording_mock_asgi(scope, receive, send):
        if scope["type"] == "http":
            hit_paths.append((scope["method"], scope["path"]))
        await mock_api_main.app(scope, receive, send)

    monkeypatch.setattr(app_config, "MOCK_API_URL", mock_url)
    monkeypatch.setattr(app_config, "MOCK_API_TIMEOUT", 1.0)
    monkeypatch.setattr(app_config, "TICKET_DB_PATH", tmp_path / "live.db")
    monkeypatch.setattr(app_config, "LOG_PATH", tmp_path / "live_turns.jsonl")
    set_http_client(None)  # Force app.tools to use real httpx.Client against mock_url

    def classify_fn(messages):
        return Triage(
            category="payment",
            search_query="order 1024 stuck",
            says_not_fixed=False,
            says_fixed=False,
            payment_dispute=False,
        )

    def agent_fn(messages):
        sys_text = messages[0].content
        if "[Payment check for order 1024]" in sys_text:
            return AIMessage(content="Order 1024 is pending/not_synced, while payment UPI-88231024 is success (Rs 780). Is it resolved?")
        if messages[-1].type == "tool":
            # LLM tries to answer right after get_order without calling get_payment_status
            return AIMessage(content="Order 1024 is pending. Is it resolved?")
        return AIMessage(content="", tool_calls=[{"name": "get_order", "args": {"order_id": "1024"}, "id": "ord_1"}])

    support_app = create_app(
        llm_client=FakeLLM(classify_fn, agent_fn),
        db_path=tmp_path / "live.db",
        log_path=tmp_path / "live_turns.jsonl",
        search_fn=_fake_search,
        min_score_fn=lambda: 0.35,
    )

    mock_server = uvicorn.Server(uvicorn.Config(recording_mock_asgi, host="127.0.0.1", port=mock_port, log_level="error"))
    support_server = uvicorn.Server(uvicorn.Config(support_app, host="127.0.0.1", port=support_port, log_level="error"))
    t1 = threading.Thread(target=mock_server.run, daemon=True)
    t2 = threading.Thread(target=support_server.run, daemon=True)
    t1.start()
    t2.start()

    try:
        for url in (f"{mock_url}/health", f"{support_url}/health"):
            for _ in range(50):
                try:
                    if httpx.get(url, timeout=0.5, trust_env=False).status_code == 200:
                        break
                except Exception:
                    time.sleep(0.05)

        resp = httpx.post(
            f"{support_url}/chat",
            headers={"X-User-Id": "U2"},
            json={"thread_id": "stuck1", "message": "Order #1024 is stuck"},
            timeout=5.0,
            trust_env=False,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "answered"
        assert "UPI-88231024" in data["reply"]
        assert "success" in data["reply"]
        assert ("GET", "/orders/1024") in hit_paths
        assert ("GET", "/payments/1024") in hit_paths
        assert any("get_payment_status" in line for line in data["trace"])
    finally:
        support_server.should_exit = True
        mock_server.should_exit = True
        t2.join(timeout=3)
        t1.join(timeout=3)

