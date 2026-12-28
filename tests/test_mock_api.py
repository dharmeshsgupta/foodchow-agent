import socket
import threading
import time

import httpx
import pytest
import uvicorn

import app.config as app_config
import mock_api.main as mock_api_main
from app.rag import DATA
from app.tools import (
    _action_post,
    execute_refund,
    get_menu_status,
    get_order,
    get_payment_status,
    get_restaurant,
    mark_item_sold_out,
    publish_menu,
    read,
    resend_order_to_kds,
    retry_order_sync,
    send_test_print,
    set_http_client,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live_mock_api(monkeypatch):
    """Run mock_api.main.app on a real localhost uvicorn port and point app.tools at it."""
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    monkeypatch.setattr(mock_api_main, "TIMEOUT_DELAY", 0.5)
    monkeypatch.setattr(app_config, "MOCK_API_URL", base_url)
    monkeypatch.setattr(app_config, "MOCK_API_TIMEOUT", 0.15)
    monkeypatch.setattr(app_config, "RETRY_BASE_DELAY", 0.01)

    config = uvicorn.Config(mock_api_main.app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(50):
        try:
            r = httpx.get(f"{base_url}/health", timeout=0.5, trust_env=False)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.05)

    real_client = httpx.Client(base_url=base_url, timeout=0.15, trust_env=False)
    set_http_client(real_client)
    try:
        yield base_url, real_client
    finally:
        real_client.close()
        set_http_client(None)
        server.should_exit = True
        thread.join(timeout=3)


def _cfg(user_id: str):
    return {"configurable": {"user": {"id": user_id, **DATA["users"][user_id]}}}


def test_live_http_all_failure_modes_and_retry_counts(live_mock_api, monkeypatch):
    base_url, real_client = live_mock_api
    u2 = _cfg("U2")
    s1 = _cfg("S1")

    # Track exact HTTP calls hitting the real client
    calls = []
    orig_get = real_client.get
    orig_post = real_client.post

    def counted_get(url, *args, **kwargs):
        calls.append(("GET", str(url)))
        return orig_get(url, *args, **kwargs)

    def counted_post(url, *args, **kwargs):
        calls.append(("POST", str(url)))
        return orig_post(url, *args, **kwargs)

    monkeypatch.setattr(real_client, "get", counted_get)
    monkeypatch.setattr(real_client, "post", counted_post)

    # 1. All 4 read failure modes via /test/fail retry 3 times
    for mode in ("timeout", "unavailable", "invalid_json", "invalid_response"):
        calls.clear()
        httpx.post(f"{base_url}/test/fail", json={"mode": mode}, timeout=1.0, trust_env=False).raise_for_status()
        res = get_order.invoke({"order_id": "1024"}, u2)
        assert "error" in res
        assert [c for c in calls if c[0] == "GET"] == [("GET", "/orders/1024")] * 3

    # 2. Actions NEVER retry on any failure mode
    for mode in ("timeout", "unavailable", "invalid_json", "invalid_response"):
        calls.clear()
        httpx.post(f"{base_url}/test/fail", json={"mode": mode}, timeout=1.0, trust_env=False).raise_for_status()
        res = _action_post("/actions/send-test-print/P2")
        assert "error" in res
        assert [c for c in calls if c[0] == "POST"] == [("POST", "/actions/send-test-print/P2")]

    # 3. Conflict mode
    httpx.post(f"{base_url}/test/fail", json={"mode": "conflict"}, timeout=1.0, trust_env=False).raise_for_status()
    pay = get_payment_status.invoke({"order_id": "1024"}, u2)
    assert pay["conflict"] is True
    assert pay["gateway_status"] == "failed"

    # 4. Missing order and unknown restaurant (no retry, no invented data)
    httpx.post(f"{base_url}/test/fail", json={"mode": None}, timeout=1.0, trust_env=False).raise_for_status()
    calls.clear()
    assert get_order.invoke({"order_id": "9999"}, u2) == {"not_found": "9999"}
    assert get_restaurant.invoke({"restaurant_id": "R999"}, s1) == {"not_found": "R999"}
    assert len(calls) == 2


def test_live_http_reads_and_actions_roundtrip(live_mock_api):
    base_url, _ = live_mock_api
    u2 = _cfg("U2")

    menu = get_menu_status.invoke({"outlet_id": "O1"}, u2)
    assert any(i["name"] == "Paneer Tikka" and i["stock"] == "sold_out" for i in menu["items"])

    # Offline / disabled device actions fail cleanly
    assert send_test_print.invoke({"printer_id": "P1"}, u2)["status"] == "failed"
    assert retry_order_sync.invoke({"order_id": "1026"}, u2)["status"] == "failed"
    assert resend_order_to_kds.invoke({"order_id": "1026"}, u2)["status"] == "failed"

    # Online printer + menu + refund succeed over HTTP
    assert send_test_print.invoke({"printer_id": "P2"}, u2)["status"] == "success"
    assert mark_item_sold_out.invoke({"outlet_id": "O1", "item_name": "Masala Dosa"}, u2)["status"] == "success"
    assert publish_menu.invoke({"outlet_id": "O1"}, u2)["status"] == "success"
    assert execute_refund.invoke({"order_id": "1025"}, u2) == {"refunded": True, "order_id": "1025", "amount": 350}

    # /test/reset restores initial mock data
    httpx.post(f"{base_url}/test/reset", timeout=1.0, trust_env=False).raise_for_status()
    _, err = read("payments", "1025")
    assert err is None
    assert DATA["payments"]["1025"]["refunded"] is False


def test_build_models_includes_openai_backups_when_keys_present(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google")
    monkeypatch.setenv("HF_TOKEN", "fake-hf")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq")
    monkeypatch.setattr(app_config, "FORCE_BACKUP", False)

    models = app_config.build_models()
    assert [name for name, _ in models] == ["Gemini", "Groq", "Hugging Face"]
    router_models = app_config.build_models("router")
    assert [name for name, _ in router_models] == ["Groq", "Gemini", "Hugging Face"]

