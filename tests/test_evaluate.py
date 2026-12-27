import json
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
from streamlit.testing.v1 import AppTest

from app.graph import Triage
from app.main import compute_confidence, create_app
from app.rag import ARTICLES
from app.tools import TOOL_MAP
from scripts.evaluate import DEFAULT_SCENARIOS_PATH, evaluate_scenarios


class _FakeLLM:
    def __init__(self, category="pos", reply="Done."):
        self.category = category
        self.reply = reply

    def with_structured_output(self, schema):
        assert schema is Triage
        return RunnableLambda(
            lambda m: Triage(
                category=self.category,
                search_query="query",
                says_not_fixed=False,
                says_fixed=False,
                payment_dispute=False,
            )
        )

    def bind_tools(self, tools):
        return RunnableLambda(lambda m: AIMessage(content=self.reply))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_scenarios_json_schema_is_valid():
    scenarios = json.loads(DEFAULT_SCENARIOS_PATH.read_text(encoding="utf-8"))
    assert len(scenarios) >= 13
    valid_categories = {
        "pos", "kds", "printer", "online_ordering", "menu",
        "payment", "setup", "account", "account_security", "other",
    }
    for sc in scenarios:
        assert sc["expected_category"] in valid_categories
        if sc["expected_article"] is not None:
            assert sc["expected_article"] in ARTICLES
        for tool_name in sc["expected_tools"]:
            assert tool_name in TOOL_MAP
        assert isinstance(sc["expected_escalation"], bool)


def test_evaluate_script_offline_passes_all_scenarios():
    passed, total, results = evaluate_scenarios(offline=True)
    failed = [r for r in results if not r["passed"]]
    assert not failed, f"Failed scenarios: {failed}"
    assert passed == total == 18

    root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, "scripts/evaluate.py", "--offline"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Score: 18/18 (100.0%)" in proc.stdout


def test_api_returns_confidence_high_medium_low(tmp_path):
    assert compute_confidence([], 0.35) == "low"
    assert compute_confidence([{"score": 0.20}], 0.35) == "low"
    assert compute_confidence([{"score": 0.48}], 0.35) == "medium"
    assert compute_confidence([{"score": 0.85}], 0.35) == "high"

    scores = iter([0.85, 0.48, 0.20])

    def variable_search(query: str, top_n: int = 2):
        s = next(scores)
        return [{"id": "KB-POS-01", "score": s, "title": "POS", "text": "POS guide"}]

    log_file = tmp_path / "conf.jsonl"
    api = create_app(
        llm_client=_FakeLLM(),
        db_path=tmp_path / "conf.db",
        log_path=log_file,
        search_fn=variable_search,
        min_score_fn=lambda: 0.35,
    )
    with TestClient(api) as client:
        r_high = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "c1", "message": "POS sync"}).json()
        r_med = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "c2", "message": "POS sync"}).json()
        r_low = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": "c3", "message": "Random"}).json()
        assert r_high["confidence"] == "high"
        assert r_med["confidence"] == "medium"
        assert r_low["confidence"] == "low"

        conv = client.get("/conversations/c1", headers={"X-User-Id": "U2"}).json()
        assert conv["confidence"] == "high"

    logged = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert [entry["confidence"] for entry in logged] == ["high", "medium", "low"]


def test_dashboard_displays_confidence(tmp_path, monkeypatch):
    port = _free_port()
    api_url = f"http://127.0.0.1:{port}"
    monkeypatch.setenv("FOODCHOW_SUPPORT_API_URL", api_url)

    api = create_app(
        llm_client=_FakeLLM(),
        db_path=tmp_path / "ui_conf.db",
        log_path=tmp_path / "ui_conf.jsonl",
        search_fn=lambda q, top_n=2: [{"id": "KB-POS-01", "score": 0.48, "title": "POS", "text": "POS"}],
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
        at.chat_input[0].set_value("POS is slow").run()
        assert not at.exception
        assert any("Confidence: `medium`" in c.value for c in at.caption)
    finally:
        server.should_exit = True
        t.join(timeout=3)

