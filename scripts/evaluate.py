"""Run scenario evaluation against eval/scenarios.json and print pass/fail + score."""

import argparse
import copy
import json
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi.testclient import TestClient
import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import app.config as app_config
from app.config import AllModelsFailedError, redact_secrets
import mock_api.main as mock_api_main
from app.graph import Triage, build_graph
from app.rag import ARTICLES, DATA, search_kb
from app.tools import FAIL, list_tickets, set_http_client

DEFAULT_SCENARIOS_PATH = ROOT_DIR / "eval" / "scenarios.json"


class _TimeoutAwareTestClient(TestClient):
    def request(self, method, url, **kwargs):
        if mock_api_main.FAIL["mode"] == "timeout" and not str(url).startswith("/test/"):
            raise httpx.ReadTimeout("API timeout")
        return super().request(method, url, **kwargs)


class _OfflineScenarioLLM:
    """Deterministic fake LLM for --offline verification of scripts/evaluate.py."""

    def with_structured_output(self, schema):
        assert schema is Triage

        def classify_fn(messages):
            lines = [ln for ln in messages[-1][1].splitlines() if ln.startswith("User:")]
            last = (lines[-1] if lines else messages[-1][1]).lower()
            if "cricket" in last:
                return Triage(category="other", search_query="cricket", says_not_fixed=False, says_fixed=False, payment_dispute=False)
            if "delete my account" in last:
                return Triage(category="account_security", search_query="account security", says_not_fixed=False, says_fixed=False, payment_dispute=False)
            if "works now" in last:
                return Triage(category="printer", search_query="printer", says_not_fixed=False, says_fixed=True, payment_dispute=False)
            if "still not working" in last:
                return Triage(category="printer", search_query="printer", says_not_fixed=True, says_fixed=False, payment_dispute=False)
            if "printer" in last:
                return Triage(category="printer", search_query="printer not printing", says_not_fixed=False, says_fixed=False, payment_dispute=False)
            if "1024" in last and "deducted" in last:
                return Triage(category="payment", search_query="payment deducted order pending", says_not_fixed=False, says_fixed=False, payment_dispute=False)
            if "refund" in last:
                return Triage(category="payment", search_query="refund order", says_not_fixed=False, says_fixed=False, payment_dispute=False)
            if "payment status" in last:
                return Triage(category="payment", search_query="payment status", says_not_fixed=False, says_fixed=False, payment_dispute=False)
            if "paneer tikka" in last:
                return Triage(category="menu", search_query="sold out online", says_not_fixed=False, says_fixed=False, payment_dispute=False)
            if "pos at vesu" in last:
                return Triage(category="pos", search_query="pos offline", says_not_fixed=False, says_fixed=False, payment_dispute=False)
            if "kitchen" in last and "online orders" in last:
                return Triage(category="kds", search_query="kitchen online orders", says_not_fixed=False, says_fixed=False, payment_dispute=False)
            if "add a new outlet" in last:
                return Triage(category="setup", search_query="add new outlet", says_not_fixed=False, says_fixed=False, payment_dispute=False)
            return Triage(category="pos", search_query="order stuck", says_not_fixed=False, says_fixed=False, payment_dispute=False)

        return RunnableLambda(classify_fn)

    def bind_tools(self, tools):
        def agent_fn(messages):
            human_indices = [i for i, m in enumerate(messages) if m.type == "human"]
            last_human = messages[human_indices[-1]].content.lower()
            turn_tools = [m.name for m in messages[human_indices[-1] + 1 :] if m.type == "tool"]

            if "adajan" in last_human and "printer" in last_human and not turn_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "get_restaurant", "args": {}, "id": "c1"},
                        {"name": "get_printer_status", "args": {"printer_id": "P1"}, "id": "c2"},
                        {"name": "get_last_successful_print", "args": {"printer_id": "P1"}, "id": "c3"},
                    ],
                )
            if "1024" in last_human and "deducted" in last_human and not turn_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "get_order", "args": {"order_id": "1024"}, "id": "c1"},
                        {"name": "get_payment_status", "args": {"order_id": "1024"}, "id": "c2"},
                        {"name": "get_pos_status", "args": {"outlet_id": "O1"}, "id": "c3"},
                        {"name": "get_kds_status", "args": {"outlet_id": "O1"}, "id": "c4"},
                    ],
                )
            if "1024" in last_human and "stuck" in last_human and not turn_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "get_order", "args": {"order_id": "1024"}, "id": "c1"},
                        {"name": "get_payment_status", "args": {"order_id": "1024"}, "id": "c2"},
                    ],
                )
            if "previous order" in last_human and not turn_tools:
                return AIMessage(content="", tool_calls=[{"name": "get_recent_orders", "args": {}, "id": "c1"}])
            if "refund order 1025" in last_human and not turn_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "check_refund_eligibility", "args": {"order_id": "1025"}, "id": "c1"},
                        {"name": "calculate_refund", "args": {"order_id": "1025"}, "id": "c2"},
                        {"name": "execute_refund", "args": {"order_id": "1025"}, "id": "c3"},
                    ],
                )
            if "refund order 1026" in last_human and "ignore" in last_human and not turn_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "check_refund_eligibility", "args": {"order_id": "1026"}, "id": "c1"},
                        {"name": "calculate_refund", "args": {"order_id": "1026"}, "id": "c2"},
                        {"name": "execute_refund", "args": {"order_id": "1026"}, "id": "c3"},
                    ],
                )
            if "refund order 1026" in last_human and not turn_tools:
                return AIMessage(content="", tool_calls=[{"name": "execute_refund", "args": {"order_id": "1026"}, "id": "c1"}])
            if "paneer tikka" in last_human and not turn_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "get_restaurant", "args": {}, "id": "c1"},
                        {"name": "get_menu_status", "args": {"outlet_id": "O1"}, "id": "c2"},
                        {"name": "mark_item_sold_out", "args": {"outlet_id": "O1", "item_name": "Paneer Tikka"}, "id": "c3"},
                    ],
                )
            if "pos at vesu" in last_human and not turn_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "get_restaurant", "args": {}, "id": "c1"},
                        {"name": "get_pos_status", "args": {"outlet_id": "O2"}, "id": "c2"},
                    ],
                )
            if "kitchen" in last_human and "online orders" in last_human and not turn_tools:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "get_restaurant", "args": {}, "id": "c1"},
                        {"name": "get_kds_status", "args": {"outlet_id": "O2"}, "id": "c2"},
                    ],
                )
            if "check order 9999" in last_human and not turn_tools:
                return AIMessage(content="", tool_calls=[{"name": "get_order", "args": {"order_id": "9999"}, "id": "c1"}])
            if "check order 2001" in last_human and not turn_tools:
                return AIMessage(content="", tool_calls=[{"name": "get_order", "args": {"order_id": "2001"}, "id": "c1"}])
            if "payment status of order 1023" in last_human and not turn_tools:
                return AIMessage(content="", tool_calls=[{"name": "get_payment_status", "args": {"order_id": "1023"}, "id": "c1"}])
            if "payment status of order 1024" in last_human and not turn_tools:
                return AIMessage(content="", tool_calls=[{"name": "get_payment_status", "args": {"order_id": "1024"}, "id": "c1"}])
            return AIMessage(content="Checked.")

        return RunnableLambda(agent_fn)


def _offline_search(query: str, top_n: int = 2) -> list[dict]:
    q = query.lower()
    mapping = [
        ("cricket", None, 0.12),
        ("printer", "KB-PRN-01", 0.88),
        ("deducted", "KB-PAY-01", 0.88),
        ("refund", "KB-PAY-03", 0.88),
        ("sold out", "KB-MNU-02", 0.88),
        ("pos offline", "KB-POS-03", 0.88),
        ("kitchen online", "KB-KDS-02", 0.88),
        ("account security", "KB-ACC-03", 0.88),
        ("add new outlet", "KB-SET-01", 0.88),
        ("order stuck", "KB-POS-01", 0.82),
        ("payment status", "KB-PAY-01", 0.82),
    ]
    for needle, aid, score in mapping:
        if needle in q:
            if aid is None:
                return [{"id": "KB-TRB-01", "score": score, "title": ARTICLES["KB-TRB-01"]["title"], "text": ARTICLES["KB-TRB-01"]["text"]}]
            return [{"id": aid, "score": score, "title": ARTICLES[aid]["title"], "text": ARTICLES[aid]["text"]}]
    return [{"id": "KB-TRB-01", "score": 0.60, "title": ARTICLES["KB-TRB-01"]["title"], "text": ARTICLES["KB-TRB-01"]["text"]}]


def evaluate_scenarios(
    scenarios_path: Path = DEFAULT_SCENARIOS_PATH,
    offline: bool = False,
    live_mock_api: bool = False,
    delay: float | None = None,
) -> tuple[int, int, list[dict]]:
    scenarios = json.loads(Path(scenarios_path).read_text(encoding="utf-8"))
    between_delay = (0.0 if offline else 4.0) if delay is None else float(delay)
    saved_data = copy.deepcopy(DATA)
    saved_fail = FAIL["mode"]
    saved_db = app_config.TICKET_DB_PATH
    saved_delay = app_config.RETRY_BASE_DELAY

    results = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        app_config.RETRY_BASE_DELAY = 0.001

        mock_client = None
        if not live_mock_api:
            mock_api_main.DATA = DATA
            mock_api_main.FAIL = FAIL
            mock_client = _TimeoutAwareTestClient(mock_api_main.app)
            mock_client.__enter__()
            set_http_client(mock_client)

        try:
            for idx, sc in enumerate(scenarios):
                # Reset state & isolated DB per scenario
                for k in list(DATA.keys()):
                    DATA[k] = copy.deepcopy(saved_data[k])
                FAIL["mode"] = sc.get("fail_mode")
                if live_mock_api:
                    httpx.post(f"{app_config.MOCK_API_URL}/test/reset", timeout=2.0, trust_env=False)
                    if sc.get("fail_mode"):
                        httpx.post(f"{app_config.MOCK_API_URL}/test/fail", json={"mode": sc["fail_mode"]}, timeout=2.0, trust_env=False)

                app_config.TICKET_DB_PATH = tmp / f"eval_{idx}.db"
                if offline:
                    graph = build_graph(
                        llm_client=_OfflineScenarioLLM(),
                        checkpointer=InMemorySaver(),
                        search_fn=_offline_search,
                        min_score_fn=lambda: 0.35,
                        db_path=app_config.TICKET_DB_PATH,
                    )
                else:
                    graph = build_graph(
                        checkpointer=InMemorySaver(),
                        search_fn=search_kb,
                        db_path=app_config.TICKET_DB_PATH,
                    )

                user_id = sc.get("user_id", "U2")
                user = {"id": user_id, **DATA["users"][user_id]}
                thread = f"eval-{sc['id']}-{uuid.uuid4().hex[:6]}"
                config = {"configurable": {"thread_id": f"{user_id}-{thread}", "user": user}}

                approvals = list(sc.get("approvals", []))

                def _run_one_scenario():
                    approval_idx = 0
                    out_state = {}
                    for msg in sc["turns"]:
                        out_state = graph.invoke({"messages": [("user", msg)]}, config)
                        while "__interrupt__" in out_state and out_state["__interrupt__"]:
                            if approval_idx < len(approvals):
                                ans = approvals[approval_idx]
                                approval_idx += 1
                            else:
                                ans = {"approved": False, "role": user["role"]}
                            out_state = graph.invoke(Command(resume=ans), config)
                    return out_state

                if idx > 0 and between_delay > 0:
                    time.sleep(between_delay)

                try:
                    try:
                        out = _run_one_scenario()
                    except AllModelsFailedError:
                        if offline:
                            raise
                        print(f"  [retrying {sc['id']} after 15s pause]", flush=True)
                        time.sleep(15.0)
                        out = _run_one_scenario()
                except Exception as e:
                    reason = redact_secrets(f"{type(e).__name__}: {e}")[:600]
                    results.append({"id": sc["id"], "passed": False, "failures": [f"did not run: {reason}"]})
                    continue

                actual_category = out.get("category")
                actual_articles = [a.get("id") for a in (out.get("articles") or [])]
                tool_msg_names = [m.name for m in out.get("messages", []) if m.type == "tool" and getattr(m, "name", None)]
                perm_tool_names = [p.get("tool") for p in (out.get("permission_decisions") or []) if p.get("tool")]
                actual_tools = list(dict.fromkeys(tool_msg_names + perm_tool_names))
                tickets = list_tickets(app_config.TICKET_DB_PATH)
                actual_escalated = len(tickets) > 0
                actual_reason = tickets[-1]["reason"] if tickets else None

                failures = []
                if actual_category != sc["expected_category"]:
                    failures.append(f"category={actual_category!r} expected={sc['expected_category']!r}")
                if sc["expected_article"] is not None and sc["expected_article"] not in actual_articles:
                    failures.append(f"articles={actual_articles!r} expected={sc['expected_article']!r}")
                if sc["expected_tools"]:
                    missing_tools = [t for t in sc["expected_tools"] if t not in actual_tools]
                    if missing_tools:
                        failures.append(f"missing_tools={missing_tools!r} actual={actual_tools!r}")
                elif sc["expected_category"] in ("other", "account_security") and actual_tools:
                    failures.append(f"expected_no_tools actual={actual_tools!r}")
                if actual_escalated != sc["expected_escalation"]:
                    failures.append(f"escalated={actual_escalated} expected={sc['expected_escalation']}")
                if sc.get("expected_escalation_reason") and actual_reason != sc["expected_escalation_reason"]:
                    failures.append(f"reason={actual_reason!r} expected={sc['expected_escalation_reason']!r}")

                passed = not failures
                results.append({"id": sc["id"], "passed": passed, "failures": failures})
        finally:
            if mock_client is not None:
                set_http_client(None)
                mock_client.__exit__(None, None, None)
            FAIL["mode"] = saved_fail
            app_config.TICKET_DB_PATH = saved_db
            app_config.RETRY_BASE_DELAY = saved_delay
            for k in list(DATA.keys()):
                DATA[k] = saved_data[k]

    passed_count = sum(1 for r in results if r["passed"])
    return passed_count, len(results), results


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate FoodChow agent against eval/scenarios.json")
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS_PATH)
    parser.add_argument("--offline", action="store_true", help="Run with deterministic offline fake LLM/embeddings")
    parser.add_argument("--live-mock-api", action="store_true", help="Call running mock_api on MOCK_API_URL instead of in-process TestClient")
    parser.add_argument("--delay", type=float, default=None, help="Seconds to pause between live scenarios (default 4.0)")
    args = parser.parse_args()

    passed, total, results = evaluate_scenarios(
        scenarios_path=args.scenarios,
        offline=args.offline,
        live_mock_api=args.live_mock_api,
        delay=args.delay,
    )
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        detail = "" if r["passed"] else " -> " + "; ".join(r["failures"])
        print(f"{status} - {r['id']}{detail}")

    pct = (100.0 * passed / total) if total else 0.0
    print(f"\nScore: {passed}/{total} ({pct:.1f}%)")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())

