import os

import pytest
from langchain_core.messages import AIMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

import app.config as app_config
from app.config import SafeLLM
from app.graph import Triage, build_graph
from app.rag import DATA


def test_router_and_specialist_model_orders_and_rate_limiter(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google")
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq")
    monkeypatch.setenv("HF_TOKEN", "fake-hf")
    monkeypatch.setenv("GROQ_ROUTER_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(app_config, "FORCE_BACKUP", False)

    router_models = app_config.build_models("router")
    assert [name for name, _ in router_models] == ["Groq", "Gemini", "Hugging Face"]
    assert router_models[0][1].model_name == "openai/gpt-oss-20b"
    assert isinstance(router_models[1][1].rate_limiter, InMemoryRateLimiter)
    assert router_models[1][1].rate_limiter.requests_per_second == 0.2
    assert router_models[2][1].model_name == "openai/gpt-oss-120b"

    for spec in ("specialist", "devices", "ordering", "payments", "account"):
        spec_models = app_config.build_models(spec)
        assert [name for name, _ in spec_models] == ["Gemini", "Groq", "Hugging Face"]
        assert isinstance(spec_models[0][1].rate_limiter, InMemoryRateLimiter)
        assert spec_models[0][1].rate_limiter.requests_per_second == 0.2
        assert spec_models[1][1].model_name == "openai/gpt-oss-120b"
        assert spec_models[2][1].model_name == "openai/gpt-oss-120b"


def test_missing_key_skips_provider_cleanly(monkeypatch):
    monkeypatch.setattr(app_config, "FORCE_BACKUP", False)

    # Missing GROQ_API_KEY -> Groq skipped cleanly
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google")
    monkeypatch.setenv("HF_TOKEN", "fake-hf")
    assert [n for n, _ in app_config.build_models("router")] == ["Gemini", "Hugging Face"]
    assert [n for n, _ in app_config.build_models("specialist")] == ["Gemini", "Hugging Face"]

    # Missing GOOGLE_API_KEY -> Gemini skipped cleanly
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq")
    assert [n for n, _ in app_config.build_models("router")] == ["Groq", "Hugging Face"]
    assert [n for n, _ in app_config.build_models("specialist")] == ["Groq", "Hugging Face"]

    # Missing HF_TOKEN -> Hugging Face skipped cleanly
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert [n for n, _ in app_config.build_models("router")] == ["Groq", "Gemini"]
    assert [n for n, _ in app_config.build_models("specialist")] == ["Gemini", "Groq"]

    # All keys missing -> clear assertion
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(AssertionError, match="Add GOOGLE_API_KEY"):
        app_config.build_models("router")


def test_fallback_and_trace_logs_winner_and_failed_without_keys(monkeypatch):
    fake_groq_key = "gsk_superSecretGroq999"
    fake_google_key = "AIzaSySuperSecretGemini111"
    monkeypatch.setenv("GROQ_API_KEY", fake_groq_key)
    monkeypatch.setenv("GOOGLE_API_KEY", fake_google_key)

    class _FailStub:
        def __init__(self, model_name, exc):
            self.model_name = model_name
            self.exc = exc

        def invoke(self, m):
            raise self.exc

        def bind_tools(self, tools):
            return self

        def with_structured_output(self, schema, **kwargs):
            return self

    class _RouterWinner:
        model = "gemini-3.1-flash-lite"

        def with_structured_output(self, schema):
            return RunnableLambda(
                lambda m: Triage(
                    category="printer",
                    search_query="printer offline",
                    says_not_fixed=False,
                    says_fixed=False,
                    payment_dispute=False,
                )
            )

    class _SpecWinner:
        model_name = "openai/gpt-oss-120b"

        def bind_tools(self, tools):
            return RunnableLambda(lambda m: AIMessage(content="Checked printer P1. Is it resolved?"))

    router_llm = SafeLLM([
        ("Groq", _FailStub("openai/gpt-oss-20b", RuntimeError(f"429 rate limit Bearer {fake_groq_key}"))),
        ("Gemini", _RouterWinner()),
    ])
    spec_llm = SafeLLM([
        ("Gemini", _FailStub("gemini-3.1-flash-lite", TimeoutError(f"timeout at ?key={fake_google_key}"))),
        ("Groq", _SpecWinner()),
    ])

    monkeypatch.setattr(app_config, "_llm", None)
    monkeypatch.setattr(app_config, "_role_llms", {"router": router_llm, "specialist": spec_llm})
    try:
        g = build_graph(
            llm_client=None,
            checkpointer=InMemorySaver(),
            search_fn=lambda q, top_n=2: [{"id": "KB-PRN-01", "score": 0.9, "title": "Printer", "text": "Check printer."}],
            min_score_fn=lambda: 0.35,
        )
        res = g.invoke(
            {"messages": [("user", "My printer is offline")]},
            {"configurable": {"thread_id": "U2-mllm", "user": {"id": "U2", **DATA["users"]["U2"]}}},
        )
        trace_text = "\n".join(res["trace"])
        assert "model(classify): Gemini (gemini-3.1-flash-lite) | failed before: Groq (openai/gpt-oss-20b) failed: RuntimeError" in trace_text
        assert "model(devices): Groq (openai/gpt-oss-120b) | failed before: Gemini (gemini-3.1-flash-lite) failed: TimeoutError" in trace_text
        assert "[REDACTED]" in trace_text
        assert fake_groq_key not in trace_text
        assert fake_google_key not in trace_text
    finally:
        app_config.set_llm(None)


def test_build_graph_fake_llm_client_used_for_all_roles():
    seen = {"router_calls": 0, "specialist_calls": 0}
    categories = {
        "printer question": "printer",
        "menu question": "menu",
        "payment question": "payment",
        "setup question": "setup",
    }

    class _AllRoleFakeLLM:
        def with_structured_output(self, schema):
            def _classify(messages):
                seen["router_calls"] += 1
                text = messages[-1][1].lower()
                cat = next(v for k, v in categories.items() if k in text)
                return Triage(category=cat, search_query=cat, says_not_fixed=False, says_fixed=False, payment_dispute=False)

            return RunnableLambda(_classify)

        def bind_tools(self, tools):
            def _reply(messages):
                seen["specialist_calls"] += 1
                return AIMessage(content="Handled by fake client. Is it resolved?")

            return RunnableLambda(_reply)

    g = build_graph(
        llm_client=_AllRoleFakeLLM(),
        checkpointer=InMemorySaver(),
        search_fn=lambda q, top_n=2: [{"id": "KB-POS-01", "score": 0.9, "title": "Guide", "text": "Guide."}],
        min_score_fn=lambda: 0.35,
    )
    for idx, (prompt, expected_spec) in enumerate([
        ("printer question", "devices"),
        ("menu question", "ordering"),
        ("payment question", "payments"),
        ("setup question", "account"),
    ]):
        res = g.invoke(
            {"messages": [("user", prompt)]},
            {"configurable": {"thread_id": f"U2-all-{idx}", "user": {"id": "U2", **DATA["users"]["U2"]}}},
        )
        assert res["specialist"] == expected_spec
        assert any(ln.startswith("model(classify): _AllRoleFakeLLM") for ln in res["trace"])
        assert any(ln.startswith(f"model({expected_spec}): _AllRoleFakeLLM") for ln in res["trace"])

    assert seen == {"router_calls": 4, "specialist_calls": 4}


def test_kds_routing_ordering_tools_and_receive_online_orders_first():
    from app.graph import SPECIALIST_TOOLS

    ordering_names = {t.name for t in SPECIALIST_TOOLS["ordering"]}
    assert {"get_kds_status", "get_pos_status"} <= ordering_names

    class _MisclassifyingKdsLLM:
        def with_structured_output(self, schema):
            # Model mistakenly guesses online_ordering -> code must override to kds
            return RunnableLambda(
                lambda m: Triage(
                    category="online_ordering",
                    search_query="kitchen not receiving online orders",
                    says_not_fixed=False,
                    says_fixed=False,
                    payment_dispute=False,
                )
            )

        def bind_tools(self, tools):
            def _run(messages):
                if any(m.type == "tool" for m in messages):
                    # Deliberately omit receive_online_orders=false from the beginning
                    return AIMessage(content="Please ask support to turn it on. Is it resolved?")
                return AIMessage(content="", tool_calls=[{"name": "get_kds_status", "args": {"outlet_id": "O2"}, "id": "k1"}])

            return RunnableLambda(_run)

    g = build_graph(
        llm_client=_MisclassifyingKdsLLM(),
        checkpointer=InMemorySaver(),
        search_fn=lambda q, top_n=2: [{"id": "KB-KDS-02", "score": 0.9, "title": "KDS", "text": "Check KDS."}],
        min_score_fn=lambda: 0.35,
    )
    res = g.invoke(
        {"messages": [("user", "The Vesu kitchen is not receiving online orders")]},
        {"configurable": {"thread_id": "U2-kds-fix", "user": {"id": "U2", **DATA["users"]["U2"]}}},
    )
    assert res["category"] == "kds"
    assert res["specialist"] == "devices"
    reply = res["messages"][-1].text
    first_line = reply.splitlines()[0].lower()
    assert "receive_online_orders" in first_line
    assert "false" in first_line


def test_groq_with_structured_output_uses_json_schema():
    seen_methods = {}

    class _StubModel:
        def __init__(self, key):
            self.key = key
            self.model_name = f"m-{key}"

        def with_structured_output(self, schema, **kwargs):
            seen_methods[self.key] = kwargs.get("method", "__default__")
            if self.key != "hf":
                return RunnableLambda(lambda m: (_ for _ in ()).throw(RuntimeError("try next")))
            return RunnableLambda(
                lambda m: Triage(
                    category="pos",
                    search_query="pos",
                    says_not_fixed=False,
                    says_fixed=False,
                    payment_dispute=False,
                )
            )

    safe = SafeLLM([
        ("Groq", _StubModel("groq")),
        ("Gemini", _StubModel("gemini")),
        ("Hugging Face", _StubModel("hf")),
    ])
    res = safe.with_structured_output(Triage).invoke([("human", "POS offline")])
    assert res.category == "pos"
    assert seen_methods == {
        "groq": "json_schema",
        "gemini": "__default__",
        "hf": "function_calling",
    }


def test_backend_failure_fixed_message_en_hi_gu_no_model_text_and_low_confidence(tmp_path):
    from fastapi.testclient import TestClient
    from app.graph import BACKEND_FAILURE_MESSAGES
    from app.main import create_app
    from app.tools import FAIL

    FAIL["mode"] = "unavailable"

    class _BFLLM:
        def with_structured_output(self, schema):
            return RunnableLambda(
                lambda m: Triage(
                    category="pos",
                    search_query="order stuck",
                    says_not_fixed=False,
                    says_fixed=False,
                    payment_dispute=False,
                )
            )

        def bind_tools(self, tools):
            def _run(messages):
                if any(m.type == "tool" for m in messages):
                    return AIMessage(content="THIS MODEL TEXT MUST NOT APPEAR")
                return AIMessage(content="", tool_calls=[{"name": "get_order", "args": {"order_id": "1024"}, "id": "bf1"}])

            return RunnableLambda(_run)

    api = create_app(
        llm_client=_BFLLM(),
        db_path=tmp_path / "bf.db",
        log_path=tmp_path / "bf.jsonl",
        search_fn=lambda q, top_n=2: [{"id": "KB-POS-01", "score": 0.95, "title": "POS", "text": "POS."}],
        min_score_fn=lambda: 0.35,
    )
    with TestClient(api) as client:
        for tid, msg, lang in [
            ("bf_en", "Check order 1024", "en"),
            ("bf_hi", "मेरा ऑर्डर 1024 चेक करें", "hi"),
            ("bf_gu", "મારો ઓર્ડર 1024 તપાસો", "gu"),
        ]:
            body = client.post("/chat", headers={"X-User-Id": "U2"}, json={"thread_id": tid, "message": msg}).json()
            assert body["status"] == "escalated"
            assert body["confidence"] == "low"
            assert "THIS MODEL TEXT MUST NOT APPEAR" not in body["reply"]
            assert body["reply"].startswith(BACKEND_FAILURE_MESSAGES[lang])
            assert body["ticket_id"] in body["reply"]


def test_cooldown_skips_model_5_minutes_on_timeout_504_429_and_try_all_if_all_skipped(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(app_config.time, "monotonic", lambda: now[0])
    app_config.clear_model_cooldowns()

    calls = {"m1": 0, "m2": 0}
    behavior = {"m1": "429", "m2": "ok"}

    class _CooldownStub:
        def __init__(self, key, model_name):
            self.key = key
            self.model_name = model_name

        def invoke(self, m):
            calls[self.key] += 1
            mode = behavior[self.key]
            if mode == "429":
                raise RuntimeError("HTTP 429 rate limit exceeded")
            if mode == "timeout":
                raise TimeoutError("Read timed out")
            if mode == "504":
                raise RuntimeError("504 Gateway Timeout")
            return AIMessage(content=f"ok from {self.key}")

    safe = SafeLLM([
        ("Groq", _CooldownStub("m1", "model-1")),
        ("Gemini", _CooldownStub("m2", "model-2")),
    ])

    # 1. m1 returns 429 -> falls back to m2
    assert safe.invoke([("human", "hi")]).text == "ok from m2"
    assert calls == {"m1": 1, "m2": 1}

    # 2. Within 5 minutes (100s later), m1 is skipped completely
    now[0] = 1100.0
    assert safe.invoke([("human", "hi")]).text == "ok from m2"
    assert calls == {"m1": 1, "m2": 2}

    # 3. After 5 minutes (301s total elapsed), m1 is tried again
    now[0] = 1301.0
    behavior["m1"] = "ok"
    assert safe.invoke([("human", "hi")]).text == "ok from m1"
    assert calls == {"m1": 2, "m2": 2}

    # 4. Both hit timeout and 504 -> both enter cooldown
    behavior["m1"] = "timeout"
    behavior["m2"] = "504"
    with pytest.raises(app_config.AllModelsFailedError):
        safe.invoke([("human", "hi")])
    assert calls == {"m1": 3, "m2": 3}

    # 5. Next call while BOTH are skipped -> try all anyway (so recovery succeeds)
    now[0] = 1350.0
    behavior["m1"] = "ok"
    assert safe.invoke([("human", "hi")]).text == "ok from m1"
    assert calls == {"m1": 4, "m2": 3}

    # 6. If active provider (e.g. HF 402) fails while others are in cooldown, still retry skipped models cleanly
    app_config.clear_model_cooldowns()
    state_flags = {"groq": "429", "gemini": "timeout", "hf": "402"}

    class _ThreeStub:
        def __init__(self, key):
            self.key = key
            self.model_name = key

        def invoke(self, m):
            mode = state_flags[self.key]
            if mode == "429":
                raise RuntimeError("429 RPD")
            if mode == "timeout":
                raise TimeoutError("ReadTimeout")
            if mode == "402":
                raise RuntimeError("Error code: 402")
            return AIMessage(content=f"recovered {self.key}")

    safe3 = SafeLLM([("Groq", _ThreeStub("groq")), ("Gemini", _ThreeStub("gemini")), ("Hugging Face", _ThreeStub("hf"))])
    with pytest.raises(app_config.AllModelsFailedError):
        safe3.invoke([("human", "hi")])
    # Now Gemini recovers -> even if HF tries active/cooldown, Gemini recovers immediately without waiting 5m
    state_flags["gemini"] = "ok"
    assert safe3.invoke([("human", "hi")]).text == "recovered gemini"


