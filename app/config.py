"""Configuration and LLM provider fallback setup (moved from notebook Cell 2)."""

import os
import re
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value else default


MOCK_DATA_DIR = Path(_env("FOODCHOW_DATA_DIR", str(BASE_DIR / "foodchow_mock_data")))
CHROMA_DIR = Path(_env("FOODCHOW_CHROMA_DIR", str(BASE_DIR / "chroma_db")))
TICKET_DB_PATH = Path(_env("FOODCHOW_DB_PATH", str(BASE_DIR / "foodchow.db")))
LOG_PATH = Path(_env("FOODCHOW_LOG_PATH", str(BASE_DIR / "logs" / "turns.jsonl")))
GEMINI_MODEL = _env("GEMINI_MODEL", "gemini-3.1-flash-lite")
GROQ_ROUTER_MODEL = _env("GROQ_ROUTER_MODEL", "openai/gpt-oss-20b")
GROQ_MODEL = _env("GROQ_MODEL", "openai/gpt-oss-120b")
RETRY_BASE_DELAY = float(_env("FOODCHOW_RETRY_DELAY", "0.05"))
MOCK_API_URL = _env("FOODCHOW_MOCK_API_URL", "http://127.0.0.1:8001")
MOCK_API_TIMEOUT = float(_env("FOODCHOW_MOCK_API_TIMEOUT", "2.0"))
MOCK_API_TIMEOUT_DELAY = float(_env("FOODCHOW_MOCK_API_TIMEOUT_DELAY", "5.0"))
MAX_HISTORY_MESSAGES = int(_env("FOODCHOW_MAX_HISTORY_MESSAGES", "8"))

FORCE_BACKUP = False  # set True to test the backup (Gemini is skipped)
_GEMINI_RATE_LIMITER = InMemoryRateLimiter(requests_per_second=0.2)
MODEL_COOLDOWN_SECONDS = 300.0
_COOLDOWN_UNTIL: dict[str, float] = {}
_COOLDOWN_LOCK = threading.Lock()


def clear_model_cooldowns():
    with _COOLDOWN_LOCK:
        _COOLDOWN_UNTIL.clear()


def _is_cooldown_error(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("timeout", "ratelimit", "resourceexhausted", "deadlineexceeded")):
        return True
    for attr in ("status_code", "code"):
        if getattr(exc, attr, None) in (401, 402, 403, 429, 504):
            return True
    resp = getattr(exc, "response", None)
    if getattr(resp, "status_code", None) in (401, 402, 403, 429, 504):
        return True
    msg = str(exc).lower()
    return bool(re.search(r"\b(?:401|402|403|429|504|timeout|timed out|time out|rate[_ ]?limit|too many requests)\b", msg))


def secret(name: str):
    value = os.getenv(name)
    return value if value else None


def _make_gemini():
    if not (secret("GOOGLE_API_KEY") and not FORCE_BACKUP):
        return None
    return (
        "Gemini",
        ChatGoogleGenerativeAI(
            model=_env("GEMINI_MODEL", GEMINI_MODEL),
            api_key=secret("GOOGLE_API_KEY"),
            max_retries=2,
            timeout=60,
            rate_limiter=_GEMINI_RATE_LIMITER,
        ),
    )


def _make_groq(model_name: str):
    if ChatOpenAI is None or not secret("GROQ_API_KEY"):
        return None
    return (
        "Groq",
        ChatOpenAI(
            model=model_name,
            api_key=secret("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
            max_retries=1,
            timeout=60,
        ),
    )


def _make_hf():
    if ChatOpenAI is None or not secret("HF_TOKEN"):
        return None
    return (
        "Hugging Face",
        ChatOpenAI(
            model="openai/gpt-oss-120b",
            api_key=secret("HF_TOKEN"),
            base_url="https://router.huggingface.co/v1",
            max_retries=1,
            timeout=60,
        ),
    )


def build_models(role: str = "specialist"):
    is_router = role in ("router", "classify")
    if is_router:
        candidates = [
            _make_groq(_env("GROQ_ROUTER_MODEL", GROQ_ROUTER_MODEL)),
            _make_gemini(),
            _make_hf(),
        ]
    else:
        candidates = [
            _make_gemini(),
            _make_groq(_env("GROQ_MODEL", GROQ_MODEL)),
            _make_hf(),
        ]
    models = [entry for entry in candidates if entry is not None]
    assert models, "Add GOOGLE_API_KEY, HF_TOKEN or GROQ_API_KEY in .env."
    return models


def text_only(messages):
    """Gemini adds its own fields to replies. Remove them before another provider reads the chat."""
    if isinstance(messages, str):
        return messages
    return [
        m if isinstance(m, tuple) else m.model_copy(update={"content": str(m.text), "additional_kwargs": {}})
        for m in messages
    ]


_SECRET_ENV_NAMES = ("GOOGLE_API_KEY", "HF_TOKEN", "GROQ_API_KEY", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")


def redact_secrets(text: str) -> str:
    """Mask API keys and bearer tokens before printing or logging error details."""
    cleaned = str(text or "")
    for env_name in _SECRET_ENV_NAMES:
        val = os.getenv(env_name)
        if val:
            cleaned = cleaned.replace(val, "[REDACTED]")
    cleaned = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._\-]+", r"\1[REDACTED]", cleaned)
    cleaned = re.sub(r"(?i)([?&](?:key|api_key|token)=)[^&\s'\"]+", r"\1[REDACTED]", cleaned)
    cleaned = re.sub(r"(?i)((?:api[_-]?key|token|secret)\s*[:=]\s*['\"]?)[A-Za-z0-9._\-]+", r"\1[REDACTED]", cleaned)
    cleaned = re.sub(r"\b(?:AIza[0-9A-Za-z\-_]{10,}|hf_[0-9A-Za-z]{8,}|gsk_[0-9A-Za-z]{8,}|lsv2_[0-9A-Za-z_]{8,}|sk-[0-9A-Za-z\-_]{8,})\b", "[REDACTED]", cleaned)
    return cleaned


def _model_label(name: str, model) -> str:
    model_id = getattr(model, "model_name", None) or getattr(model, "model", None)
    if isinstance(model_id, str) and model_id.strip():
        clean_id = model_id.strip().removeprefix("models/")
        return f"{name} ({clean_id})"
    return name


class AllModelsFailedError(RuntimeError):
    """Raised when every configured LLM provider fails."""


class SafeLLM:
    """Has the methods the notebook uses, and tries the models one after another."""

    def __init__(self, models):
        self.models = models
        self._lock = threading.Lock()
        self._run_traces = []

    def pop_run_traces(self) -> list[dict]:
        with self._lock:
            items = list(self._run_traces)
            self._run_traces.clear()
            return items

    def _run(self, messages, prepare):
        now = time.monotonic()
        labeled = [(_model_label(name, model), name, model) for name, model in self.models]
        with _COOLDOWN_LOCK:
            for k in [key for key, until in _COOLDOWN_UNTIL.items() if until <= now]:
                del _COOLDOWN_UNTIL[k]
            active = [(lbl, n, m) for lbl, n, m in labeled if _COOLDOWN_UNTIL.get(lbl, 0.0) <= now]

        active_labels = {lbl for lbl, _, _ in active}
        skipped = [(lbl, n, m) for lbl, n, m in labeled if lbl not in active_labels]
        # Try active models first; if all active fail (or none are active), try skipped models as last resort.
        candidates = active + skipped if active else labeled
        errors = []
        tried_active = 0

        for label, name, model in candidates:
            if active and tried_active == len(active):
                # Active models all failed; do not emit bogus cooldown skip messages for fallback retries.
                pass
            if active and tried_active < len(active):
                tried_active += 1
            try:
                sent = messages if name == "Gemini" else text_only(messages)
                reply = prepare(name, model).invoke(sent)
                if reply is None:
                    raise ValueError("empty reply")
                with _COOLDOWN_LOCK:
                    _COOLDOWN_UNTIL.pop(label, None)
                skipped_note = [f"{lbl} skipped (5m cooldown)" for lbl, _, _ in skipped] if (active and tried_active <= len(active) and label in active_labels and skipped) else []
                logged_errs = skipped_note + errors
                if logged_errs:
                    print(f"  [using {label}] {logged_errs[-1]}")
                with self._lock:
                    self._run_traces.append({"model": label, "failed": logged_errs})
                return reply
            except Exception as e:
                if _is_cooldown_error(e):
                    with _COOLDOWN_LOCK:
                        _COOLDOWN_UNTIL[label] = time.monotonic() + MODEL_COOLDOWN_SECONDS
                safe_err = redact_secrets(str(e))
                errors.append(f"{label} failed: {type(e).__name__}: {safe_err[:300]}")
        raise AllModelsFailedError(redact_secrets("All models failed:\n" + "\n".join(errors)))

    def invoke(self, messages):
        return self._run(messages, lambda name, model: model)

    def bind_tools(self, tools):
        return RunnableLambda(lambda messages: self._run(messages, lambda name, model: model.bind_tools(tools)))

    def with_structured_output(self, schema):
        def prepare(name, model):
            if name == "Gemini":
                return model.with_structured_output(schema)
            if name == "Groq":
                return model.with_structured_output(schema, method="json_schema")
            return model.with_structured_output(schema, method="function_calling")

        return RunnableLambda(lambda messages: self._run(messages, prepare))


_llm = None
_role_llms: dict[str, SafeLLM] = {}


def get_llm(role: str = "specialist"):
    if _llm is not None:
        return _llm
    key = "router" if role in ("router", "classify") else "specialist"
    if key not in _role_llms:
        _role_llms[key] = SafeLLM(build_models(key))
    return _role_llms[key]


def set_llm(custom_llm):
    global _llm
    _llm = custom_llm
    _role_llms.clear()
