"""Configuration and LLM provider fallback setup (moved from notebook Cell 2)."""

import os
import re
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
RETRY_BASE_DELAY = float(_env("FOODCHOW_RETRY_DELAY", "0.05"))
MOCK_API_URL = _env("FOODCHOW_MOCK_API_URL", "http://127.0.0.1:8001")
MOCK_API_TIMEOUT = float(_env("FOODCHOW_MOCK_API_TIMEOUT", "2.0"))
MOCK_API_TIMEOUT_DELAY = float(_env("FOODCHOW_MOCK_API_TIMEOUT_DELAY", "5.0"))
MAX_HISTORY_MESSAGES = int(_env("FOODCHOW_MAX_HISTORY_MESSAGES", "8"))

FORCE_BACKUP = False  # set True to test the backup (Gemini is skipped)


def secret(name: str):
    value = os.getenv(name)
    return value if value else None


def build_models():
    models = []
    if secret("GOOGLE_API_KEY") and not FORCE_BACKUP:
        models.append((
            "Gemini",
            ChatGoogleGenerativeAI(
                model=GEMINI_MODEL,
                api_key=secret("GOOGLE_API_KEY"),
                max_retries=2,
                timeout=30,
                rate_limiter=InMemoryRateLimiter(requests_per_second=0.2),
            ),
        ))
    if ChatOpenAI is not None:
        for name, key, url in [
            ("Hugging Face", "HF_TOKEN", "https://router.huggingface.co/v1"),
            ("Groq", "GROQ_API_KEY", "https://api.groq.com/openai/v1"),
        ]:
            if secret(key):
                models.append((
                    name,
                    ChatOpenAI(
                        model="openai/gpt-oss-120b",
                        api_key=secret(key),
                        base_url=url,
                        max_retries=1,
                        timeout=60,
                    ),
                ))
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


class AllModelsFailedError(RuntimeError):
    """Raised when every configured LLM provider fails."""


class SafeLLM:
    """Has the methods the notebook uses, and tries the models one after another."""

    def __init__(self, models):
        self.models = models

    def _run(self, messages, prepare):
        errors = []
        for name, model in self.models:
            try:
                sent = messages if name == "Gemini" else text_only(messages)
                reply = prepare(name, model).invoke(sent)
                if reply is None:
                    raise ValueError("empty reply")
                if errors:
                    print(f"  [using {name}] {errors[-1]}")
                return reply
            except Exception as e:
                safe_err = redact_secrets(str(e))
                errors.append(f"{name} failed: {type(e).__name__}: {safe_err[:300]}")
        raise AllModelsFailedError("All models failed:\n" + "\n".join(errors))

    def invoke(self, messages):
        return self._run(messages, lambda name, model: model)

    def bind_tools(self, tools):
        return RunnableLambda(lambda messages: self._run(messages, lambda name, model: model.bind_tools(tools)))

    def with_structured_output(self, schema):
        def prepare(name, model):
            if name == "Gemini":
                return model.with_structured_output(schema)
            return model.with_structured_output(schema, method="function_calling")

        return RunnableLambda(lambda messages: self._run(messages, prepare))


_llm = None


def get_llm():
    global _llm
    if _llm is None:
        _llm = SafeLLM(build_models())
    return _llm


def set_llm(custom_llm):
    global _llm
    _llm = custom_llm
