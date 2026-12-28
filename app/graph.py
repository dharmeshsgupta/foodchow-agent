"""LangGraph support agent (moved from notebook Cells 10-11)."""

import json
import operator
import re
import sqlite3
from pathlib import Path
from typing import Annotated, Literal

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

import app.config as app_config
from app.config import get_llm, redact_secrets
from app.permissions import check_permission
from app.rag import DATA, get_min_score, search_kb
from app.tools import (
    TOOL_MAP,
    TOOLS,
    calculate_refund,
    can_see,
    check_refund_eligibility,
    create_support_ticket,
    current_user,
    execute_refund,
    get_kds_status,
    get_last_successful_print,
    get_menu_status,
    get_order,
    get_order_status,
    get_outlet,
    get_payment_status,
    get_pos_status,
    get_printer_status,
    get_recent_orders,
    get_restaurant,
    make_ticket,
    mark_item_sold_out,
    publish_menu,
    resend_order_to_kds,
    retry_order_sync,
    send_test_print,
)


class Triage(BaseModel):
    category: Literal[
        "pos",
        "kds",
        "printer",
        "online_ordering",
        "menu",
        "payment",
        "setup",
        "account",
        "account_security",
        "other",
    ] = Field(
        description=(
            "'other' = not about FoodChow restaurant software. Orders, bills and refunds are FoodChow topics. "
            "Any kitchen screen / KDS / kitchen not receiving online orders problem MUST be 'kds' (never 'online_ordering'). "
            "Checking an order number (unless asking about payment/refund) or a stuck/pending order MUST be 'pos'. "
            "A sold-out item still showing online or available MUST be 'menu'. "
            "Refund requests are always 'payment', never 'online_ordering'. "
            "'account_security' = hacked account, unknown login, or account deletion. "
            "A short follow-up keeps the earlier topic."
        )
    )
    search_query: str = Field(description="One standalone search query that uses the chat history")
    says_not_fixed: bool = Field(description="The user says an earlier solution did not work")
    says_fixed: bool = Field(description="The user says the problem is solved and asks for nothing else")
    payment_dispute: bool = Field(
        description=(
            "True ONLY when the user says a charge is wrong (charged twice, duplicate charge, or wrong amount). "
            "A refund request (e.g. 'I want my money back', 'refund order') or 'money deducted but order not confirmed' "
            "is NOT a dispute (set False)."
        )
    )
    language: Literal["en", "hi", "gu"] = Field(
        default="en",
        description="Language of the LAST user message: 'en' (English), 'hi' (Hindi), or 'gu' (Gujarati).",
    )


class State(MessagesState):
    category: str
    specialist: str
    language: str
    says_fixed: bool
    articles: list
    trace: Annotated[list, operator.add]
    permission_decisions: Annotated[list, operator.add]
    token_usage: Annotated[list, operator.add]
    failed_attempts: int
    weak_turns: int
    escalate_reason: str
    tickets: dict


CATEGORY_TO_SPECIALIST = {
    "pos": "devices",
    "kds": "devices",
    "printer": "devices",
    "online_ordering": "ordering",
    "menu": "ordering",
    "payment": "payments",
    "setup": "account",
    "account": "account",
}

SPECIALIST_TOOLS = {
    "devices": [
        get_restaurant,
        get_outlet,
        get_printer_status,
        get_last_successful_print,
        get_kds_status,
        get_pos_status,
        get_order,
        get_order_status,
        get_recent_orders,
        send_test_print,
        retry_order_sync,
        resend_order_to_kds,
        create_support_ticket,
    ],
    "ordering": [
        get_restaurant,
        get_outlet,
        get_menu_status,
        get_kds_status,
        get_pos_status,
        get_order,
        get_order_status,
        get_recent_orders,
        publish_menu,
        mark_item_sold_out,
        create_support_ticket,
    ],
    "payments": [
        get_restaurant,
        get_order,
        get_order_status,
        get_payment_status,
        get_pos_status,
        get_kds_status,
        get_recent_orders,
        retry_order_sync,
        check_refund_eligibility,
        calculate_refund,
        execute_refund,
        create_support_ticket,
    ],
    "account": [
        get_restaurant,
        get_outlet,
        create_support_ticket,
    ],
}

SPECIALIST_PROMPTS = {
    "devices": (
        "You are the FoodChow Devices specialist (POS, KDS, printers). "
        "Check restaurant/outlet IDs first if unclear, then inspect device or order sync status before answering. "
        "Never claim a test print, sync, or KDS resend succeeded unless the tool returned success."
    ),
    "ordering": (
        "You are the FoodChow Ordering & Menu specialist (online ordering, menu items, stock, prices). "
        "Check outlet, menu, KDS, or POS status before answering; use publish_menu or mark_item_sold_out when needed."
    ),
    "payments": (
        "You are the FoodChow Payments & Refunds specialist. "
        "If payment was deducted/successful but order is stuck/pending/not confirmed, check order, payment, POS, and KDS, compare them, and offer retry_order_sync. "
        "For refunds: call check_refund_eligibility, calculate_refund, then execute_refund (system handles approval)."
    ),
    "account": (
        "You are the FoodChow Setup & Account specialist (new outlet setup, printer setup, password reset, restaurant details). "
        "Answer from the help articles and restaurant/outlet records."
    ),
}


def trim_messages_at_user_boundary(messages: list, max_messages: int = 8) -> list:
    """Keep up to max_messages earlier user messages and final answers (no tool calls), plus the full current turn."""
    human_indices = [i for i, m in enumerate(messages) if getattr(m, "type", None) == "human"]
    if not human_indices:
        clean = [
            m
            for m in messages
            if getattr(m, "type", None) == "human"
            or (getattr(m, "type", None) == "ai" and not getattr(m, "tool_calls", None))
        ]
        return clean[-max_messages:] if max_messages > 0 else []

    current_start = human_indices[-1]
    earlier_clean = [
        m
        for m in messages[:current_start]
        if getattr(m, "type", None) == "human"
        or (getattr(m, "type", None) == "ai" and not getattr(m, "tool_calls", None))
    ]
    if max_messages <= 0:
        kept_earlier = []
    elif len(earlier_clean) <= max_messages:
        kept_earlier = earlier_clean
    else:
        tail = earlier_clean[-max_messages:]
        first_h = next((i for i, m in enumerate(tail) if getattr(m, "type", None) == "human"), None)
        kept_earlier = tail[first_h:] if first_h is not None else []
    return kept_earlier + list(messages[current_start:])


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _messages_char_text(messages) -> str:
    parts = []
    for m in messages:
        if isinstance(m, tuple):
            parts.append(str(m[1]))
        else:
            parts.append(str(getattr(m, "text", None) or getattr(m, "content", "")))
            if getattr(m, "tool_calls", None):
                parts.append(json.dumps(m.tool_calls))
    return "\n".join(parts)


def extract_token_usage(reply, sent_messages, extra_tools=None) -> dict:
    """Read real provider usage_metadata/response_metadata when present; estimate otherwise."""
    usage = getattr(reply, "usage_metadata", None)
    if isinstance(usage, dict) and (usage.get("input_tokens") or usage.get("output_tokens")):
        inp = int(usage.get("input_tokens", 0))
        out = int(usage.get("output_tokens", 0))
        tot = int(usage.get("total_tokens", inp + out))
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot, "estimated": False}

    resp_meta = getattr(reply, "response_metadata", None) or {}
    tok_meta = resp_meta.get("token_usage") or resp_meta.get("usage_metadata") or {}
    if isinstance(tok_meta, dict) and (tok_meta.get("prompt_tokens") or tok_meta.get("completion_tokens")):
        inp = int(tok_meta.get("prompt_tokens", 0))
        out = int(tok_meta.get("completion_tokens", 0))
        tot = int(tok_meta.get("total_tokens", inp + out))
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot, "estimated": False}

    tool_schema_chars = sum(len(t.name) + len(t.description or "") for t in (extra_tools or []))
    inp = estimate_tokens(_messages_char_text(sent_messages)) + (tool_schema_chars // 4)
    out_text = (
        reply.model_dump_json()
        if hasattr(reply, "model_dump_json") and not hasattr(reply, "type")
        else _messages_char_text([reply])
    )
    out = max(1, estimate_tokens(out_text))
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out, "estimated": True}


def get_sqlite_checkpointer(db_path: Path | str | None = None) -> SqliteSaver:
    path = Path(db_path) if db_path is not None else app_config.TICKET_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def _find_order_missing_payment(messages) -> str | None:
    """Return an order_id that needs get_payment_status called in code (stuck order or explicit payment query)."""
    human_indices = [i for i, m in enumerate(messages) if m.type == "human"]
    if not human_indices:
        return None
    start = human_indices[-1]
    user_text = str(messages[start].text).lower()
    user_mentions_stuck = any(w in user_text for w in ("stuck", "pending", "not confirmed", "unconfirmed"))
    user_asks_payment = _is_payment_query(messages) and not _user_asked_for_refund(messages)

    candidate_orders = list(re.findall(r"\b\d{4}\b", user_text)) if user_asks_payment else []
    payment_checked = set()
    for m in messages[start + 1 :]:
        if m.type != "tool":
            continue
        try:
            payload = json.loads(m.content) if isinstance(m.content, str) else {}
        except Exception:
            payload = {}
        if not isinstance(payload, dict):
            continue
        if m.name == "get_payment_status":
            oid = payload.get("order_id") or payload.get("not_found")
            if oid:
                payment_checked.add(str(oid))
            continue
        if "error" in payload or "not_found" in payload:
            continue
        oid = payload.get("order_id")
        if m.name in ("get_order", "get_order_status") and oid:
            if (
                user_asks_payment
                or payload.get("status") in ("pending", "failed")
                or payload.get("sync_status") == "not_synced"
                or user_mentions_stuck
            ):
                candidate_orders.append(str(oid))

    for oid in candidate_orders:
        if oid not in payment_checked:
            return oid
    return None


_DISPUTE_KEYWORDS = (
    "twice",
    "double",
    "2 times",
    "two times",
    "duplicate",
    "wrong amount",
    "overcharg",
    "extra charge",
    "unauthorized",
    "charged wrong",
    "incorrect amount",
    "dispute",
)

_HUMAN_REQUEST_KEYWORDS = (
    "human",
    "support agent",
    "support team",
    "support person",
    "customer support",
    "customer care",
    "real person",
    "representative",
    "talk to someone",
    "speak to someone",
    "talk to a person",
    "speak to a person",
    "transfer me",
    "create a ticket",
    "open a ticket",
    "raise a ticket",
    "make a ticket",
    "support ticket",
    "log a ticket",
    "connect me to",
    "escalate",
    "ticket",
    "मानव",
    "इंसान",
    "सपोर्ट टीम",
    "टिकट",
    "માણસ",
    "સપોર્ટ ટીમ",
    "ટિકિટ",
)

OFFTOPIC_MESSAGES = {
    "en": (
        "I can only help with FoodChow restaurant support: POS, KDS, printers, "
        "online ordering, payments, menu, setup and accounts."
    ),
    "hi": (
        "मैं केवल FoodChow रेस्टोरेंट सहायता में मदद कर सकता हूँ: POS, KDS, प्रिंटर, "
        "ऑनलाइन ऑर्डरिंग, पेमेंट, मेनू, सेटअप और अकाउंट्स।"
    ),
    "gu": (
        "હું ફક્ત FoodChow રેસ્ટોરન્ટ સપોર્ટમાં જ મદદ કરી શકું છું: POS, KDS, પ્રિન્ટર, "
        "ઓનલાઈન ઓર્ડરિંગ, પેમેન્ટ્સ, મેનુ, સેટઅપ અને એકાઉન્ટ્સ."
    ),
}

CLOSE_MESSAGES = {
    "en": "Glad it is resolved. I am closing this chat.",
    "hi": "खुशी हुई कि समस्या हल हो गई। मैं यह चैट बंद कर रहा हूँ।",
    "gu": "આનંદ થયો કે સમસ્યા ઉકેલાઈ ગઈ છે. હું આ ચેટ બંધ કરી રહ્યો છું.",
}

TICKET_NOTE_TEMPLATES = {
    "en": "I have passed this to FoodChow support. Ticket {ticket_id} ({reason}).",
    "hi": "मैंने इसे FoodChow सपोर्ट टीम को भेज दिया है। टिकट {ticket_id} ({reason})।",
    "gu": "મેં આ FoodChow સપોર્ટ ટીમને મોકલી દીધું છે. ટિકિટ {ticket_id} ({reason}).",
}

BACKEND_FAILURE_MESSAGES = {
    "en": "I could not reach the FoodChow system, so I could not complete this check.",
    "hi": "मैं FoodChow सिस्टम तक नहीं पहुँच सका, इसलिए मैं यह जाँच पूरी नहीं कर सका।",
    "gu": "હું FoodChow સિસ્ટમ સુધી પહોંચી શક્યો નહીં, તેથી હું આ તપાસ પૂરી કરી શક્યો નહીં.",
}

KDS_ONLINE_OFF_FIRST_SENTENCES = {
    "en": "Kitchen display (KDS) has receive_online_orders set to false, so the kitchen is not receiving online orders.",
    "hi": "किचन डिस्प्ले (KDS) में receive_online_orders बंद (false) है, इसलिए किचन को ऑनलाइन ऑर्डर नहीं मिल रहे हैं।",
    "gu": "કિચન ડિસ્પ્લે (KDS) માં receive_online_orders બંધ (false) છે, તેથી કિચનને ઓનલાઈન ઓર્ડર મળી રહ્યા નથી.",
}


def detect_language(text: str, model_lang: str = "en", fallback: str = "en") -> str:
    for ch in text:
        code = ord(ch)
        if 0x0900 <= code <= 0x097F:
            return "hi"
        if 0x0A80 <= code <= 0x0AFF:
            return "gu"
    if model_lang in ("hi", "gu"):
        return model_lang
    lower = text.lower()
    words = set(re.findall(r"[a-z]+", lower))
    if words & {"nathi", "chhe", "maru", "tamaro", "kem", "shu"}:
        return "gu"
    if words & {"nahi", "karo", "kaise", "mera", "hamara", "kaam", "kya"}:
        return "hi"
    return fallback if fallback in ("en", "hi", "gu") else "en"


def _last_human_text(messages) -> str:
    for m in reversed(messages):
        if m.type == "human":
            return str(m.text)
    return ""


def _user_asked_for_human(messages) -> bool:
    text = _last_human_text(messages).lower()
    return any(kw in text for kw in _HUMAN_REQUEST_KEYWORDS)


def _user_asked_for_refund(messages) -> bool:
    text = _last_human_text(messages).lower()
    return any(k in text for k in ("refund", "money back", "रिफंड", "पैसे वापस", "રિफંડ", "પૈસા પાછા"))


def _is_payment_query(messages) -> bool:
    text = _last_human_text(messages).lower()
    return any(
        k in text
        for k in (
            "payment",
            "paid",
            "refund",
            "money back",
            "deducted",
            "charged",
            "dispute",
            "transaction",
            "txn",
            "upi",
            "razorpay",
            "payu",
            "wrong amount",
            "पेमेंट",
            "भुगतान",
            "रिफंड",
            "પેમેન્ટ",
            "રિફંડ",
        )
    )


def _is_sold_out_online_issue(messages) -> bool:
    text = _last_human_text(messages).lower()
    has_sold_out = any(k in text for k in ("sold out", "sold_out", "out of stock"))
    has_online_or_menu = any(k in text for k in ("online", "available", "menu", "order", "showing", "shows"))
    return has_sold_out and has_online_or_menu


def _is_order_check_or_stuck(messages) -> bool:
    text = _last_human_text(messages).lower()
    if any(k in text for k in ("printer", "प्रिंटर", "પ્રિન્ટર")):
        return False
    if "stuck" in text:
        return True
    if "previous order" in text or "last order" in text:
        return True
    if re.search(r"\border\s*#?\s*\d{4}\b", text):
        return True
    if re.search(r"\b\d{4}\b", text) and "order" in text:
        return True
    return False


def _is_kds_issue(messages) -> bool:
    text = _last_human_text(messages).lower()
    if "printer" in text or "प्रिंटर" in text or "પ્રિન્ટર" in text:
        return False
    if any(k in text for k in ("kds", "kitchen screen", "kitchen display", "किचन स्क्रीन", "કિચન સ્ક્રીન")):
        return True
    if any(k in text for k in ("kitchen", "किचन", "રસોડ", "કિચન")):
        return any(k in text for k in ("order", "orders", "receiv", "online", "appear", "ऑर्डर", "ઓર્ડર"))
    return False


def _kds_online_orders_disabled(messages) -> bool:
    human_indices = [i for i, m in enumerate(messages) if getattr(m, "type", None) == "human"]
    start = human_indices[-1] + 1 if human_indices else 0
    for m in messages[start:]:
        if getattr(m, "type", None) != "tool":
            continue
        try:
            payload = json.loads(m.content) if isinstance(m.content, str) else {}
        except Exception:
            payload = {}
        if isinstance(payload, dict) and payload.get("receive_online_orders") is False:
            return True
    return False


def _ensure_kds_disabled_first(reply, lang: str):
    text = str(getattr(reply, "text", "") or "").strip()
    first_sentence = re.split(r"(?<=[.!?।])\s+|\n", text, maxsplit=1)[0].lower() if text else ""
    if "receive_online_orders" in first_sentence and "false" in first_sentence:
        return reply
    prefix = KDS_ONLINE_OFF_FIRST_SENTENCES.get(lang, KDS_ONLINE_OFF_FIRST_SENTENCES["en"])
    new_content = f"{prefix}\n\n{text}" if text else prefix
    return AIMessage(
        content=new_content,
        id=getattr(reply, "id", None),
        usage_metadata=getattr(reply, "usage_metadata", None),
        response_metadata=getattr(reply, "response_metadata", None) or {},
    )


def _find_eligible_unexecuted_refund(messages) -> str | None:
    """If user asked for a refund, check_refund_eligibility was eligible, and execute_refund was not called in this turn, return order_id."""
    if not _user_asked_for_refund(messages):
        return None
    human_indices = [i for i, m in enumerate(messages) if m.type == "human"]
    if not human_indices:
        return None
    start = human_indices[-1]
    eligible_oid = None
    for m in messages[start + 1 :]:
        if m.type == "ai" and any(c.get("name") == "execute_refund" for c in (getattr(m, "tool_calls", None) or [])):
            return None
        if m.type == "tool":
            if m.name == "execute_refund":
                return None
            if m.name == "check_refund_eligibility":
                try:
                    payload = json.loads(m.content) if isinstance(m.content, str) else {}
                except Exception:
                    payload = {}
                if isinstance(payload, dict) and payload.get("eligible") is True and payload.get("order_id"):
                    eligible_oid = str(payload["order_id"])
    return eligible_oid


MAX_TOOL_ROUNDS = 6

ACTION_VERIFY_MAP = {
    "execute_refund": ("get_payment_status", lambda args: {"order_id": args.get("order_id", "")}),
    "retry_order_sync": ("get_order_status", lambda args: {"order_id": args.get("order_id", "")}),
    "resend_order_to_kds": ("get_order_status", lambda args: {"order_id": args.get("order_id", "")}),
    "publish_menu": ("get_menu_status", lambda args: {"outlet_id": args.get("outlet_id", "")}),
    "mark_item_sold_out": ("get_menu_status", lambda args: {"outlet_id": args.get("outlet_id", "")}),
    "send_test_print": ("get_printer_status", lambda args: {"printer_id": args.get("printer_id", "")}),
}


def _count_turn_tool_rounds(messages) -> int:
    human_indices = [i for i, m in enumerate(messages) if getattr(m, "type", None) == "human"]
    start = human_indices[-1] + 1 if human_indices else 0
    return sum(
        1
        for m in messages[start:]
        if getattr(m, "type", None) == "ai" and getattr(m, "tool_calls", None)
    )


def _prior_printer_timestamp(messages, printer_id: str) -> str | None:
    human_indices = [i for i, m in enumerate(messages) if getattr(m, "type", None) == "human"]
    start = human_indices[-1] + 1 if human_indices else 0
    for m in reversed(messages[start:]):
        if getattr(m, "type", None) == "tool" and getattr(m, "name", None) in (
            "get_printer_status",
            "get_last_successful_print",
        ):
            try:
                payload = json.loads(m.content) if isinstance(m.content, str) else {}
            except Exception:
                payload = {}
            if isinstance(payload, dict) and payload.get("printer_id") == printer_id:
                return payload.get("last_successful_print")
    return None


def _is_action_verified(name: str, args: dict, read_res: dict, prior_print_ts: str | None = None) -> bool:
    if not isinstance(read_res, dict) or "error" in read_res or "not_found" in read_res:
        return False
    if name == "execute_refund":
        return read_res.get("refunded") is True
    if name == "retry_order_sync":
        return read_res.get("sync_status") == "synced"
    if name == "resend_order_to_kds":
        return read_res.get("kds_status") == "sent"
    if name == "publish_menu":
        if read_res.get("unpublished_changes") is not False:
            return False
        for item in read_res.get("items", []):
            if item.get("online_price") != item.get("pos_price"):
                return False
            if item.get("stock") == "sold_out" and item.get("online_available") is not False:
                return False
        return True
    if name == "mark_item_sold_out":
        target = str(args.get("item_name", "")).lower()
        for item in read_res.get("items", []):
            if str(item.get("name", "")).lower() == target:
                return item.get("stock") == "sold_out" and item.get("online_available") is False
        return False
    if name == "send_test_print":
        ts = read_res.get("last_successful_print")
        if read_res.get("status") != "online" or not ts:
            return False
        if prior_print_ts is not None and ts == prior_print_ts:
            return False
        return True
    return False


def _build_turn_plan(specialist_name: str, reply, tool_calls: list[dict]) -> list[str]:
    text = str(getattr(reply, "text", "") or "").strip()
    if text:
        lines = [re.sub(r"^[-*\d.)\s]+", "", ln).strip() for ln in text.splitlines() if ln.strip()]
        if lines:
            return lines[:4]
    steps = []
    for call in tool_calls[:4]:
        cname = call.get("name", "")
        cargs = call.get("args", {})
        if cargs:
            arg_str = ", ".join(f"{k}={v}" for k, v in list(cargs.items())[:2])
            steps.append(f"{cname}({arg_str})")
        else:
            steps.append(cname)
    if not steps:
        steps = [f"Investigate via {specialist_name} tools"]
    return steps[:4]


def _is_charge_dispute(messages, model_flag: bool) -> bool:
    if not model_flag:
        return False
    text = _last_human_text(messages).lower()
    return any(kw in text for kw in _DISPUTE_KEYWORDS)


_TICKET_OFFER_RE = re.compile(
    r"(?:"
    r"(?:would you like|do you want|want me|like me|need me|shall i|should i|can i|could i|may i|do you need me|prefer me|if you(?:'d| would)? like|if you want|let me know|feel free|happy to|i can|we can)"
    r".*\b(?:create|open|raise|log|make|file|submit|escalate|send)\b.*\bticket\b"
    r"|(?:would you like|do you want|want|need|shall i|should i|can i|let me know if.*)\b.*?\ba (?:support )?ticket\b"
    r"|.*\b(?:create|open|raise|log|make|file|submit)\b.*\bticket\b.*\?\s*$"
    r"|.*(?:टिकट|ટિકિટ).*(?:बना|खोल|चाह|કર|ખોલ|બનાવ).*[?？]?\s*$"
    r")",
    re.IGNORECASE,
)


def _strip_ticket_offer_sentences(text: str) -> str:
    kept_lines = []
    for raw_line in text.splitlines():
        if not raw_line.strip():
            kept_lines.append("")
            continue
        sentences = re.split(r"(?<=[.!?।])\s+", raw_line.strip())
        kept_sents = [
            s
            for s in sentences
            if s
            and (
                re.search(r"\bTKT-\d+\b", s)
                or not _TICKET_OFFER_RE.search(s)
            )
        ]
        if kept_sents:
            kept_lines.append(" ".join(kept_sents))
    joined = "\n".join(kept_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _strip_resolved_question(text: str) -> str:
    cleaned = re.sub(r"\s*is it resolved[?.!]*\s*", " ", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return _strip_ticket_offer_sentences(cleaned)


def _turn_has_failed_verification(messages) -> bool:
    human_indices = [i for i, m in enumerate(messages) if getattr(m, "type", None) == "human"]
    start = human_indices[-1] + 1 if human_indices else 0
    for m in messages[start:]:
        if getattr(m, "type", None) != "tool":
            continue
        try:
            payload = json.loads(m.content) if isinstance(m.content, str) else {}
        except Exception:
            payload = {}
        if isinstance(payload, dict) and payload.get("verification") == "failed":
            return True
    return False


def _sanitize_unverified_claim(reply):
    text = str(getattr(reply, "text", "") or "")
    if not re.search(r"\bverified\b", text, flags=re.IGNORECASE):
        return reply
    cleaned = re.sub(r"\bverified\b", "unconfirmed", text, flags=re.IGNORECASE)
    return AIMessage(
        content=cleaned,
        id=getattr(reply, "id", None),
        usage_metadata=getattr(reply, "usage_metadata", None),
        response_metadata=getattr(reply, "response_metadata", None) or {},
    )


def transcript(messages, limit=10):
    lines = [
        f"{'User' if m.type == 'human' else 'Assistant'}: {m.text}"
        for m in messages
        if m.type in ("human", "ai") and m.text
    ]
    return "\n".join(lines[-limit:])


def after_classify(state):
    if state["category"] == "account_security" or state.get("escalate_reason") == "user asked for a human":
        return "escalate"  # never act, go to a human
    if state["says_fixed"]:
        return "close"
    if state["category"] == "other":
        return "offtopic"
    return state.get("specialist") or CATEGORY_TO_SPECIALIST.get(state["category"], "devices")


def offtopic(state):
    lang = state.get("language", "en")
    return {"messages": [AIMessage(content=OFFTOPIC_MESSAGES.get(lang, OFFTOPIC_MESSAGES["en"]))]}


def close(state):
    lang = state.get("language", "en")
    return {
        "messages": [AIMessage(content=CLOSE_MESSAGES.get(lang, CLOSE_MESSAGES["en"]))],
        "trace": ["conversation resolved"],
    }


PRIORITY = {
    "critical POS outage": "urgent",
    "account security": "high",
    "payment dispute": "high",
    "conflicting payment information": "high",
}


def _format_llm_trace_lines(llm_obj, step_name: str) -> list[str]:
    pop_fn = getattr(llm_obj, "pop_run_traces", None)
    if callable(pop_fn):
        events = pop_fn()
        lines = []
        for ev in events:
            line = f"model({step_name}): {ev['model']}"
            if ev.get("failed"):
                line += " | failed before: " + "; ".join(ev["failed"])
            lines.append(redact_secrets(line))
        if lines:
            return lines
    model_name = getattr(llm_obj, "model_name", None) or getattr(llm_obj, "model", None) or type(llm_obj).__name__
    return [redact_secrets(f"model({step_name}): {model_name}")]


def build_graph(llm_client=None, checkpointer=None, search_fn=None, min_score_fn=None, db_path=None):
    resolve_llm = (lambda role="specialist": llm_client) if llm_client is not None else get_llm
    kb_search = search_fn or search_kb
    min_score = min_score_fn or get_min_score

    def classify(state):
        classify_messages = [
            (
                "system",
                "You classify support chats of FoodChow, a restaurant software company. Classify the LAST user message. "
                "Note: kitchen screen / KDS / kitchen not receiving online orders problems MUST be category='kds' (never 'online_ordering'). "
                "Checking an order number (unless payment/refund) or a stuck order MUST be category='pos'. "
                "A sold-out item still showing online or available MUST be category='menu'. "
                "Refund requests are always category='payment' (never 'online_ordering'). "
                "payment_dispute is true ONLY when the user says a charge is wrong (charged twice or wrong amount). "
                "A refund request or 'money deducted but order not confirmed' is NOT a payment_dispute (set payment_dispute=false).",
            ),
            ("human", transcript(state["messages"])),
        ]
        router_llm = resolve_llm("router")
        if hasattr(router_llm, "pop_run_traces"):
            router_llm.pop_run_traces()
        triage = router_llm.with_structured_output(Triage).invoke(classify_messages)
        model_trace_lines = _format_llm_trace_lines(router_llm, "classify")
        classify_tokens = extract_token_usage(triage, classify_messages)
        category = triage.category
        if category != "account_security":
            if _user_asked_for_refund(state["messages"]) or _is_payment_query(state["messages"]):
                category = "payment"
            elif _is_kds_issue(state["messages"]):
                category = "kds"
            elif _is_sold_out_online_issue(state["messages"]):
                category = "menu"
            elif _is_order_check_or_stuck(state["messages"]):
                category = "pos"
        specialist = CATEGORY_TO_SPECIALIST.get(category, "devices")
        lang = detect_language(
            _last_human_text(state["messages"]),
            model_lang=getattr(triage, "language", "en"),
            fallback=state.get("language", "en"),
        )
        is_dispute = _is_charge_dispute(state["messages"], triage.payment_dispute)
        asked_human = _user_asked_for_human(state["messages"])
        articles = kb_search(triage.search_query)
        failed = 0 if triage.says_fixed else state.get("failed_attempts", 0) + int(triage.says_not_fixed)
        reason = ""
        if category == "account_security":
            reason = "account security"
        elif asked_human:
            reason = "user asked for a human"
        elif is_dispute:
            reason = "payment dispute"
        elif failed >= 2:
            reason = "troubleshooting failed twice"
        found = ", ".join(f"{a['id']} ({a['score']:.2f})" for a in articles)
        out = {
            "category": category,
            "specialist": specialist,
            "language": lang,
            "says_fixed": triage.says_fixed,
            "articles": articles,
            "failed_attempts": failed,
            "escalate_reason": reason,
            "token_usage": [classify_tokens],
            "trace": [
                f"classify: {category} -> {specialist} ({lang}) | search: {triage.search_query} | found: {found}",
                *model_trace_lines,
            ],
        }
        if triage.says_fixed:
            out["weak_turns"] = 0
        return out

    def _run_specialist(specialist_name: str, state, config):
        user = current_user(config)
        threshold = min_score()
        good = [a for a in state["articles"] if a["score"] >= threshold]
        articles = "\n\n".join(f"[{a['id']}] {a['title']}\n{a['text']}" for a in good) or "No matching help article."
        domain_rules = SPECIALIST_PROMPTS[specialist_name]
        domain_tools = SPECIALIST_TOOLS[specialist_name]
        system = f"""{domain_rules}
Logged-in user: {user['name']} ({user['role']}).
Rules:
- Use ONLY exact values returned by tool results and help articles. Never guess, invent, or state any ID, status, amount, method, transaction ID, timestamp, or fact that does not appear in a tool result. If a tool returns error or not_found, say so.
- Say "verified" ONLY when an action result includes verification="verified". If verification="failed", explain that the change could not be confirmed.
- Call create_support_ticket only if the user asks for a human.
- If help articles are weak and you need more details before calling a tool, ask one short follow-up question.
- After giving a fix or steps (when NOT escalating), ask: "Is it resolved?" Never ask "Is it resolved?" if escalating.
- Reply in the user's language, short and clear. Mention the article ID used.

Help articles:
{articles}"""
        recent_messages = trim_messages_at_user_boundary(state["messages"], app_config.MAX_HISTORY_MESSAGES)
        spec_llm = resolve_llm(specialist_name)
        if hasattr(spec_llm, "pop_run_traces"):
            spec_llm.pop_run_traces()
        bound = spec_llm.bind_tools(domain_tools)
        sent_messages = [SystemMessage(content=system)] + recent_messages
        reply = bound.invoke(sent_messages)
        extra_trace = _format_llm_trace_lines(spec_llm, specialist_name)
        tokens_list = [extract_token_usage(reply, sent_messages, extra_tools=domain_tools)]
        extra_permissions = []
        extra_reason = state.get("escalate_reason", "")

        if not getattr(reply, "tool_calls", None):
            refund_oid = _find_eligible_unexecuted_refund(state["messages"])
            if refund_oid:
                reply = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "execute_refund",
                            "args": {"order_id": refund_oid},
                            "id": f"auto_refund_{refund_oid}",
                        }
                    ],
                )
            else:
                missing_oid = _find_order_missing_payment(state["messages"])
                if missing_oid:
                    try:
                        payment_res = TOOL_MAP["get_payment_status"].invoke({"order_id": missing_oid}, config)
                    except Exception as e:
                        payment_res = {"error": f"{type(e).__name__}: {e}"}
                    pay_text = json.dumps(payment_res)
                    extra_trace.append(f"tool: get_payment_status({{'order_id': {missing_oid!r}}}) -> {pay_text[:200]}")
                    extra_permissions.append(
                        {"tool": "get_payment_status", "args": {"order_id": missing_oid}, "level": "allow", "decision": "allowed"}
                    )
                    if "error" in payment_res:
                        extra_reason = "backend failure"
                    elif payment_res.get("conflict"):
                        extra_reason = "conflicting payment information"
                    payment_note = (
                        f"\n\n[Payment check for order {missing_oid}]\n"
                        f"get_payment_status result: {pay_text}\n"
                        f"Answer using ONLY exact facts returned in tool results above (order/payment status, amount, method, transaction_id). Never state facts not present in tool results."
                    )
                    followup_messages = [SystemMessage(content=system + payment_note)] + recent_messages
                    reply = bound.invoke(followup_messages)
                    extra_trace.extend(_format_llm_trace_lines(spec_llm, specialist_name))
                    tokens_list.append(extract_token_usage(reply, followup_messages, extra_tools=domain_tools))

        if getattr(reply, "tool_calls", None) and _count_turn_tool_rounds(state["messages"]) == 0:
            plan_steps = _build_turn_plan(specialist_name, reply, reply.tool_calls)
            extra_trace.insert(0, "plan: " + " | ".join(plan_steps[:4]))
        elif not getattr(reply, "tool_calls", None):
            if _turn_has_failed_verification(state["messages"]):
                reply = _sanitize_unverified_claim(reply)
            if _kds_online_orders_disabled(state["messages"]):
                reply = _ensure_kds_disabled_first(reply, state.get("language", "en"))

        out = {"messages": [reply], "token_usage": tokens_list}
        if extra_trace:
            out["trace"] = extra_trace
        if extra_permissions:
            out["permission_decisions"] = extra_permissions
        if extra_reason and extra_reason != state.get("escalate_reason", ""):
            out["escalate_reason"] = extra_reason
        return out

    def run_tools(state, config):
        # Pass 1: decide and collect approvals. Nothing runs here, because LangGraph
        # starts this node again from the top after each approval.
        plan = []
        for call in state["messages"][-1].tool_calls:
            level, why = check_permission(call["name"], call["args"], config)
            allowed = level == "allow"
            if level in ("confirm", "support_approval"):
                answer = interrupt({"level": level, "tool": call["name"], "args": call["args"], "why": why})
                allowed = bool(answer["approved"]) and (level != "support_approval" or answer["role"] == "support")
                why = "approved" if allowed else "not approved"
            plan.append((call, level, allowed, why))

        # Pass 2: run the allowed tools and apply the escalation rules in code
        messages, trace, permissions, reason = [], [], [], state.get("escalate_reason", "")
        failed_count = state.get("failed_attempts", 0)
        for call, level, allowed, why in plan:
            name, args = call["name"], call["args"]
            decision = why or "allowed"
            prior_print_ts = _prior_printer_timestamp(state["messages"], args.get("printer_id", "")) if name == "send_test_print" else None
            if name == "create_support_ticket":  # the ticket is built in "escalate", with full context
                if _user_asked_for_human(state["messages"]):
                    result = {"status": "a ticket will be created for the support team"}
                    reason = reason or "user asked for a human"
                else:
                    result = {"denied": "create_support_ticket can only run when the user asks for a human"}
                    decision = "denied: user did not ask for a human"
            elif not allowed:
                result = {"denied": why}
            else:
                try:
                    result = TOOL_MAP[name].invoke(args, config)
                except Exception as e:
                    result = {"error": f"{type(e).__name__}: {e}"}

            # Verify after every successful action by calling its matching read tool
            action_succeeded = (
                isinstance(result, dict)
                and (
                    (name == "execute_refund" and result.get("refunded") is True)
                    or (name != "execute_refund" and result.get("status") == "success")
                )
            )
            if action_succeeded and name in ACTION_VERIFY_MAP:
                read_tool_name, make_read_args = ACTION_VERIFY_MAP[name]
                read_args = make_read_args(args)
                try:
                    read_res = TOOL_MAP[read_tool_name].invoke(read_args, config)
                except Exception as e:
                    read_res = {"error": f"{type(e).__name__}: {e}"}
                verified = _is_action_verified(name, args, read_res, prior_print_ts=prior_print_ts)
                result["verification"] = "verified" if verified else "failed"
                trace.append(
                    f"verify: {name} via {read_tool_name}({read_args}) -> {'verified' if verified else 'failed'}"
                )
                if verified:
                    failed_count = 0
                else:
                    failed_count += 1
                    if failed_count >= 2:
                        reason = reason or "verification failed twice"

            terminals = result.get("pos_terminals") or result.get("terminals") or []
            if name == "execute_refund" and (
                why == "staff cannot issue refunds" or (level == "support_approval" and not allowed)
            ):
                reason = "refund needs approval"
            if "error" in result or why == "payment service unavailable":
                reason = "backend failure"
            if result.get("conflict"):
                reason = "conflicting payment information"
            if state.get("category") == "pos" and terminals and all(t["status"] == "offline" for t in terminals):
                reason = "critical POS outage"
            text = json.dumps(result)
            messages.append(ToolMessage(content=text, tool_call_id=call["id"], name=name))
            trace.append(f"tool: {name}({args}) -> {text[:200]}")
            permissions.append(
                {"tool": name, "args": args, "level": level, "decision": decision}
            )

        rounds = _count_turn_tool_rounds(state["messages"])
        if rounds >= MAX_TOOL_ROUNDS:
            reason = reason or "too many tool rounds"
            trace.append(f"stop: reached {rounds} tool rounds")

        return {
            "messages": messages,
            "trace": trace,
            "permission_decisions": permissions,
            "escalate_reason": reason,
            "failed_attempts": failed_count,
            "weak_turns": 0,
        }

    def escalate(state, config):
        messages, reason = state["messages"], state.get("escalate_reason", "")
        start = max(i for i, m in enumerate(messages) if m.type == "human")
        used_tools = any(m.type == "tool" for m in messages[start:])
        threshold = min_score()
        weak = not state["articles"] or state["articles"][0]["score"] < threshold
        if not reason and weak and not used_tools:
            weak_count = state.get("weak_turns", 0) + 1
            if weak_count < 2:
                return {"weak_turns": weak_count}
            reason = "low confidence"
        if not reason:
            return {"weak_turns": 0} if state.get("weak_turns", 0) else {}
        tickets = dict(state.get("tickets") or {})
        if reason not in tickets:  # one ticket per reason in one chat
            user = current_user(config)
            mentioned = set(re.findall(r"\b\d{4}\b", transcript(messages)))
            ticket = make_ticket(
                config,
                messages[start].text,
                reason,
                PRIORITY.get(reason, "normal"),
                db_path=db_path,
                thread_id=config.get("configurable", {}).get("thread_id"),
                steps_and_tool_results=list(state.get("trace", [])),
                order_and_restaurant_info={
                    "restaurant": DATA["restaurants"].get(user.get("restaurant_id")),
                    "orders": {
                        o: DATA["orders"][o]
                        for o in mentioned
                        if o in DATA["orders"] and can_see(config, DATA["orders"][o]["restaurant_id"])
                    },
                },
                conversation_summary=transcript(messages, 8),
            )
            tickets[reason] = ticket["ticket_id"]
        lang = state.get("language", "en")
        template = TICKET_NOTE_TEMPLATES.get(lang, TICKET_NOTE_TEMPLATES["en"])
        note = template.format(ticket_id=tickets[reason], reason=reason)
        last = messages[-1]
        if reason == "backend failure":
            fixed_body = BACKEND_FAILURE_MESSAGES.get(lang, BACKEND_FAILURE_MESSAGES["en"])
            content = f"{fixed_body}\n\n{note}"
            reply = AIMessage(content=content, id=last.id) if last.type == "ai" else AIMessage(content=content)
        elif last.type == "ai":
            cleaned = _strip_resolved_question(last.text)
            reply = AIMessage(content=f"{cleaned}\n\n{note}" if cleaned else note, id=last.id)
        else:
            reply = AIMessage(content=note)
        return {
            "messages": [reply],
            "tickets": tickets,
            "failed_attempts": 0,
            "weak_turns": 0,
            "trace": [f"escalated: {reason} -> {tickets[reason]}"],
        }

    def _make_specialist_node(spec_name: str):
        def _specialist_node(state, config):
            return _run_specialist(spec_name, state, config)

        return _specialist_node

    builder = StateGraph(State)
    builder.add_node("classify", classify)
    for spec_name in ("devices", "ordering", "payments", "account"):
        builder.add_node(spec_name, _make_specialist_node(spec_name))
    builder.add_node("tools", run_tools)
    builder.add_node("escalate", escalate)
    builder.add_node("offtopic", offtopic)
    builder.add_node("close", close)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        after_classify,
        ["devices", "ordering", "payments", "account", "escalate", "offtopic", "close"],
    )
    for spec_name in ("devices", "ordering", "payments", "account"):
        builder.add_conditional_edges(
            spec_name,
            lambda s: "tools" if s["messages"][-1].tool_calls else "escalate",
            ["tools", "escalate"],
        )
    def after_tools(state):
        if _count_turn_tool_rounds(state["messages"]) >= MAX_TOOL_ROUNDS:
            return "escalate"
        return state.get("specialist", "devices")

    builder.add_conditional_edges(
        "tools",
        after_tools,
        ["devices", "ordering", "payments", "account", "escalate"],
    )
    builder.add_edge("escalate", END)
    builder.add_edge("offtopic", END)
    builder.add_edge("close", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


graph = build_graph()


def chat(text, user_id="U2", thread="demo", graph_instance=None):
    active_graph = graph_instance or graph
    user = {"id": user_id, **DATA["users"][user_id]}
    config = {"configurable": {"thread_id": f"{user_id}-{thread}", "user": user}}
    seen = len(active_graph.get_state(config).values.get("trace", []))
    print(f"\nYou ({user['name']}, {user['role']}): {text}")
    result = active_graph.invoke({"messages": [("user", text)]}, config)
    while "__interrupt__" in result:
        request = result["__interrupt__"][0].value
        who = "FoodChow SUPPORT agent" if request["level"] == "support_approval" else user["name"]
        print(f"\nAPPROVAL needed from {who}: {request['tool']} {request['args']} ({request['why']})")
        approved = input("Approve? (yes/no): ").strip().lower() in ("yes", "y")
        role = "support" if request["level"] == "support_approval" else user["role"]
        result = active_graph.invoke(Command(resume={"approved": approved, "role": role}), config)
    for line in result["trace"][seen:]:
        print("  -", line[:220])
    print("Assistant:", result["messages"][-1].text)
    return result

