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
        "FoodChow Devices specialist (POS, KDS, printers). "
        "Always check tools first: get_order for orders, get_recent_orders for previous, "
        "get_printer_status + get_last_successful_print for printers, get_restaurant + get_kds_status for KDS. "
        "Never claim actions succeeded unless verified."
    ),
    "ordering": (
        "You are the FoodChow Ordering & Menu specialist (online ordering, menu, KDS, POS). "
        "Check outlet and menu status before answering; for sold-out items online, call get_restaurant, get_menu_status, then ALWAYS call mark_item_sold_out (never just ask in text). "
        "Use publish_menu, get_kds_status, or get_pos_status when needed."
    ),
    "payments": (
        "You are the FoodChow Payments & Refunds specialist. "
        "If payment was deducted/successful but order is not confirmed/pending, call get_order, get_payment_status, get_pos_status, and get_kds_status, then compare them. "
        "For refunds: ALWAYS call check_refund_eligibility, then calculate_refund, then execute_refund."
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

    order_numbers = re.findall(r"(?:order|ऑर्डर|ઓર્ડર|#)\s*(?:number|no\.?)?\s*#?\s*(\d{4})\b", user_text)
    candidate_orders = order_numbers if user_asks_payment else []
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


def _find_printer_missing_last_print(messages) -> str | None:
    """Return printer_id if get_printer_status ran in this turn without get_last_successful_print."""
    human_indices = [i for i, m in enumerate(messages) if m.type == "human"]
    if not human_indices:
        return None
    start = human_indices[-1]
    checked_printers = []
    last_print_checked = set()
    for m in messages[start + 1 :]:
        if m.type != "tool":
            continue
        try:
            payload = json.loads(m.content) if isinstance(m.content, str) else {}
        except Exception:
            payload = {}
        if not isinstance(payload, dict) or "error" in payload or "not_found" in payload:
            continue
        pid = payload.get("printer_id")
        if m.name == "get_printer_status" and pid:
            checked_printers.append(str(pid))
        elif m.name == "get_last_successful_print" and pid:
            last_print_checked.add(str(pid))
    for pid in checked_printers:
        if pid not in last_print_checked:
            return pid
    return None


def _find_order_status_missing_full_order(messages) -> str | None:
    """Return order_id if get_order_status ran in this turn without get_order."""
    human_indices = [i for i, m in enumerate(messages) if m.type == "human"]
    if not human_indices:
        return None
    start = human_indices[-1]
    seen_full = set()
    status_orders = []
    for m in messages[start + 1 :]:
        if m.type != "tool":
            continue
        try:
            payload = json.loads(m.content) if isinstance(m.content, str) else {}
        except Exception:
            payload = {}
        if not isinstance(payload, dict) or "error" in payload or "not_found" in payload:
            continue
        oid = payload.get("order_id")
        if m.name == "get_order" and oid:
            seen_full.add(str(oid))
        elif m.name == "get_order_status" and oid:
            status_orders.append(str(oid))
    for oid in status_orders:
        if oid not in seen_full:
            return oid
    return None


def _match_outlet_from_restaurant(messages, rest_payload: dict) -> str | None:
    if not isinstance(rest_payload, dict) or "error" in rest_payload or "not_found" in rest_payload:
        return None
    outlets = rest_payload.get("outlets")
    if not isinstance(outlets, dict) or not outlets:
        rid = rest_payload.get("restaurant_id")
        outlets = {
            oid: o.get("name", "")
            for oid, o in DATA.get("outlets", {}).items()
            if o.get("restaurant_id") == rid
        }
    if not outlets:
        return None
    text = _last_human_text(messages).lower()
    for oid, oname in outlets.items():
        if (oname and str(oname).lower() in text) or str(oid).lower() in text:
            return str(oid)
    if len(outlets) == 1:
        return str(next(iter(outlets)))
    return None


def _find_outlet_tool_missing_checks(messages, target_tool: str) -> tuple[bool, bool, str | None]:
    """Return (need_target, need_restaurant, known_outlet_id) if target_tool hasn't run this turn."""
    human_indices = [i for i, m in enumerate(messages) if getattr(m, "type", None) == "human"]
    start = human_indices[-1] + 1 if human_indices else 0
    saw_restaurant = False
    known_outlet = None
    for m in messages[start:]:
        if getattr(m, "type", None) != "tool":
            continue
        if m.name == target_tool:
            return False, False, None
        try:
            payload = json.loads(m.content) if isinstance(m.content, str) else {}
        except Exception:
            payload = {}
        if not isinstance(payload, dict) or "error" in payload or "not_found" in payload:
            continue
        if m.name == "get_restaurant":
            saw_restaurant = True
            matched = _match_outlet_from_restaurant(messages, payload)
            if matched:
                known_outlet = matched
        elif payload.get("outlet_id"):
            known_outlet = str(payload["outlet_id"])
    return True, (not saw_restaurant), known_outlet


def _find_missing_deducted_checks(messages) -> tuple[str | None, list[str]]:
    """For 'payment deducted but order not confirmed', return (order_id, missing tool names)."""
    text = _last_human_text(messages).lower()
    is_deducted_case = "deducted" in text or (
        _is_payment_query(messages)
        and not _user_asked_for_refund(messages)
        and any(w in text for w in ("not confirmed", "unconfirmed", "pending"))
    )
    if not is_deducted_case:
        return None, []
    human_indices = [i for i, m in enumerate(messages) if m.type == "human"]
    start = human_indices[-1] if human_indices else 0
    seen_tools = set()
    oid = next(iter(re.findall(r"\b\d{4}\b", text)), None)
    for m in messages[start + 1 :]:
        if m.type != "tool":
            continue
        seen_tools.add(m.name)
        if oid is None:
            try:
                payload = json.loads(m.content) if isinstance(m.content, str) else {}
            except Exception:
                payload = {}
            if isinstance(payload, dict) and payload.get("order_id"):
                oid = str(payload["order_id"])
    if not oid:
        return None, []
    needed = [t for t in ("get_order", "get_payment_status", "get_pos_status", "get_kds_status") if t not in seen_tools]
    return oid, needed


def _ensure_calculate_refund_before_execute(reply, messages):
    """Ensure calculate_refund is called whenever execute_refund is queued and calculate_refund wasn't called yet."""
    tool_calls = list(getattr(reply, "tool_calls", None) or [])
    if not tool_calls:
        return reply
    exec_call = next((c for c in tool_calls if c.get("name") == "execute_refund"), None)
    if not exec_call:
        return reply
    oid = (exec_call.get("args") or {}).get("order_id")
    if not oid:
        return reply
    human_indices = [i for i, m in enumerate(messages) if getattr(m, "type", None) == "human"]
    start = human_indices[-1] + 1 if human_indices else 0
    already_checked = any(
        getattr(m, "type", None) == "tool" and getattr(m, "name", None) == "check_refund_eligibility"
        for m in messages[start:]
    ) or any(c.get("name") == "check_refund_eligibility" for c in tool_calls)
    already_calc = any(
        getattr(m, "type", None) == "tool" and getattr(m, "name", None) == "calculate_refund"
        for m in messages[start:]
    ) or any(c.get("name") == "calculate_refund" for c in tool_calls)
    if not already_checked or already_calc:
        return reply
    idx = tool_calls.index(exec_call)
    tool_calls.insert(idx, {"name": "calculate_refund", "args": {"order_id": oid}, "id": f"auto_calc_{oid}"})
    return AIMessage(
        content=getattr(reply, "content", ""),
        tool_calls=tool_calls,
        id=getattr(reply, "id", None),
        usage_metadata=getattr(reply, "usage_metadata", None),
        response_metadata=getattr(reply, "response_metadata", None) or {},
    )


def _ensure_menu_status_before_sold_out(reply, messages):
    """Ensure get_menu_status runs before mark_item_sold_out if not checked yet in this turn."""
    tool_calls = list(getattr(reply, "tool_calls", None) or [])
    if not tool_calls:
        return reply
    sold_call = next((c for c in tool_calls if c.get("name") == "mark_item_sold_out"), None)
    if not sold_call:
        return reply
    oid = (sold_call.get("args") or {}).get("outlet_id")
    if not oid:
        return reply
    human_indices = [i for i, m in enumerate(messages) if getattr(m, "type", None) == "human"]
    start = human_indices[-1] + 1 if human_indices else 0
    already_menu = any(
        getattr(m, "type", None) == "tool" and getattr(m, "name", None) == "get_menu_status"
        for m in messages[start:]
    ) or any(c.get("name") == "get_menu_status" for c in tool_calls)
    if already_menu:
        return reply
    idx = tool_calls.index(sold_call)
    tool_calls.insert(idx, {"name": "get_menu_status", "args": {"outlet_id": oid}, "id": f"auto_menu_{oid}"})
    return AIMessage(
        content=getattr(reply, "content", ""),
        tool_calls=tool_calls,
        id=getattr(reply, "id", None),
        usage_metadata=getattr(reply, "usage_metadata", None),
        response_metadata=getattr(reply, "response_metadata", None) or {},
    )


def _find_sold_out_item_needing_action(messages) -> tuple[str, str] | None:
    """If user reports a sold-out item still online and get_menu_status showed sold_out + online_available=True without acting, return (outlet_id, item_name)."""
    if not _is_sold_out_online_issue(messages):
        return None
    human_indices = [i for i, m in enumerate(messages) if getattr(m, "type", None) == "human"]
    if not human_indices:
        return None
    start = human_indices[-1]
    user_text = _last_human_text(messages).lower()

    call_outlets = {}
    menu_results = []
    for m in messages[start + 1 :]:
        if getattr(m, "type", None) == "ai":
            for c in (getattr(m, "tool_calls", None) or []):
                if c.get("name") == "get_menu_status" and c.get("id"):
                    call_outlets[c["id"]] = (c.get("args") or {}).get("outlet_id")
        elif getattr(m, "type", None) == "tool":
            if m.name in ("mark_item_sold_out", "publish_menu"):
                return None
            if m.name == "get_menu_status":
                oid = call_outlets.get(getattr(m, "tool_call_id", None))
                try:
                    payload = json.loads(m.content) if isinstance(m.content, str) else {}
                except Exception:
                    payload = {}
                if oid and isinstance(payload, dict):
                    menu_results.append((oid, payload.get("items") or []))

    for oid, items in reversed(menu_results):
        candidates = [
            it for it in items
            if it.get("stock") == "sold_out" and it.get("online_available") is True and it.get("name") and it["name"].lower() in user_text
        ]
        if not candidates:
            continue
        preferred = next((it for it in candidates if it["name"].lower() in user_text), candidates[0])
        return str(oid), str(preferred["name"])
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
    "en": "Online orders are switched off on the kitchen screen (setting receive_online_orders is false). Turn this setting on in the KDS settings.",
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


def _is_account_security_issue(messages) -> bool:
    text = _last_human_text(messages).lower()
    return any(
        k in text
        for k in (
            "delete account",
            "delete my account",
            "hacked",
            "unknown login",
            "unauthorized login",
            "अकाउंट डिलीट",
            "એકાઉન્ટ ડિલીટ",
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
                "Checking an order number (unless payment/refund) or a stuck order MUST be category='pos', with search_query='POS not syncing order stuck' (even on follow-ups like 'What about my previous order?'). "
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
        if _is_account_security_issue(state["messages"]):
            category = "account_security"
        elif category != "account_security":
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
        search_query = triage.search_query
        if category == "account_security" and "account security" not in search_query.lower():
            search_query = "Account security concerns delete account"
        elif category == "menu" and _is_sold_out_online_issue(state["messages"]) and "sold out" not in search_query.lower():
            search_query = "Sold-out item still showing as available sold out"
        elif category == "pos" and not _is_payment_query(state["messages"]):
            last_lower = _last_human_text(state["messages"]).lower()
            hist_lower = transcript(state["messages"], 6).lower()
            if "offline" in last_lower and "offline" not in search_query.lower():
                search_query = "POS offline all terminals offline"
            elif "stuck" in hist_lower and "sync" not in search_query.lower() and "pos" not in search_query.lower():
                search_query = "POS not syncing order stuck"
        articles = kb_search(search_query)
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
- Reply ONLY in { {'hi': 'Hindi', 'gu': 'Gujarati'}.get(state.get('language'), 'English') }, short and clear. Mention the article ID used.
- If the user names an outlet, call get_restaurant to find its ID. Never ask the user for an outlet ID.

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
        kds_online_off = _kds_online_orders_disabled(state["messages"])

        if not getattr(reply, "tool_calls", None):
            refund_oid = _find_eligible_unexecuted_refund(state["messages"])
            if not refund_oid and _user_asked_for_refund(state["messages"]):
                req_oid = next(iter(re.findall(r"\b\d{4}\b", _last_human_text(state["messages"]))), None)
                if req_oid:
                    human_indices = [i for i, m in enumerate(state["messages"]) if m.type == "human"]
                    start_idx = human_indices[-1] + 1 if human_indices else 0
                    already_checked = any(
                        getattr(m, "type", None) == "tool" and getattr(m, "name", None) in ("check_refund_eligibility", "execute_refund")
                        for m in state["messages"][start_idx:]
                    )
                    if not already_checked:
                        try:
                            elig = TOOL_MAP["check_refund_eligibility"].invoke({"order_id": req_oid}, config)
                        except Exception as e:
                            elig = {"error": f"{type(e).__name__}: {e}"}
                        elig_text = json.dumps(elig)
                        extra_trace.append(f"tool: check_refund_eligibility({{'order_id': {req_oid!r}}}) -> {elig_text[:200]}")
                        extra_permissions.append(
                            {"tool": "check_refund_eligibility", "args": {"order_id": req_oid}, "level": "allow", "decision": "allowed"}
                        )
                        if isinstance(elig, dict) and elig.get("eligible") is True:
                            refund_oid = req_oid
            if refund_oid:
                human_indices = [i for i, m in enumerate(state["messages"]) if m.type == "human"]
                start_idx = human_indices[-1] + 1 if human_indices else 0
                already_calc = any(
                    getattr(m, "type", None) == "tool" and getattr(m, "name", None) == "calculate_refund"
                    for m in state["messages"][start_idx:]
                )
                queued = []
                if not already_calc:
                    queued.append({"name": "calculate_refund", "args": {"order_id": refund_oid}, "id": f"auto_calc_{refund_oid}"})
                queued.append({"name": "execute_refund", "args": {"order_id": refund_oid}, "id": f"auto_refund_{refund_oid}"})
                reply = AIMessage(content="", tool_calls=queued)
            else:
                sold_target = _find_sold_out_item_needing_action(state["messages"])
                if sold_target:
                    sold_oid, sold_name = sold_target
                    reply = AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "mark_item_sold_out",
                                "args": {"outlet_id": sold_oid, "item_name": sold_name},
                                "id": f"auto_soldout_{sold_oid}",
                            }
                        ],
                    )
                else:
                    extra_notes = []
                    # Safeguard 1: payment deducted + order not confirmed checks order, payment, POS, KDS
                    ded_oid, missing_ded = _find_missing_deducted_checks(state["messages"])
                    if ded_oid and missing_ded:
                        outlet_id = None
                        for m in reversed(state["messages"]):
                            if getattr(m, "type", None) == "tool" and getattr(m, "name", None) in ("get_order", "get_order_status"):
                                try:
                                    p = json.loads(m.content) if isinstance(m.content, str) else {}
                                except Exception:
                                    p = {}
                                if isinstance(p, dict) and p.get("outlet_id"):
                                    outlet_id = str(p["outlet_id"])
                                    break
                        if "get_order" in missing_ded or outlet_id is None:
                            order_res = TOOL_MAP["get_order"].invoke({"order_id": ded_oid}, config)
                            if isinstance(order_res, dict) and order_res.get("outlet_id"):
                                outlet_id = str(order_res["outlet_id"])
                            if "get_order" in missing_ded:
                                o_txt = json.dumps(order_res)
                                extra_trace.append(f"tool: get_order({{'order_id': {ded_oid!r}}}) -> {o_txt[:200]}")
                                extra_permissions.append({"tool": "get_order", "args": {"order_id": ded_oid}, "level": "allow", "decision": "allowed"})
                                if "error" in order_res:
                                    extra_reason = "backend failure"
                                extra_notes.append(f"get_order({ded_oid}) result: {o_txt}")
                        for tname in ("get_payment_status", "get_pos_status", "get_kds_status"):
                            if tname not in missing_ded:
                                continue
                            if tname == "get_payment_status":
                                targs = {"order_id": ded_oid}
                            elif outlet_id:
                                targs = {"outlet_id": outlet_id}
                            else:
                                continue
                            try:
                                tres = TOOL_MAP[tname].invoke(targs, config)
                            except Exception as e:
                                tres = {"error": f"{type(e).__name__}: {e}"}
                            t_txt = json.dumps(tres)
                            extra_trace.append(f"tool: {tname}({targs}) -> {t_txt[:200]}")
                            extra_permissions.append({"tool": tname, "args": targs, "level": "allow", "decision": "allowed"})
                            if "error" in tres:
                                extra_reason = "backend failure"
                            elif tres.get("conflict"):
                                extra_reason = "conflicting payment information"
                            extra_notes.append(f"{tname} result: {t_txt}")

                    # Safeguard 2: explicit payment query / stuck order missing get_payment_status
                    missing_oid = None
                    if not extra_notes:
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
                            extra_notes.append(f"get_payment_status({missing_oid}) result: {pay_text}")

                    # Safeguard 3: printer check missing get_last_successful_print
                    missing_pid = _find_printer_missing_last_print(state["messages"])
                    if missing_pid:
                        try:
                            lp_res = TOOL_MAP["get_last_successful_print"].invoke({"printer_id": missing_pid}, config)
                        except Exception as e:
                            lp_res = {"error": f"{type(e).__name__}: {e}"}
                        lp_text = json.dumps(lp_res)
                        extra_trace.append(f"tool: get_last_successful_print({{'printer_id': {missing_pid!r}}}) -> {lp_text[:200]}")
                        extra_permissions.append(
                            {"tool": "get_last_successful_print", "args": {"printer_id": missing_pid}, "level": "allow", "decision": "allowed"}
                        )
                        if "error" in lp_res:
                            extra_reason = "backend failure"
                        extra_notes.append(f"get_last_successful_print({missing_pid}) result: {lp_text}")

                    # Safeguard 3b: order check called get_order_status without get_order (e.g. S02)
                    missing_full_oid = _find_order_status_missing_full_order(state["messages"]) if state.get("category") == "pos" else None
                    if missing_full_oid:
                        try:
                            full_res = TOOL_MAP["get_order"].invoke({"order_id": missing_full_oid}, config)
                        except Exception as e:
                            full_res = {"error": f"{type(e).__name__}: {e}"}
                        full_text = json.dumps(full_res)
                        extra_trace.append(f"tool: get_order({{'order_id': {missing_full_oid!r}}}) -> {full_text[:200]}")
                        extra_permissions.append(
                            {"tool": "get_order", "args": {"order_id": missing_full_oid}, "level": "allow", "decision": "allowed"}
                        )
                        if "error" in full_res:
                            extra_reason = "backend failure"
                        extra_notes.append(f"get_order({missing_full_oid}) result: {full_text}")

                    # Safeguard 3c: KDS or POS-offline issue answered without checking get_kds_status / get_pos_status
                    outlet_target_tool = None
                    if state.get("category") == "kds":
                        outlet_target_tool = "get_kds_status"
                    elif state.get("category") == "pos" and "offline" in _last_human_text(state["messages"]).lower():
                        outlet_target_tool = "get_pos_status"
                    if outlet_target_tool and not extra_notes:
                        need_target, need_rest, target_oid = _find_outlet_tool_missing_checks(state["messages"], outlet_target_tool)
                        if need_target:
                            if need_rest:
                                try:
                                    rest_res = TOOL_MAP["get_restaurant"].invoke({}, config)
                                except Exception as e:
                                    rest_res = {"error": f"{type(e).__name__}: {e}"}
                                rest_text = json.dumps(rest_res)
                                extra_trace.append(f"tool: get_restaurant({{}}) -> {rest_text[:200]}")
                                extra_permissions.append(
                                    {"tool": "get_restaurant", "args": {}, "level": "allow", "decision": "allowed"}
                                )
                                if isinstance(rest_res, dict) and "error" in rest_res:
                                    extra_reason = "backend failure"
                                extra_notes.append(f"get_restaurant() result: {rest_text}")
                                if not target_oid:
                                    target_oid = _match_outlet_from_restaurant(state["messages"], rest_res)
                            if target_oid:
                                try:
                                    target_res = TOOL_MAP[outlet_target_tool].invoke({"outlet_id": target_oid}, config)
                                except Exception as e:
                                    target_res = {"error": f"{type(e).__name__}: {e}"}
                                target_text = json.dumps(target_res)
                                extra_trace.append(f"tool: {outlet_target_tool}({{'outlet_id': {target_oid!r}}}) -> {target_text[:200]}")
                                extra_permissions.append(
                                    {"tool": outlet_target_tool, "args": {"outlet_id": target_oid}, "level": "allow", "decision": "allowed"}
                                )
                                if isinstance(target_res, dict) and "error" in target_res:
                                    extra_reason = "backend failure"
                                elif outlet_target_tool == "get_kds_status" and isinstance(target_res, dict) and target_res.get("receive_online_orders") is False:
                                    kds_online_off = True
                                elif outlet_target_tool == "get_pos_status" and isinstance(target_res, dict):
                                    terminals = target_res.get("terminals") or []
                                    if terminals and all(t.get("status") == "offline" for t in terminals):
                                        extra_reason = "critical POS outage"
                                extra_notes.append(f"{outlet_target_tool}({target_oid}) result: {target_text}")

                    if extra_notes:
                        joined_notes = "\n".join(extra_notes)
                        header = f"[Payment check for order {missing_oid}]" if (not missing_ded and not missing_pid and not missing_full_oid and missing_oid) else "[Additional diagnostic tool results]"
                        note = (
                            f"\n\n{header}\n{joined_notes}\n"
                            "Answer using ONLY exact facts returned in tool results above. Never state facts not present in tool results."
                        )
                        followup_messages = [SystemMessage(content=system + note)] + recent_messages
                        reply = bound.invoke(followup_messages)
                        extra_trace.extend(_format_llm_trace_lines(spec_llm, specialist_name))
                        tokens_list.append(extract_token_usage(reply, followup_messages, extra_tools=domain_tools))

        if getattr(reply, "tool_calls", None) and specialist_name == "payments":
            reply = _ensure_calculate_refund_before_execute(reply, state["messages"])
        elif getattr(reply, "tool_calls", None) and specialist_name == "ordering":
            reply = _ensure_menu_status_before_sold_out(reply, state["messages"])

        if getattr(reply, "tool_calls", None) and _count_turn_tool_rounds(state["messages"]) == 0:
            plan_steps = _build_turn_plan(specialist_name, reply, reply.tool_calls)
            extra_trace.insert(0, "plan: " + " | ".join(plan_steps[:4]))
        elif not getattr(reply, "tool_calls", None):
            if _turn_has_failed_verification(state["messages"]):
                reply = _sanitize_unverified_claim(reply)
            if state.get("category") == "kds" and (kds_online_off or _kds_online_orders_disabled(state["messages"])):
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

