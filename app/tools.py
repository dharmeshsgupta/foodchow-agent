"""Tools calling the mock FoodChow API via httpx and SQLite ticket store."""

import datetime
import json
import sqlite3
import time
from pathlib import Path
from typing import Literal, Optional

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

import app.config as app_config

FAIL = {"mode": None}  # kept for backward compatibility with Step 1 tests

_custom_http_client: httpx.Client | None = None
_default_http_client: httpx.Client | None = None
_client_signature: tuple[str, float] | None = None

_REQUIRED_KEYS = {
    "restaurants": {"name", "city", "phone", "gst_rate_percent"},
    "outlets": {"restaurant_id", "name", "online_ordering_enabled"},
    "orders_all": {"orders"},
    "orders": {"restaurant_id", "outlet_id", "status", "subtotal", "gst", "total", "sync_status", "kds_status", "placed_at", "channel"},
    "payments": {"status", "method", "amount", "transaction_id", "refunded"},
    "printers": {"outlet_id", "name", "status", "ip", "last_successful_print"},
    "kds": {"status", "receive_online_orders"},
    "menus": {"unpublished_changes", "items"},
    "pos_terminals": {"outlet_id", "terminals"},
}


def set_http_client(client: httpx.Client | None):
    global _custom_http_client
    _custom_http_client = client


def get_http_client() -> httpx.Client:
    global _default_http_client, _client_signature
    if _custom_http_client is not None:
        return _custom_http_client
    sig = (app_config.MOCK_API_URL, app_config.MOCK_API_TIMEOUT)
    if _default_http_client is None or _client_signature != sig:
        if _default_http_client is not None:
            _default_http_client.close()
        _default_http_client = httpx.Client(base_url=sig[0], timeout=sig[1], trust_env=False)
        _client_signature = sig
    return _default_http_client


def _connect_ticket_db(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else app_config.TICKET_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tickets (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id TEXT UNIQUE,
            status TEXT NOT NULL,
            priority TEXT NOT NULL,
            reason TEXT NOT NULL,
            issue TEXT NOT NULL,
            user_id TEXT NOT NULL,
            restaurant_id TEXT,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def list_tickets(db_path: Path | str | None = None) -> list[dict]:
    conn = _connect_ticket_db(db_path)
    try:
        with conn:
            rows = conn.execute("SELECT payload_json FROM tickets ORDER BY seq ASC").fetchall()
        return [json.loads(r[0]) for r in rows]
    finally:
        conn.close()


def get_ticket(ticket_id: str, db_path: Path | str | None = None) -> dict | None:
    conn = _connect_ticket_db(db_path)
    try:
        with conn:
            row = conn.execute("SELECT payload_json FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        return json.loads(row[0]) if row else None
    finally:
        conn.close()


def reply_to_ticket(
    ticket_id: str,
    message: str,
    support_user: dict,
    resolve: bool = True,
    db_path: Path | str | None = None,
) -> dict | None:
    conn = _connect_ticket_db(db_path)
    try:
        with conn:
            row = conn.execute("SELECT payload_json FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
            if not row:
                return None
            ticket = json.loads(row[0])
            now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
            replies = list(ticket.get("replies") or [])
            if message.strip():
                replies.append(
                    {
                        "user": support_user["id"],
                        "name": support_user.get("name", support_user["id"]),
                        "message": message.strip(),
                        "created_at": now,
                    }
                )
            ticket["replies"] = replies
            if resolve:
                ticket["status"] = "resolved"
                ticket["resolved_by"] = support_user["id"]
                ticket["resolved_at"] = now
            conn.execute(
                "UPDATE tickets SET status = ?, payload_json = ? WHERE ticket_id = ?",
                (ticket["status"], json.dumps(ticket), ticket_id),
            )
        return ticket
    finally:
        conn.close()


def current_user(config):
    return config["configurable"]["user"]


def can_see(config, restaurant_id):
    user = current_user(config)
    return user["role"] == "support" or user.get("restaurant_id") == restaurant_id


def clean(order_id):
    return str(order_id).strip().lstrip("#")


def _endpoint_for(table: str, key: str) -> tuple[str, str]:
    if table == "restaurants":
        return f"/restaurants/{key}", "restaurants"
    if table == "outlets":
        return f"/outlets/{key}", "outlets"
    if table == "orders":
        if not key:
            return "/orders", "orders_all"
        return f"/orders/{key}", "orders"
    if table == "payments":
        return f"/payments/{key}", "payments"
    if table == "printers":
        return f"/printers/{key}", "printers"
    if table == "kds":
        return f"/kds/{key}", "kds"
    if table == "menus":
        return f"/menus/{key}", "menus"
    if table == "pos_terminals":
        return f"/pos/{key}", "pos_terminals"
    raise ValueError(f"unknown table: {table}")


def _parse_json_dict(resp: httpx.Response, required_keys: set[str]):
    if resp.status_code == 404:
        return None
    if resp.status_code == 504:
        raise TimeoutError("API timeout")
    if resp.status_code >= 500:
        raise ConnectionError(f"API unavailable (HTTP {resp.status_code})")
    if resp.status_code >= 400:
        raise ValueError(f"invalid tool response (HTTP {resp.status_code})")
    data = resp.json()
    if not isinstance(data, dict) or not (required_keys <= set(data.keys())):
        raise ValueError("invalid tool response")
    return data


def read(table, key):
    """Every backend read goes through here via httpx: 3 tries with increasing wait, then a clear error."""
    if not key and table != "orders":
        return None, None
    path, schema_key = _endpoint_for(table, key)
    required = _REQUIRED_KEYS[schema_key]
    error = ""
    for attempt in range(3):
        try:
            resp = get_http_client().get(path)
            data = _parse_json_dict(resp, required)
            if data is None:
                return None, None
            if table == "pos_terminals":
                if not isinstance(data["terminals"], list):
                    raise ValueError("invalid tool response")
                return data["terminals"], None
            if table == "orders" and not key:
                if not isinstance(data["orders"], dict):
                    raise ValueError("invalid tool response")
                return data["orders"], None
            return data, None
        except (httpx.TimeoutException, httpx.HTTPError, TimeoutError, ConnectionError, ValueError, json.JSONDecodeError) as e:
            error = f"{type(e).__name__}: {e}"
            if attempt < 2 and app_config.RETRY_BASE_DELAY > 0:
                time.sleep(app_config.RETRY_BASE_DELAY * (2 ** attempt))
    return None, {"error": error}


def _action_post(path: str, json_body: dict | None = None) -> dict:
    """Execute a mutating backend action once. Actions never retry."""
    try:
        resp = get_http_client().post(path, json=json_body)
        if resp.status_code == 404:
            detail = resp.json().get("detail") if resp.content else None
            if isinstance(detail, dict) and "not_found" in detail:
                return detail
            return {"not_found": path}
        if resp.status_code == 504:
            raise TimeoutError("API timeout")
        if resp.status_code >= 500:
            raise ConnectionError(f"API unavailable (HTTP {resp.status_code})")
        if resp.status_code >= 400:
            raise ValueError(f"invalid tool response (HTTP {resp.status_code})")
        data = resp.json()
        if not isinstance(data, dict) or not any(k in data for k in ("status", "refunded", "not_found")):
            raise ValueError("invalid tool response")
        return data
    except (httpx.TimeoutException, httpx.HTTPError, TimeoutError, ConnectionError, ValueError, json.JSONDecodeError) as e:
        return {"error": f"{type(e).__name__}: {e}"}


def outlet_record(outlet_id, config):
    outlet, error = read("outlets", outlet_id)
    if error:
        return None, error
    if not outlet or not can_see(config, outlet["restaurant_id"]):
        return None, {"not_found": outlet_id}
    return outlet, None


def order_record(order_id, config):
    order_id = clean(order_id)
    order, error = read("orders", order_id)
    if error:
        return None, error
    if not order or not can_see(config, order["restaurant_id"]):
        return None, {"not_found": order_id}
    return {"order_id": order_id, **order}, None


def printer_record(printer_id, config):
    printer, error = read("printers", printer_id)
    if error:
        return None, error
    if not printer or outlet_record(printer["outlet_id"], config)[1]:
        return None, {"not_found": printer_id}
    return {"printer_id": printer_id, **printer}, None


def outlet_table(table, outlet_id, config):
    _, error = outlet_record(outlet_id, config)
    if error:
        return error
    row, error = read(table, outlet_id)
    if error:
        return error
    return row


# ---------- read tools ----------
@tool
def get_restaurant(config: RunnableConfig, restaurant_id: Optional[str] = None) -> dict:
    """Get a restaurant and its outlet IDs. Leave restaurant_id empty for the user's own restaurant."""
    rid = restaurant_id or current_user(config).get("restaurant_id")
    if not rid:
        return {"not_found": rid}
    restaurant, error = read("restaurants", rid)
    if error:
        return error
    if not restaurant or not can_see(config, rid):
        return {"not_found": rid}
    return {"restaurant_id": rid, **restaurant}


@tool
def get_outlet(outlet_id: str, config: RunnableConfig) -> dict:
    """Get an outlet (like O1) with its printers and POS terminals."""
    outlet, error = outlet_record(outlet_id, config)
    if error:
        return error
    return {"outlet_id": outlet_id, **outlet}


@tool
def get_recent_orders(config: RunnableConfig) -> dict:
    """List the latest orders of the user's restaurant, newest first."""
    orders, error = read("orders", "")
    if error:
        return error
    rows = [
        {
            "order_id": k,
            "outlet_id": v.get("outlet_id"),
            "status": v.get("status"),
            "sync_status": v.get("sync_status"),
            "kds_status": v.get("kds_status"),
            "total": v.get("total"),
            "placed_at": v.get("placed_at"),
        }
        for k, v in (orders or {}).items()
        if can_see(config, v["restaurant_id"])
    ]
    return {"orders": sorted(rows, key=lambda r: r["placed_at"], reverse=True)[:8]}


@tool
def get_order(order_id: str, config: RunnableConfig) -> dict:
    """Get full details of one order."""
    order, error = order_record(order_id, config)
    return error or order


@tool
def get_order_status(order_id: str, config: RunnableConfig) -> dict:
    """Get order, sync and kitchen status of one order."""
    order, error = order_record(order_id, config)
    return error or {k: order[k] for k in ("order_id", "status", "sync_status", "kds_status")}


@tool
def get_payment_status(order_id: str, config: RunnableConfig) -> dict:
    """Get the payment of one order."""
    order, error = order_record(order_id, config)
    if error:
        return error
    payment, error = read("payments", order["order_id"])
    if error:
        return error
    if not payment:
        return {"order_id": order["order_id"], "status": "no payment record"}
    return {"order_id": order["order_id"], **payment}


@tool
def get_printer_status(printer_id: str, config: RunnableConfig) -> dict:
    """Get status of one printer (like P1)."""
    printer, error = printer_record(printer_id, config)
    return error or printer


@tool
def get_last_successful_print(printer_id: str, config: RunnableConfig) -> dict:
    """Get the last time a printer printed successfully."""
    printer, error = printer_record(printer_id, config)
    return error or {"printer_id": printer_id, "last_successful_print": printer["last_successful_print"]}


@tool
def get_kds_status(outlet_id: str, config: RunnableConfig) -> dict:
    """Get the kitchen display (KDS) status of an outlet."""
    return outlet_table("kds", outlet_id, config)


@tool
def get_menu_status(outlet_id: str, config: RunnableConfig) -> dict:
    """Get the menu of an outlet: items, prices, stock, online availability, unpublished changes."""
    return outlet_table("menus", outlet_id, config)


@tool
def get_pos_status(outlet_id: str, config: RunnableConfig) -> dict:
    """Get the POS terminals of an outlet."""
    rows = outlet_table("pos_terminals", outlet_id, config)
    return {"outlet_id": outlet_id, "terminals": rows} if isinstance(rows, list) else rows


# ---------- refunds ----------
def refund_state(order_id, config):
    """(eligible, reason, amount). Used by the tools and by the permission check."""
    order, error = order_record(order_id, config)
    if error:
        return False, "payment service unavailable" if "error" in error else "order not found", 0
    payment, error = read("payments", order["order_id"])
    if error:
        return False, "payment service unavailable", 0
    if not payment:
        return False, "no payment record", 0
    if payment["refunded"]:
        return False, "already refunded", 0
    if payment["status"] != "success":
        return False, "payment is not successful", 0
    if order["status"] not in ("failed", "cancelled"):
        return False, "order is not failed or cancelled", 0
    return True, "eligible", payment["amount"]


@tool
def check_refund_eligibility(order_id: str, config: RunnableConfig) -> dict:
    """Check if an order can be refunded."""
    ok, reason, amount = refund_state(order_id, config)
    return {"order_id": clean(order_id), "eligible": ok, "reason": reason, "amount": amount}


@tool
def calculate_refund(order_id: str, config: RunnableConfig) -> dict:
    """Calculate the refund amount of an order."""
    order, error = order_record(order_id, config)
    if error:
        reason = "payment service unavailable" if "error" in error else "order not found"
        return {"order_id": clean(order_id), "refund_amount": 0, "reason": reason}
    ok, reason, amount = refund_state(order_id, config)
    if not ok:
        return {"order_id": clean(order_id), "refund_amount": 0, "reason": reason}
    return {
        "order_id": order["order_id"],
        "refund_amount": amount,
        "gst_included": order["gst"],
    }


@tool
def execute_refund(order_id: str, config: RunnableConfig) -> dict:
    """Refund an order. The system asks for approval by itself."""
    if current_user(config)["role"] == "staff":
        return {"refunded": False, "reason": "staff cannot issue refunds"}
    ok, reason, _ = refund_state(order_id, config)
    if not ok:
        return {"refunded": False, "reason": reason}
    return _action_post(f"/actions/execute-refund/{clean(order_id)}")


# ---------- actions ----------
@tool
def send_test_print(printer_id: str, config: RunnableConfig) -> dict:
    """Send a test page to a printer."""
    printer, error = printer_record(printer_id, config)
    if error:
        return error
    return _action_post(f"/actions/send-test-print/{printer['printer_id']}")


@tool
def retry_order_sync(order_id: str, config: RunnableConfig) -> dict:
    """Retry syncing an order to the POS. Needs user confirmation."""
    order, error = order_record(order_id, config)
    if error:
        return error
    return _action_post(f"/actions/retry-order-sync/{order['order_id']}")


@tool
def resend_order_to_kds(order_id: str, config: RunnableConfig) -> dict:
    """Send an order to the kitchen screen again. Needs user confirmation."""
    order, error = order_record(order_id, config)
    if error:
        return error
    return _action_post(f"/actions/resend-order-to-kds/{order['order_id']}")


@tool
def publish_menu(outlet_id: str, config: RunnableConfig) -> dict:
    """Publish the menu changes of an outlet to online ordering. Needs user confirmation."""
    _, error = outlet_record(outlet_id, config)
    if error:
        return error
    return _action_post(f"/actions/publish-menu/{outlet_id}")


@tool
def mark_item_sold_out(outlet_id: str, item_name: str, config: RunnableConfig) -> dict:
    """Mark a menu item sold out so customers cannot order it. Needs user confirmation."""
    _, error = outlet_record(outlet_id, config)
    if error:
        return error
    return _action_post(f"/actions/mark-item-sold-out/{outlet_id}", json_body={"item_name": item_name})


# ---------- human handoff ----------
def make_ticket(config, issue, reason, priority="normal", db_path: Path | str | None = None, **details):
    user = current_user(config)
    created_at = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    conn = _connect_ticket_db(db_path)
    try:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO tickets (ticket_id, status, priority, reason, issue, user_id, restaurant_id, payload_json, created_at)
                VALUES (NULL, 'open', ?, ?, ?, ?, ?, '{}', ?)
                """,
                (priority, reason, issue, user["id"], user.get("restaurant_id"), created_at),
            )
            seq = cur.lastrowid
            ticket_id = f"TKT-{seq:03d}"
            ticket = {
                "ticket_id": ticket_id,
                "status": "open",
                "priority": priority,
                "reason": reason,
                "issue": issue,
                "user": user["id"],
                "restaurant_id": user.get("restaurant_id"),
                "created_at": created_at,
                **details,
            }
            conn.execute(
                "UPDATE tickets SET ticket_id = ?, payload_json = ? WHERE seq = ?",
                (ticket_id, json.dumps(ticket), seq),
            )
        return ticket
    finally:
        conn.close()


@tool
def create_support_ticket(issue: str, priority: Literal["normal", "high", "urgent"], config: RunnableConfig) -> dict:
    """Create a ticket for a human support agent. Use only when the user asks for a human."""
    return make_ticket(config, issue, "user asked for a human", priority)


TOOLS = [
    get_restaurant,
    get_outlet,
    get_recent_orders,
    get_order,
    get_order_status,
    get_payment_status,
    get_printer_status,
    get_last_successful_print,
    get_kds_status,
    get_menu_status,
    get_pos_status,
    check_refund_eligibility,
    calculate_refund,
    execute_refund,
    send_test_print,
    retry_order_sync,
    resend_order_to_kds,
    publish_menu,
    mark_item_sold_out,
    create_support_ticket,
]
TOOL_MAP = {t.name: t for t in TOOLS}
