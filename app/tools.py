"""Tools and SQLite ticket store (moved from notebook Cell 8 with SQLite ticket trap fixed)."""

import copy
import datetime
import json
import sqlite3
import time
from pathlib import Path
from typing import Literal, Optional

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

import app.config as app_config
from app.rag import DATA

FAIL = {"mode": None}  # None, "timeout", "unavailable", "invalid_json", "invalid_response", "conflict"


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
    with _connect_ticket_db(db_path) as conn:
        rows = conn.execute("SELECT payload_json FROM tickets ORDER BY seq ASC").fetchall()
    return [json.loads(r[0]) for r in rows]


def get_ticket(ticket_id: str, db_path: Path | str | None = None) -> dict | None:
    with _connect_ticket_db(db_path) as conn:
        row = conn.execute("SELECT payload_json FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
    return json.loads(row[0]) if row else None


def current_user(config):
    return config["configurable"]["user"]


def can_see(config, restaurant_id):
    user = current_user(config)
    return user["role"] == "support" or user.get("restaurant_id") == restaurant_id


def clean(order_id):
    return str(order_id).strip().lstrip("#")


def read(table, key):
    """Every backend read goes through here: 3 tries, waiting a little longer each time, then a clear error."""
    error = ""
    for attempt in range(3):
        try:
            if FAIL["mode"] == "timeout":
                raise TimeoutError("API timeout")
            if FAIL["mode"] == "unavailable":
                raise ConnectionError("API unavailable")
            if FAIL["mode"] == "invalid_json":
                json.loads("{not json")
            if FAIL["mode"] == "invalid_response":
                raise ValueError("invalid tool response")
            return copy.deepcopy(DATA[table].get(key)), None
        except (TimeoutError, ConnectionError, ValueError) as e:
            error = f"{type(e).__name__}: {e}"
            if attempt < 2 and app_config.RETRY_BASE_DELAY > 0:
                time.sleep(app_config.RETRY_BASE_DELAY * (2 ** attempt))
    return None, {"error": error}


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


def all_pos_offline(outlet_id):
    terminals = DATA["pos_terminals"].get(outlet_id, [])
    return bool(terminals) and all(t["status"] == "offline" for t in terminals)


# ---------- read tools ----------
@tool
def get_restaurant(config: RunnableConfig, restaurant_id: Optional[str] = None) -> dict:
    """Get a restaurant and its outlet IDs. Leave restaurant_id empty for the user's own restaurant."""
    rid = restaurant_id or current_user(config).get("restaurant_id")
    restaurant, error = read("restaurants", rid)
    if error:
        return error
    if not restaurant or not can_see(config, rid):
        return {"not_found": rid}
    outlets = {o: v["name"] for o, v in DATA["outlets"].items() if v["restaurant_id"] == rid}
    return {"restaurant_id": rid, **restaurant, "outlets": outlets}


@tool
def get_outlet(outlet_id: str, config: RunnableConfig) -> dict:
    """Get an outlet (like O1) with its printers and POS terminals."""
    outlet, error = outlet_record(outlet_id, config)
    if error:
        return error
    printers = {p: v["name"] for p, v in DATA["printers"].items() if v["outlet_id"] == outlet_id}
    return {
        "outlet_id": outlet_id,
        **outlet,
        "printers": printers,
        "pos_terminals": DATA["pos_terminals"].get(outlet_id, []),
    }


@tool
def get_recent_orders(config: RunnableConfig) -> dict:
    """List the latest orders of the user's restaurant, newest first."""
    _, error = read("orders", "")
    if error:
        return error
    rows = [
        {"order_id": k, "status": v["status"], "total": v["total"], "placed_at": v["placed_at"]}
        for k, v in DATA["orders"].items()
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
    result = {"order_id": order["order_id"], **payment}
    if FAIL["mode"] == "conflict":
        result.update(gateway_status="failed", conflict=True)
    return result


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
    ok, reason, amount = refund_state(order_id, config)
    if not ok:
        return {"order_id": clean(order_id), "refund_amount": 0, "reason": reason}
    return {
        "order_id": clean(order_id),
        "refund_amount": amount,
        "gst_included": DATA["orders"][clean(order_id)]["gst"],
    }


@tool
def execute_refund(order_id: str, config: RunnableConfig) -> dict:
    """Refund an order. The system asks for approval by itself."""
    if current_user(config)["role"] == "staff":
        return {"refunded": False, "reason": "staff cannot issue refunds"}
    ok, reason, amount = refund_state(order_id, config)
    if not ok:
        return {"refunded": False, "reason": reason}
    DATA["payments"][clean(order_id)]["refunded"] = True
    return {"refunded": True, "order_id": clean(order_id), "amount": amount}


# ---------- actions ----------
@tool
def send_test_print(printer_id: str, config: RunnableConfig) -> dict:
    """Send a test page to a printer."""
    printer, error = printer_record(printer_id, config)
    if error:
        return error
    if printer["status"] != "online":
        return {"status": "failed", "reason": f"printer is {printer['status']}, nothing was printed"}
    DATA["printers"][printer_id]["last_successful_print"] = datetime.datetime.now().isoformat(timespec="seconds")
    return {"status": "success", "printer_id": printer_id}


@tool
def retry_order_sync(order_id: str, config: RunnableConfig) -> dict:
    """Retry syncing an order to the POS. Needs user confirmation."""
    order, error = order_record(order_id, config)
    if error:
        return error
    if all_pos_offline(order["outlet_id"]):
        return {"status": "failed", "reason": "all POS terminals of this outlet are offline"}
    DATA["orders"][order["order_id"]]["sync_status"] = "synced"
    return {"status": "success", "order_id": order["order_id"], "sync_status": "synced"}


@tool
def resend_order_to_kds(order_id: str, config: RunnableConfig) -> dict:
    """Send an order to the kitchen screen again. Needs user confirmation."""
    order, error = order_record(order_id, config)
    if error:
        return error
    kds = DATA["kds"].get(order["outlet_id"], {})
    if kds.get("status") != "online" or (order["channel"] == "online" and not kds.get("receive_online_orders")):
        return {"status": "failed", "reason": "kitchen screen is offline or does not receive online orders"}
    DATA["orders"][order["order_id"]]["kds_status"] = "sent"
    return {"status": "success", "order_id": order["order_id"], "kds_status": "sent"}


@tool
def publish_menu(outlet_id: str, config: RunnableConfig) -> dict:
    """Publish the menu changes of an outlet to online ordering. Needs user confirmation."""
    _, error = outlet_record(outlet_id, config)
    if error:
        return error
    menu = DATA["menus"].get(outlet_id)
    if not menu:
        return {"not_found": outlet_id}
    for item in menu["items"]:
        item["online_price"] = item["pos_price"]
        if item["stock"] == "sold_out":
            item["online_available"] = False
    menu["unpublished_changes"] = False
    return {"status": "success", "outlet_id": outlet_id}


@tool
def mark_item_sold_out(outlet_id: str, item_name: str, config: RunnableConfig) -> dict:
    """Mark a menu item sold out so customers cannot order it. Needs user confirmation."""
    _, error = outlet_record(outlet_id, config)
    if error:
        return error
    for item in DATA["menus"].get(outlet_id, {}).get("items", []):
        if item["name"].lower() == item_name.lower():
            item["stock"], item["online_available"] = "sold_out", False
            return {"status": "success", "item": item["name"], "online_available": False}
    return {"not_found": item_name}


# ---------- human handoff ----------
def make_ticket(config, issue, reason, priority="normal", db_path: Path | str | None = None, **details):
    user = current_user(config)
    created_at = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    with _connect_ticket_db(db_path) as conn:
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
        conn.commit()
    return ticket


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
