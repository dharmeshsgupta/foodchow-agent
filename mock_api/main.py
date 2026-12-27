"""Mock FoodChow backend API (port 8001) serving records, actions, and failure test switches."""

import asyncio
import copy
import datetime
import glob
import json
import os
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

import app.config as app_config

FAIL = {"mode": None}  # None, "timeout", "unavailable", "invalid_json", "invalid_response", "conflict"
TIMEOUT_DELAY = app_config.MOCK_API_TIMEOUT_DELAY


def load_mock_data(base_dir: Path | None = None) -> dict:
    root = Path(base_dir) if base_dir is not None else app_config.MOCK_DATA_DIR
    data = {}
    for path in glob.glob(str(root / "data" / "*.json")):
        with open(path, encoding="utf-8") as f:
            data[os.path.splitext(os.path.basename(path))[0]] = json.load(f)
    return data


DATA = load_mock_data()


class FailModeRequest(BaseModel):
    mode: Optional[Literal["timeout", "unavailable", "invalid_json", "invalid_response", "conflict"]] = None


class SoldOutRequest(BaseModel):
    item_name: str


app = FastAPI(title="FoodChow Mock Backend API", version="0.1.0")


async def _maybe_fail():
    mode = FAIL["mode"]
    if mode == "timeout":
        await asyncio.sleep(TIMEOUT_DELAY)
        raise HTTPException(status_code=504, detail="API timeout")
    if mode == "unavailable":
        raise HTTPException(status_code=503, detail="API unavailable")
    if mode == "invalid_json":
        return Response(content="{not json", media_type="application/json", status_code=200)
    if mode == "invalid_response":
        return {"unexpected": "invalid_response"}
    return None


def _all_pos_offline(outlet_id: str) -> bool:
    terminals = DATA["pos_terminals"].get(outlet_id, [])
    return bool(terminals) and all(t["status"] == "offline" for t in terminals)


def _refund_eligible(order_id: str):
    order = DATA["orders"].get(order_id)
    if not order:
        return False, "order not found", 0
    payment = DATA["payments"].get(order_id)
    if not payment:
        return False, "no payment record", 0
    if payment["refunded"]:
        return False, "already refunded", 0
    if payment["status"] != "success":
        return False, "payment is not successful", 0
    if order["status"] not in ("failed", "cancelled"):
        return False, "order is not failed or cancelled", 0
    return True, "eligible", payment["amount"]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/test/fail")
def get_fail_mode():
    return {"mode": FAIL["mode"]}


@app.post("/test/fail")
def set_fail_mode(req: FailModeRequest):
    FAIL["mode"] = req.mode
    return {"mode": FAIL["mode"]}


@app.post("/test/reset")
def reset_data():
    fresh = load_mock_data()
    for key in list(DATA.keys()):
        DATA[key] = fresh.get(key, {})
    for key, value in fresh.items():
        DATA[key] = value
    FAIL["mode"] = None
    return {"status": "reset"}


@app.get("/restaurants/{restaurant_id}")
async def get_restaurant(restaurant_id: str):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    restaurant = DATA["restaurants"].get(restaurant_id)
    if not restaurant:
        raise HTTPException(status_code=404, detail={"not_found": restaurant_id})
    outlets = {o: v["name"] for o, v in DATA["outlets"].items() if v["restaurant_id"] == restaurant_id}
    return {"restaurant_id": restaurant_id, **copy.deepcopy(restaurant), "outlets": outlets}


@app.get("/outlets/{outlet_id}")
async def get_outlet(outlet_id: str):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    outlet = DATA["outlets"].get(outlet_id)
    if not outlet:
        raise HTTPException(status_code=404, detail={"not_found": outlet_id})
    printers = {p: v["name"] for p, v in DATA["printers"].items() if v["outlet_id"] == outlet_id}
    return {
        "outlet_id": outlet_id,
        **copy.deepcopy(outlet),
        "printers": printers,
        "pos_terminals": copy.deepcopy(DATA["pos_terminals"].get(outlet_id, [])),
    }


@app.get("/orders")
async def list_orders():
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    return {"orders": copy.deepcopy(DATA["orders"])}


@app.get("/orders/{order_id}")
async def get_order(order_id: str):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    order = DATA["orders"].get(order_id)
    if not order:
        raise HTTPException(status_code=404, detail={"not_found": order_id})
    return {"order_id": order_id, **copy.deepcopy(order)}


@app.get("/payments/{order_id}")
async def get_payment(order_id: str):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    payment = DATA["payments"].get(order_id)
    if not payment:
        raise HTTPException(status_code=404, detail={"not_found": order_id})
    result = {"order_id": order_id, **copy.deepcopy(payment)}
    if FAIL["mode"] == "conflict":
        result.update(gateway_status="failed", conflict=True)
    return result


@app.get("/printers/{printer_id}")
async def get_printer(printer_id: str):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    printer = DATA["printers"].get(printer_id)
    if not printer:
        raise HTTPException(status_code=404, detail={"not_found": printer_id})
    return {"printer_id": printer_id, **copy.deepcopy(printer)}


@app.get("/kds/{outlet_id}")
async def get_kds(outlet_id: str):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    kds = DATA["kds"].get(outlet_id)
    if not kds:
        raise HTTPException(status_code=404, detail={"not_found": outlet_id})
    return copy.deepcopy(kds)


@app.get("/menus/{outlet_id}")
async def get_menu(outlet_id: str):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    menu = DATA["menus"].get(outlet_id)
    if not menu:
        raise HTTPException(status_code=404, detail={"not_found": outlet_id})
    return copy.deepcopy(menu)


@app.get("/pos/{outlet_id}")
async def get_pos(outlet_id: str):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    if outlet_id not in DATA["outlets"]:
        raise HTTPException(status_code=404, detail={"not_found": outlet_id})
    return {"outlet_id": outlet_id, "terminals": copy.deepcopy(DATA["pos_terminals"].get(outlet_id, []))}


@app.post("/actions/send-test-print/{printer_id}")
async def action_send_test_print(printer_id: str):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    printer = DATA["printers"].get(printer_id)
    if not printer:
        raise HTTPException(status_code=404, detail={"not_found": printer_id})
    if printer["status"] != "online":
        return {"status": "failed", "reason": f"printer is {printer['status']}, nothing was printed"}
    printer["last_successful_print"] = datetime.datetime.now().isoformat(timespec="seconds")
    return {"status": "success", "printer_id": printer_id}


@app.post("/actions/retry-order-sync/{order_id}")
async def action_retry_order_sync(order_id: str):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    order = DATA["orders"].get(order_id)
    if not order:
        raise HTTPException(status_code=404, detail={"not_found": order_id})
    if _all_pos_offline(order["outlet_id"]):
        return {"status": "failed", "reason": "all POS terminals of this outlet are offline"}
    order["sync_status"] = "synced"
    return {"status": "success", "order_id": order_id, "sync_status": "synced"}


@app.post("/actions/resend-order-to-kds/{order_id}")
async def action_resend_order_to_kds(order_id: str):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    order = DATA["orders"].get(order_id)
    if not order:
        raise HTTPException(status_code=404, detail={"not_found": order_id})
    kds = DATA["kds"].get(order["outlet_id"], {})
    if kds.get("status") != "online" or (order["channel"] == "online" and not kds.get("receive_online_orders")):
        return {"status": "failed", "reason": "kitchen screen is offline or does not receive online orders"}
    order["kds_status"] = "sent"
    return {"status": "success", "order_id": order_id, "kds_status": "sent"}


@app.post("/actions/publish-menu/{outlet_id}")
async def action_publish_menu(outlet_id: str):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    menu = DATA["menus"].get(outlet_id)
    if not menu:
        raise HTTPException(status_code=404, detail={"not_found": outlet_id})
    for item in menu["items"]:
        item["online_price"] = item["pos_price"]
        if item["stock"] == "sold_out":
            item["online_available"] = False
    menu["unpublished_changes"] = False
    return {"status": "success", "outlet_id": outlet_id}


@app.post("/actions/mark-item-sold-out/{outlet_id}")
async def action_mark_item_sold_out(outlet_id: str, req: SoldOutRequest):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    menu = DATA["menus"].get(outlet_id)
    if not menu:
        raise HTTPException(status_code=404, detail={"not_found": outlet_id})
    for item in menu.get("items", []):
        if item["name"].lower() == req.item_name.lower():
            item["stock"], item["online_available"] = "sold_out", False
            return {"status": "success", "item": item["name"], "online_available": False}
    return {"not_found": req.item_name}


@app.post("/actions/execute-refund/{order_id}")
async def action_execute_refund(order_id: str):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    ok, reason, amount = _refund_eligible(order_id)
    if not ok:
        return {"refunded": False, "reason": reason}
    DATA["payments"][order_id]["refunded"] = True
    return {"refunded": True, "order_id": order_id, "amount": amount}

