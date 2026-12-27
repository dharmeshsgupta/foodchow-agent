import time

from app.rag import DATA
from app.tools import (
    FAIL,
    calculate_refund,
    check_refund_eligibility,
    create_support_ticket,
    execute_refund,
    get_menu_status,
    get_order,
    get_payment_status,
    get_pos_status,
    get_printer_status,
    get_ticket,
    list_tickets,
    make_ticket,
    mark_item_sold_out,
    publish_menu,
    read,
    resend_order_to_kds,
    retry_order_sync,
    send_test_print,
)


def _cfg(user_id: str):
    return {"configurable": {"user": {"id": user_id, **DATA["users"][user_id]}}}


def test_notebook_tool_checks():
    u2 = _cfg("U2")
    menu = get_menu_status.invoke({"outlet_id": "O1"}, u2)
    assert "Paneer Tikka" in str(menu)
    assert all(
        {"name", "pos_price", "online_price", "stock", "online_available"} <= set(item.keys())
        for item in menu["items"]
    )

    res = send_test_print.invoke({"printer_id": "P1"}, u2)
    assert res.get("status") != "success"
    assert DATA["printers"]["P1"]["status"] == "offline"

    calc = calculate_refund.invoke({"order_id": "1025"}, u2)
    assert "error" not in calc
    assert calc["refund_amount"] == 350


def test_offline_devices_always_fail():
    u2 = _cfg("U2")
    assert send_test_print.invoke({"printer_id": "P3"}, u2)["status"] == "failed"
    assert retry_order_sync.invoke({"order_id": "1026"}, u2)["status"] == "failed"
    assert resend_order_to_kds.invoke({"order_id": "1026"}, u2)["status"] == "failed"


def test_cross_restaurant_isolation():
    u2 = _cfg("U2")
    s1 = _cfg("S1")
    assert get_order.invoke({"order_id": "2001"}, u2) == {"not_found": "2001"}
    assert get_order.invoke({"order_id": "2001"}, s1)["order_id"] == "2001"
    assert get_printer_status.invoke({"printer_id": "P4"}, u2) == {"not_found": "P4"}


def test_refund_eligibility_and_staff_block():
    u1 = _cfg("U1")
    u2 = _cfg("U2")
    assert check_refund_eligibility.invoke({"order_id": "1027"}, u2)["eligible"] is False
    assert execute_refund.invoke({"order_id": "1025"}, u1)["refunded"] is False
    assert DATA["payments"]["1025"]["refunded"] is False


def test_menu_actions_update_mock_state():
    u2 = _cfg("U2")
    res = mark_item_sold_out.invoke({"outlet_id": "O1", "item_name": "Masala Dosa"}, u2)
    assert res["status"] == "success"
    pub = publish_menu.invoke({"outlet_id": "O1"}, u2)
    assert pub["status"] == "success"
    assert DATA["menus"]["O1"]["unpublished_changes"] is False


def test_failure_modes_and_retry_backoff(monkeypatch):
    u2 = _cfg("U2")
    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

    for mode in ("timeout", "unavailable", "invalid_json", "invalid_response"):
        sleeps.clear()
        FAIL["mode"] = mode
        _, err = read("orders", "1024")
        assert err is not None and "error" in err
        assert len(sleeps) == 2
        assert sleeps[1] > sleeps[0]

    FAIL["mode"] = "conflict"
    pay = get_payment_status.invoke({"order_id": "1024"}, u2)
    assert pay["conflict"] is True
    assert pay["gateway_status"] == "failed"


def test_pos_status_returns_all_offline_at_o2():
    res = get_pos_status.invoke({"outlet_id": "O2"}, _cfg("U2"))
    assert len(res["terminals"]) == 2
    assert all(t["status"] == "offline" for t in res["terminals"])


def test_sqlite_ticket_store_unique_ids_across_calls():
    u2 = _cfg("U2")
    t1 = make_ticket(u2, "Printer offline", "backend failure", priority="normal")
    t2 = create_support_ticket.invoke({"issue": "Need help", "priority": "high"}, u2)
    assert t1["ticket_id"] == "TKT-001"
    assert t2["ticket_id"] == "TKT-002"
    assert len(list_tickets()) == 2
    assert get_ticket("TKT-001")["issue"] == "Printer offline"
    assert get_ticket("TKT-002")["priority"] == "high"

