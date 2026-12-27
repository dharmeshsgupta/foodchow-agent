from app.permissions import check_permission
from app.rag import DATA


def _as(user_id: str):
    return {"configurable": {"user": {"id": user_id, **DATA["users"][user_id]}}}


def test_refund_permissions_match_notebook_assertions():
    assert check_permission("execute_refund", {"order_id": "1026"}, _as("U1"))[0] == "deny"
    assert check_permission("execute_refund", {"order_id": "1025"}, _as("U2"))[0] == "confirm"
    assert check_permission("execute_refund", {"order_id": "1026"}, _as("U2"))[0] == "support_approval"
    assert check_permission("execute_refund", {"order_id": "1027"}, _as("U2"))[0] == "deny"


def test_support_user_can_confirm_large_refund():
    level, _ = check_permission("execute_refund", {"order_id": "1026"}, _as("S1"))
    assert level == "confirm"


def test_action_and_read_tool_permissions():
    assert check_permission("get_order", {"order_id": "1024"}, _as("U1"))[0] == "allow"
    assert check_permission("send_test_print", {"printer_id": "P1"}, _as("U1"))[0] == "allow"
    assert check_permission("create_support_ticket", {"issue": "help", "priority": "normal"}, _as("U1"))[0] == "allow"
    for tool_name in ("retry_order_sync", "resend_order_to_kds", "publish_menu", "mark_item_sold_out"):
        assert check_permission(tool_name, {}, _as("U1"))[0] == "confirm"
    assert check_permission("nonexistent_tool", {}, _as("S1"))[0] == "deny"

