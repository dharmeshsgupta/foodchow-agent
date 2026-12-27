"""Permission rules enforced in Python code (moved from notebook Cell 9)."""

from app.tools import TOOL_MAP, current_user, refund_state

REFUND_LIMIT = 500  # example value: above this, a FoodChow support person must approve
NEEDS_CONFIRM = {"retry_order_sync", "resend_order_to_kds", "publish_menu", "mark_item_sold_out"}


def check_permission(name, args, config):
    """Return (level, reason). level: allow, confirm, support_approval or deny."""
    if name not in TOOL_MAP:
        return "deny", "unknown tool"
    role = current_user(config)["role"]
    if name == "execute_refund":
        if role == "staff":
            return "deny", "staff cannot issue refunds"
        ok, reason, amount = refund_state(args.get("order_id", ""), config)
        if not ok:
            return "deny", reason
        if amount > REFUND_LIMIT and role != "support":
            return "support_approval", f"refund of Rs {amount} is above Rs {REFUND_LIMIT}"
        return "confirm", f"refund of Rs {amount}"
    if name in NEEDS_CONFIRM:
        return "confirm", "this changes live data"
    return "allow", ""

