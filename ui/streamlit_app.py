"""Streamlit dashboard for the FoodChow AI Support Agent (uses Support API on port 8000)."""

import json
import os
import uuid
from pathlib import Path
from typing import Optional

import httpx
import streamlit as st

DEFAULT_API_URL = os.getenv("FOODCHOW_SUPPORT_API_URL") or "http://127.0.0.1:8000"
REQUEST_TIMEOUT = 180.0
USERS_FILE = Path(__file__).resolve().parent.parent / "foodchow_mock_data" / "data" / "users.json"

FALLBACK_USERS = {
    "U1": {"name": "Ravi", "role": "staff", "restaurant_id": "R1"},
    "U2": {"name": "Priya", "role": "manager", "restaurant_id": "R1"},
    "U3": {"name": "Amit", "role": "manager", "restaurant_id": "R2"},
    "S1": {"name": "Neha", "role": "support", "restaurant_id": None},
}


def load_users(users_path: Path = USERS_FILE) -> dict:
    if users_path.exists():
        with open(users_path, encoding="utf-8") as f:
            return json.load(f)
    return dict(FALLBACK_USERS)


def _client(base_url: str, client: Optional[httpx.Client] = None) -> tuple[httpx.Client, bool]:
    if client is not None:
        return client, False
    return httpx.Client(base_url=base_url.rstrip("/"), timeout=REQUEST_TIMEOUT, trust_env=False), True


def _raise_for_api_error(resp: httpx.Response):
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise RuntimeError(f"HTTP {resp.status_code}: {detail}")


def check_health(base_url: str = DEFAULT_API_URL, client: Optional[httpx.Client] = None) -> dict:
    c, close_after = _client(base_url, client)
    try:
        resp = c.get("/health")
        _raise_for_api_error(resp)
        return resp.json()
    finally:
        if close_after:
            c.close()


def send_chat(
    user_id: str,
    thread_id: str,
    message: str,
    base_url: str = DEFAULT_API_URL,
    client: Optional[httpx.Client] = None,
) -> dict:
    c, close_after = _client(base_url, client)
    try:
        resp = c.post(
            "/chat",
            headers={"X-User-Id": user_id},
            json={"thread_id": thread_id, "message": message},
        )
        _raise_for_api_error(resp)
        return resp.json()
    finally:
        if close_after:
            c.close()


def send_approval(
    approver_id: str,
    conversation_user_id: str,
    thread_id: str,
    approved: bool,
    base_url: str = DEFAULT_API_URL,
    client: Optional[httpx.Client] = None,
) -> dict:
    c, close_after = _client(base_url, client)
    try:
        resp = c.post(
            "/approve",
            headers={"X-User-Id": approver_id},
            json={
                "conversation_user_id": conversation_user_id,
                "thread_id": thread_id,
                "approved": approved,
            },
        )
        _raise_for_api_error(resp)
        return resp.json()
    finally:
        if close_after:
            c.close()


def fetch_conversation(
    user_id: str,
    thread_id: str,
    owner_user_id: Optional[str] = None,
    base_url: str = DEFAULT_API_URL,
    client: Optional[httpx.Client] = None,
) -> dict:
    c, close_after = _client(base_url, client)
    try:
        params = {"user_id": owner_user_id} if owner_user_id else None
        resp = c.get(f"/conversations/{thread_id}", headers={"X-User-Id": user_id}, params=params)
        _raise_for_api_error(resp)
        return resp.json()
    finally:
        if close_after:
            c.close()


def fetch_tickets(
    user_id: str,
    base_url: str = DEFAULT_API_URL,
    client: Optional[httpx.Client] = None,
) -> list[dict]:
    c, close_after = _client(base_url, client)
    try:
        resp = c.get("/tickets", headers={"X-User-Id": user_id})
        _raise_for_api_error(resp)
        return resp.json().get("tickets", [])
    finally:
        if close_after:
            c.close()


def fetch_ticket(
    user_id: str,
    ticket_id: str,
    base_url: str = DEFAULT_API_URL,
    client: Optional[httpx.Client] = None,
) -> dict:
    c, close_after = _client(base_url, client)
    try:
        resp = c.get(f"/tickets/{ticket_id}", headers={"X-User-Id": user_id})
        _raise_for_api_error(resp)
        return resp.json()
    finally:
        if close_after:
            c.close()


def send_ticket_reply(
    user_id: str,
    ticket_id: str,
    message: str,
    resolve: bool = True,
    base_url: str = DEFAULT_API_URL,
    client: Optional[httpx.Client] = None,
) -> dict:
    c, close_after = _client(base_url, client)
    try:
        resp = c.post(
            f"/tickets/{ticket_id}/reply",
            headers={"X-User-Id": user_id},
            json={"message": message, "resolve": resolve},
        )
        _raise_for_api_error(resp)
        return resp.json()
    finally:
        if close_after:
            c.close()


def _init_state():
    api_url = os.getenv("FOODCHOW_SUPPORT_API_URL") or DEFAULT_API_URL
    defaults = {
        "api_url": api_url,
        "thread_id": f"chat-{uuid.uuid4().hex[:6]}",
        "messages": [],
        "trace": [],
        "last_status": None,
        "last_confidence": None,
        "last_specialist": None,
        "last_tokens": None,
        "token_totals": None,
        "pending_approval": None,
        "approval_owner_id": None,
        "last_ticket_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_chat_state():
    st.session_state["thread_id"] = f"chat-{uuid.uuid4().hex[:6]}"
    st.session_state["messages"] = []
    st.session_state["trace"] = []
    st.session_state["last_status"] = None
    st.session_state["last_confidence"] = None
    st.session_state["last_specialist"] = None
    st.session_state["last_tokens"] = None
    st.session_state["token_totals"] = None
    st.session_state["pending_approval"] = None
    st.session_state["approval_owner_id"] = None
    st.session_state["last_ticket_id"] = None


def _on_user_change():
    users = load_users()
    selected = st.session_state.get("selected_user")
    if not selected or selected not in users:
        return
    owner_options = [uid for uid in users if users[uid]["role"] != "support"] or list(users.keys())
    if users[selected]["role"] != "support":
        _reset_chat_state()
    elif st.session_state.get("approval_owner_id") in owner_options:
        st.session_state["support_target_user"] = st.session_state["approval_owner_id"]


def _apply_turn_result(res: dict, owner_id: str):
    st.session_state["last_status"] = res.get("status")
    st.session_state["last_confidence"] = res.get("confidence")
    st.session_state["last_specialist"] = res.get("specialist")
    st.session_state["last_tokens"] = res.get("tokens")
    st.session_state["token_totals"] = res.get("token_totals")
    st.session_state["pending_approval"] = res.get("approval")
    st.session_state["approval_owner_id"] = owner_id if res.get("approval") else None
    if res.get("ticket_id"):
        st.session_state["last_ticket_id"] = res["ticket_id"]
    if res.get("trace"):
        st.session_state["trace"] = list(st.session_state["trace"]) + list(res["trace"])
    if res.get("reply"):
        st.session_state["messages"].append({"role": "assistant", "content": res["reply"]})


def main():
    st.set_page_config(page_title="FoodChow AI Support", layout="wide")
    _init_state()
    users = load_users()
    user_ids = list(users.keys())

    with st.sidebar:
        st.title("FoodChow Support")
        api_url = st.text_input("Support API URL", key="api_url")
        try:
            check_health(api_url)
            st.success("Support API online (port 8000)")
        except Exception as e:
            st.error(f"Support API unreachable: {e}")

        selected_user = st.selectbox(
            "Logged-in User",
            options=user_ids,
            index=user_ids.index("U2") if "U2" in user_ids else 0,
            format_func=lambda uid: f"{uid} - {users[uid]['name']} ({users[uid]['role']}, {users[uid].get('restaurant_id') or 'all'})",
            key="selected_user",
            on_change=_on_user_change,
        )
        owner_options = [uid for uid in user_ids if users[uid]["role"] != "support"] or user_ids

        st.text_input("Thread ID", key="thread_id")
        col_new, col_load = st.columns(2)
        col_new.button("New chat", on_click=_reset_chat_state, use_container_width=True)

        load_owner = selected_user
        if users[selected_user]["role"] == "support":
            waiting_owner = st.session_state.get("approval_owner_id")
            default_owner = waiting_owner if waiting_owner in owner_options else owner_options[0]
            load_owner = st.selectbox(
                "Conversation owner (for Load / Approve)",
                options=owner_options,
                index=owner_options.index(default_owner),
                key="support_target_user",
            )

        if col_load.button("Load thread", use_container_width=True):
            try:
                conv = fetch_conversation(
                    user_id=selected_user,
                    thread_id=st.session_state["thread_id"],
                    owner_user_id=load_owner,
                    base_url=api_url,
                )
                st.session_state["messages"] = [
                    {"role": "user" if m["type"] == "human" else "assistant", "content": m["content"]}
                    for m in conv.get("messages", [])
                    if m.get("type") in ("human", "ai") and m.get("content")
                ]
                st.session_state["trace"] = conv.get("trace", [])
                st.session_state["last_confidence"] = conv.get("confidence")
                st.session_state["last_specialist"] = conv.get("specialist")
                st.session_state["token_totals"] = conv.get("token_totals")
                st.session_state["pending_approval"] = conv.get("pending_approval")
                st.session_state["approval_owner_id"] = conv.get("user_id") if conv.get("pending_approval") else None
                st.rerun()
            except Exception as e:
                st.error(f"Could not load thread: {e}")

    tab_chat, tab_tickets = st.tabs(["Chat & Trace", "Tickets (Support)"])

    with tab_chat:
        chat_col, trace_col = st.columns([2, 1])

        with chat_col:
            header_col, refresh_col = st.columns([4, 1])
            with header_col:
                if st.session_state["last_status"] or st.session_state["last_confidence"] or st.session_state["token_totals"]:
                    parts = []
                    if st.session_state["last_status"]:
                        parts.append(f"Status: `{st.session_state['last_status']}`")
                    if st.session_state["last_specialist"]:
                        parts.append(f"Specialist: `{st.session_state['last_specialist']}`")
                    if st.session_state["last_confidence"]:
                        parts.append(f"Confidence: `{st.session_state['last_confidence']}`")
                    if st.session_state["last_ticket_id"]:
                        parts.append(f"Ticket: `{st.session_state['last_ticket_id']}`")
                    if st.session_state["token_totals"]:
                        tot = st.session_state["token_totals"]
                        parts.append(
                            f"Tokens: `in {tot.get('input_tokens', 0)} / out {tot.get('output_tokens', 0)} / total {tot.get('total_tokens', 0)}`"
                        )
                    st.caption(" | ".join(parts))
            if refresh_col.button("Refresh chat", use_container_width=True):
                try:
                    conv = fetch_conversation(
                        user_id=selected_user,
                        thread_id=st.session_state["thread_id"],
                        owner_user_id=load_owner,
                        base_url=api_url,
                    )
                    st.session_state["messages"] = [
                        {"role": "user" if m["type"] == "human" else "assistant", "content": m["content"]}
                        for m in conv.get("messages", [])
                        if m.get("type") in ("human", "ai") and m.get("content")
                    ]
                    st.session_state["trace"] = conv.get("trace", [])
                    st.session_state["last_confidence"] = conv.get("confidence")
                    st.session_state["last_specialist"] = conv.get("specialist")
                    st.session_state["token_totals"] = conv.get("token_totals")
                    st.session_state["pending_approval"] = conv.get("pending_approval")
                    st.session_state["approval_owner_id"] = conv.get("user_id") if conv.get("pending_approval") else None
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not refresh chat: {e}")

            for msg in st.session_state["messages"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            approval = st.session_state.get("pending_approval")
            if approval:
                owner_id = st.session_state.get("approval_owner_id") or selected_user
                if users[selected_user]["role"] == "support":
                    owner_id = st.session_state.get("support_target_user", owner_id)
                st.warning(
                    f"**Approval required ({approval.get('level')})** for `{approval.get('tool')}` "
                    f"with args `{approval.get('args')}` — {approval.get('why')} (thread owner: `{owner_id}`)"
                )
                if approval.get("level") == "support_approval" and users[selected_user]["role"] != "support":
                    if st.button("Send to FoodChow support", type="primary", use_container_width=True):
                        try:
                            with st.spinner("Sending to FoodChow support..."):
                                res = send_approval(
                                    approver_id=selected_user,
                                    conversation_user_id=owner_id,
                                    thread_id=st.session_state["thread_id"],
                                    approved=False,
                                    base_url=api_url,
                                )
                            _apply_turn_result(res, owner_id)
                            st.rerun()
                        except Exception as e:
                            st.error(f"Could not send to support: {e}")
                else:
                    b1, b2 = st.columns(2)
                    if b1.button("Approve", type="primary", use_container_width=True):
                        try:
                            with st.spinner("Submitting approval..."):
                                res = send_approval(
                                    approver_id=selected_user,
                                    conversation_user_id=owner_id,
                                    thread_id=st.session_state["thread_id"],
                                    approved=True,
                                    base_url=api_url,
                                )
                            _apply_turn_result(res, owner_id)
                            st.rerun()
                        except Exception as e:
                            st.error(f"Approval failed: {e}")
                    if b2.button("Reject", use_container_width=True):
                        try:
                            with st.spinner("Submitting rejection..."):
                                res = send_approval(
                                    approver_id=selected_user,
                                    conversation_user_id=owner_id,
                                    thread_id=st.session_state["thread_id"],
                                    approved=False,
                                    base_url=api_url,
                                )
                            _apply_turn_result(res, owner_id)
                            st.rerun()
                        except Exception as e:
                            st.error(f"Rejection failed: {e}")

            prompt = st.chat_input(
                "Please answer the approval first..." if approval else "Ask FoodChow support...",
                disabled=bool(approval),
            )
            if prompt:
                st.session_state["messages"].append({"role": "user", "content": prompt})
                try:
                    with st.spinner("Waiting for FoodChow support..."):
                        res = send_chat(
                            user_id=selected_user,
                            thread_id=st.session_state["thread_id"],
                            message=prompt,
                            base_url=api_url,
                        )
                    _apply_turn_result(res, selected_user)
                    st.rerun()
                except Exception as e:
                    st.error(f"Chat request failed: {e}")

        with trace_col:
            st.subheader("Trace View")
            trace_items = st.session_state.get("trace", [])
            if not trace_items:
                st.info("Send a message to see classification, retrieved KB articles, tool calls, and escalation trace.")
            else:
                for i, line in enumerate(trace_items, start=1):
                    st.code(f"{i}. {line}", language="text", wrap_lines=True)

    with tab_tickets:
        st.subheader("Support Tickets")
        if users[selected_user]["role"] != "support":
            st.info(f"Logged in as `{selected_user}` ({users[selected_user]['role']}). Switch the User picker to `S1` (support) to view tickets.")
        else:
            if st.button("Refresh tickets"):
                st.rerun()
            try:
                tickets = fetch_tickets(selected_user, base_url=api_url)
                if not tickets:
                    st.info("No support tickets yet.")
                else:
                    summary_rows = [
                        {
                            "ticket_id": t.get("ticket_id"),
                            "status": t.get("status"),
                            "priority": t.get("priority"),
                            "reason": t.get("reason"),
                            "user": t.get("user"),
                            "restaurant_id": t.get("restaurant_id"),
                            "created_at": t.get("created_at"),
                        }
                        for t in tickets
                    ]
                    st.dataframe(summary_rows, use_container_width=True, hide_index=True)

                    ticket_ids = [t["ticket_id"] for t in tickets]
                    chosen_id = st.selectbox("Select ticket for full details", options=ticket_ids)
                    detail = fetch_ticket(selected_user, chosen_id, base_url=api_url)
                    st.markdown(f"### {detail['ticket_id']} — {detail.get('reason')}")
                    raw_thread = detail.get("thread_id") or ""
                    owner_prefix = f"{detail.get('user')}-"
                    short_thread = raw_thread[len(owner_prefix):] if raw_thread.startswith(owner_prefix) else raw_thread
                    resolved_note = (
                        f" | **Resolved by:** `{detail.get('resolved_by')}`"
                        if detail.get("resolved_by")
                        else ""
                    )
                    st.write(
                        f"**Status:** `{detail.get('status')}` | **Priority:** `{detail.get('priority')}` | "
                        f"**User:** `{detail.get('user')}` | **Restaurant:** `{detail.get('restaurant_id')}` | "
                        f"**Thread ID:** `{short_thread or 'n/a'}` | **Created:** `{detail.get('created_at')}`{resolved_note}"
                    )
                    st.markdown("**Customer issue:**")
                    st.write(detail.get("issue"))
                    if detail.get("conversation_summary"):
                        st.markdown("**Conversation summary:**")
                        st.text(detail["conversation_summary"])
                    if detail.get("steps_and_tool_results"):
                        st.markdown("**Steps & tool results:**")
                        for step in detail["steps_and_tool_results"]:
                            st.code(step, language="text", wrap_lines=True)
                    if detail.get("order_and_restaurant_info"):
                        st.markdown("**Order & restaurant info:**")
                        st.json(detail["order_and_restaurant_info"])
                    if detail.get("replies"):
                        st.markdown("**Support replies:**")
                        for rep in detail["replies"]:
                            st.info(f"{rep.get('name', rep.get('user'))} ({rep.get('created_at')}): {rep.get('message')}")

                    st.markdown("**Reply to customer:**")
                    reply_text = st.text_area("Message", key=f"ticket_reply_text_{chosen_id}")
                    mark_resolved = st.checkbox("Mark ticket resolved", value=True, key=f"ticket_resolve_{chosen_id}")
                    if st.button("Send reply", type="primary", key=f"send_reply_{chosen_id}"):
                        if not reply_text.strip():
                            st.warning("Please enter a reply message.")
                        else:
                            try:
                                with st.spinner("Sending reply..."):
                                    send_ticket_reply(
                                        user_id=selected_user,
                                        ticket_id=chosen_id,
                                        message=reply_text,
                                        resolve=mark_resolved,
                                        base_url=api_url,
                                    )
                                st.success(f"Reply sent for {chosen_id}" + (" and marked resolved." if mark_resolved else "."))
                                st.rerun()
                            except Exception as e:
                                st.error(f"Could not send reply: {e}")
            except Exception as e:
                st.error(f"Could not load tickets: {e}")


if __name__ == "__main__":
    main()

