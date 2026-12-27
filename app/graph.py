"""LangGraph support agent (moved from notebook Cells 10-11)."""

import json
import operator
import re
from typing import Annotated, Literal

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from app.config import get_llm
from app.permissions import check_permission
from app.rag import DATA, get_min_score, search_kb
from app.tools import TOOL_MAP, TOOLS, can_see, current_user, make_ticket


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
            "'account_security' = hacked account, unknown login, or account deletion. "
            "A short follow-up keeps the earlier topic."
        )
    )
    search_query: str = Field(description="One standalone search query that uses the chat history")
    says_not_fixed: bool = Field(description="The user says an earlier solution did not work")
    says_fixed: bool = Field(description="The user says the problem is solved and asks for nothing else")
    payment_dispute: bool = Field(description="The user disputes a charge, for example charged twice or wrong amount")


class State(MessagesState):
    category: str
    says_fixed: bool
    articles: list
    trace: Annotated[list, operator.add]
    failed_attempts: int
    escalate_reason: str
    tickets: dict


def transcript(messages, limit=10):
    lines = [
        f"{'User' if m.type == 'human' else 'Assistant'}: {m.text}"
        for m in messages
        if m.type in ("human", "ai") and m.text
    ]
    return "\n".join(lines[-limit:])


def after_classify(state):
    if state["category"] == "account_security":
        return "escalate"  # never act, go to a human
    if state["says_fixed"]:
        return "close"
    if state["category"] == "other":
        return "offtopic"
    return "agent"


def offtopic(state):
    return {
        "messages": [
            AIMessage(
                content=(
                    "I can only help with FoodChow restaurant support: POS, KDS, printers, "
                    "online ordering, payments, menu, setup and accounts."
                )
            )
        ]
    }


def close(state):
    return {
        "messages": [AIMessage(content="Glad it is resolved. I am closing this chat.")],
        "trace": ["conversation resolved"],
    }


PRIORITY = {
    "critical POS outage": "urgent",
    "account security": "high",
    "payment dispute": "high",
    "conflicting payment information": "high",
}


def build_graph(llm_client=None, checkpointer=None, search_fn=None, min_score_fn=None):
    resolve_llm = (lambda: llm_client) if llm_client is not None else get_llm
    kb_search = search_fn or search_kb
    min_score = min_score_fn or get_min_score

    def classify(state):
        triage = resolve_llm().with_structured_output(Triage).invoke([
            ("system", "You classify support chats of FoodChow, a restaurant software company. Classify the LAST user message."),
            ("human", transcript(state["messages"])),
        ])
        articles = kb_search(triage.search_query)
        failed = 0 if triage.says_fixed else state.get("failed_attempts", 0) + int(triage.says_not_fixed)
        reason = ""
        if triage.category == "account_security":
            reason = "account security"
        elif triage.payment_dispute:
            reason = "payment dispute"
        elif failed >= 2:
            reason = "troubleshooting failed twice"
        found = ", ".join(f"{a['id']} ({a['score']:.2f})" for a in articles)
        return {
            "category": triage.category,
            "says_fixed": triage.says_fixed,
            "articles": articles,
            "failed_attempts": failed,
            "escalate_reason": reason,
            "trace": [f"classify: {triage.category} | search: {triage.search_query} | found: {found}"],
        }

    def agent(state, config):
        user = current_user(config)
        threshold = min_score()
        good = [a for a in state["articles"] if a["score"] >= threshold]
        articles = "\n\n".join(f"[{a['id']}] {a['title']}\n{a['text']}" for a in good) or "No matching help article."
        system = f"""You are the FoodChow restaurant support agent. Logged-in user: {user['name']} ({user['role']}).
Rules:
- Use tools to investigate before you answer about an order, payment, printer, kitchen screen, POS or menu.
- Use get_restaurant to learn outlet IDs. If you do not know which outlet or printer, ask one short question.
- For "my previous order", use the chat history and get_recent_orders.
- For a refund: check_refund_eligibility, calculate_refund, then execute_refund. Do not ask for approval in chat, the system does that.
- Use only tool results and the help articles. If a tool returns error or not_found, say so. Never guess.
- Never say an action was done unless the tool result says it succeeded.
- Call create_support_ticket only if the user asks for a human.
- After giving a fix or steps, ask: "Is it resolved?"
- Reply in the user's language, short and clear. Mention the article ID you used.

Help articles:
{articles}"""
        return {"messages": [resolve_llm().bind_tools(TOOLS).invoke([SystemMessage(content=system)] + state["messages"])]}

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
        messages, trace, reason = [], [], state.get("escalate_reason", "")
        for call, level, allowed, why in plan:
            name, args = call["name"], call["args"]
            if name == "create_support_ticket":  # the ticket is built in "escalate", with full context
                result = {"status": "a ticket will be created for the support team"}
                reason = reason or "user asked for a human"
            elif not allowed:
                result = {"denied": why}
            else:
                try:
                    result = TOOL_MAP[name].invoke(args, config)
                except Exception as e:
                    result = {"error": f"{type(e).__name__}: {e}"}
            terminals = result.get("pos_terminals") or result.get("terminals") or []
            if name == "execute_refund" and (
                why == "staff cannot issue refunds" or (level == "support_approval" and not allowed)
            ):
                reason = "refund needs approval"
            if "error" in result or why == "payment service unavailable":
                reason = "backend failure"
            if result.get("conflict"):
                reason = "conflicting payment information"
            if terminals and all(t["status"] == "offline" for t in terminals):
                reason = "critical POS outage"
            text = json.dumps(result)
            messages.append(ToolMessage(content=text, tool_call_id=call["id"], name=name))
            trace.append(f"tool: {name}({args}) -> {text[:200]}")
        return {"messages": messages, "trace": trace, "escalate_reason": reason}

    def escalate(state, config):
        messages, reason = state["messages"], state.get("escalate_reason", "")
        start = max(i for i, m in enumerate(messages) if m.type == "human")
        used_tools = any(m.type == "tool" for m in messages[start:])
        threshold = min_score()
        weak = not state["articles"] or state["articles"][0]["score"] < threshold
        if not reason and weak and not used_tools:
            reason = "low confidence"
        if not reason:
            return {}
        tickets = dict(state.get("tickets") or {})
        if reason not in tickets:  # one ticket per reason in one chat
            user = current_user(config)
            mentioned = set(re.findall(r"\b\d{4}\b", transcript(messages)))
            ticket = make_ticket(
                config,
                messages[start].text,
                reason,
                PRIORITY.get(reason, "normal"),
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
        note = f"I have passed this to FoodChow support. Ticket {tickets[reason]} ({reason})."
        last = messages[-1]
        reply = AIMessage(content=f"{last.text}\n\n{note}", id=last.id) if last.type == "ai" else AIMessage(content=note)
        return {
            "messages": [reply],
            "tickets": tickets,
            "failed_attempts": 0,
            "trace": [f"escalated: {reason} -> {tickets[reason]}"],
        }

    builder = StateGraph(State)
    builder.add_node("classify", classify)
    builder.add_node("agent", agent)
    builder.add_node("tools", run_tools)
    builder.add_node("escalate", escalate)
    builder.add_node("offtopic", offtopic)
    builder.add_node("close", close)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", after_classify, ["agent", "escalate", "offtopic", "close"])
    builder.add_conditional_edges(
        "agent",
        lambda s: "tools" if s["messages"][-1].tool_calls else "escalate",
        ["tools", "escalate"],
    )
    builder.add_edge("tools", "agent")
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

