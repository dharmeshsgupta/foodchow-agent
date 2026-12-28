"""Support API (port 8000) with SQLite conversation memory, approvals, tickets, and JSONL turn logs."""

import datetime
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from langchain_core.messages import AIMessage
from langgraph.types import Command
from pydantic import BaseModel

import app.config as app_config
from app.config import AllModelsFailedError, redact_secrets
from app.graph import _strip_resolved_question, build_graph, detect_language, get_sqlite_checkpointer
from app.rag import DATA, get_min_score, init_rag
from app.tools import get_ticket, list_tickets, reply_to_ticket


class ChatRequest(BaseModel):
    thread_id: str
    message: str


class ApproveRequest(BaseModel):
    conversation_user_id: str
    thread_id: str
    approved: bool


class ReplyTicketRequest(BaseModel):
    message: str
    resolve: bool = True


APPROVAL_WAIT_MESSAGES = {
    "en": "Please answer the approval first",
    "hi": "कृपया पहले स्वीकृति (Approve/Reject) का उत्तर दें।",
    "gu": "કૃપા કરીને પહેલા મંજૂરી (Approve/Reject) નો જવાબ આપો.",
}

BUSY_MESSAGES = {
    "en": "The assistant is busy, please try again in a minute",
    "hi": "सहायक अभी व्यस्त है, कृपया एक मिनट में फिर से प्रयास करें।",
    "gu": "સહાયક હાલમાં વ્યસ્ત છે, કૃપા કરીને એક મિનિટમાં ફરી પ્રયાસ કરો.",
}


class ChatResponse(BaseModel):
    reply: str
    status: Literal["answered", "needs_approval", "resolved", "escalated"]
    confidence: Literal["high", "medium", "low"] = "low"
    specialist: Optional[str] = None
    tokens: dict = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    token_totals: dict = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    approval: Optional[dict] = None
    ticket_id: Optional[str] = None
    trace: list[str]


def _sum_tokens(entries: list[dict] | None) -> dict:
    inp = sum(int(e.get("input_tokens", 0)) for e in (entries or []))
    out = sum(int(e.get("output_tokens", 0)) for e in (entries or []))
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}


def compute_confidence(articles: list | None, min_score: float) -> Literal["high", "medium", "low"]:
    """Map top retrieved article score to high / medium / low confidence."""
    if not articles:
        return "low"
    top_score = float(articles[0].get("score", 0.0))
    if top_score < min_score:
        return "low"
    high_cutoff = max(0.65, min_score + 0.15)
    return "high" if top_score >= high_cutoff else "medium"


def _get_user(x_user_id: Optional[str] = Header(default=None, alias="X-User-Id")) -> dict:
    if not x_user_id or x_user_id not in DATA["users"]:
        raise HTTPException(status_code=401, detail="Invalid or missing X-User-Id header")
    return {"id": x_user_id, **DATA["users"][x_user_id]}


def _graph_thread_id(user_id: str, thread_id: str) -> str:
    prefix = f"{user_id}-"
    return thread_id if thread_id.startswith(prefix) else f"{prefix}{thread_id}"


def _extract_turn_tools(messages, start_msg_idx: int):
    tool_calls = []
    tool_results = []
    for msg in messages[start_msg_idx:]:
        if msg.type == "ai" and getattr(msg, "tool_calls", None):
            for call in msg.tool_calls:
                tool_calls.append({"tool": call.get("name"), "args": call.get("args", {})})
        elif msg.type == "tool":
            try:
                parsed = json.loads(msg.content) if isinstance(msg.content, str) else msg.content
            except Exception:
                parsed = msg.content
            tool_results.append({"tool": getattr(msg, "name", None), "result": parsed})
    return tool_calls, tool_results


def _write_turn_log(log_path: Path, entry: dict):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _build_turn_response(
    result: dict,
    seen_trace: int,
    seen_msgs: int,
    seen_perms: int,
    seen_tokens: int,
    thread_id: str,
    user_id: str,
    log_path: Path,
    min_score: float,
    approver_id: Optional[str] = None,
) -> ChatResponse:
    new_trace = list(result.get("trace", [])[seen_trace:])
    new_perms = list(result.get("permission_decisions", [])[seen_perms:])
    all_usage = list(result.get("token_usage", []))
    turn_tokens = _sum_tokens(all_usage[seen_tokens:])
    token_totals = _sum_tokens(all_usage)
    messages = result.get("messages", [])
    tool_calls, tool_results = _extract_turn_tools(messages, seen_msgs)

    ticket_id = None
    for line in new_trace:
        if line.startswith("escalated:"):
            m = re.search(r"(TKT-\d+)", line)
            if m:
                ticket_id = m.group(1)

    if "__interrupt__" in result and result["__interrupt__"]:
        approval = result["__interrupt__"][0].value
        status: Literal["answered", "needs_approval", "resolved", "escalated"] = "needs_approval"
        reply = f"Approval needed ({approval['level']}): {approval['tool']} {approval['args']} ({approval['why']})"
        new_perms = new_perms + [
            {
                "tool": approval["tool"],
                "args": approval["args"],
                "level": approval["level"],
                "decision": "pending_approval",
            }
        ]
    elif ticket_id is not None:
        status = "escalated"
        approval = None
        reply = _strip_resolved_question(messages[-1].text) if messages else ""
    elif "conversation resolved" in new_trace:
        status = "resolved"
        approval = None
        reply = messages[-1].text if messages else ""
    else:
        status = "answered"
        approval = None
        reply = messages[-1].text if messages else ""

    articles = [
        {"id": a.get("id"), "score": round(float(a.get("score", 0.0)), 4)}
        for a in (result.get("articles") or [])
    ]
    confidence = (
        "low"
        if result.get("escalate_reason") == "backend failure"
        else compute_confidence(articles, min_score)
    )
    log_entry = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "thread_id": thread_id,
        "user_id": user_id,
        **({"approver_id": approver_id} if approver_id else {}),
        "status": status,
        "confidence": confidence,
        "category": result.get("category"),
        "specialist": result.get("specialist"),
        "input_tokens": turn_tokens["input_tokens"],
        "output_tokens": turn_tokens["output_tokens"],
        "total_tokens": turn_tokens["total_tokens"],
        "articles": articles,
        "tool_calls": tool_calls,
        "tool_results": tool_results,
        "permission_decisions": new_perms,
        "ticket_id": ticket_id,
    }
    _write_turn_log(log_path, log_entry)

    return ChatResponse(
        reply=reply,
        status=status,
        confidence=confidence,
        specialist=result.get("specialist"),
        tokens=turn_tokens,
        token_totals=token_totals,
        approval=approval,
        ticket_id=ticket_id,
        trace=new_trace,
    )


def create_app(
    llm_client=None,
    db_path: Path | str | None = None,
    log_path: Path | str | None = None,
    search_fn=None,
    min_score_fn=None,
) -> FastAPI:
    runtime = {"graph": None}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if search_fn is None and min_score_fn is None:
            init_rag()
        yield

    api = FastAPI(title="FoodChow Support API", version="0.1.0", lifespan=lifespan)

    def get_graph():
        if runtime["graph"] is None:
            resolved_db = Path(db_path) if db_path is not None else app_config.TICKET_DB_PATH
            saver = get_sqlite_checkpointer(resolved_db)
            runtime["graph"] = build_graph(
                llm_client=llm_client,
                checkpointer=saver,
                search_fn=search_fn,
                min_score_fn=min_score_fn,
                db_path=resolved_db,
            )
        return runtime["graph"]

    def get_log_path() -> Path:
        return Path(log_path) if log_path is not None else app_config.LOG_PATH

    def resolve_min_score() -> float:
        return float(min_score_fn()) if min_score_fn is not None else float(get_min_score())

    def _pending_approval(snapshot):
        if snapshot and snapshot.tasks:
            for task in snapshot.tasks:
                if task.interrupts:
                    return task.interrupts[0].value
        return None

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.post("/chat", response_model=ChatResponse)
    def chat_endpoint(req: ChatRequest, user: dict = Depends(_get_user)):
        graph = get_graph()
        config = {"configurable": {"thread_id": _graph_thread_id(user["id"], req.thread_id), "user": user}}
        snapshot = graph.get_state(config)
        prev = snapshot.values or {}
        pending = _pending_approval(snapshot)
        if pending is not None:
            lang = prev.get("language") or detect_language(req.message)
            return ChatResponse(
                reply=APPROVAL_WAIT_MESSAGES.get(lang, APPROVAL_WAIT_MESSAGES["en"]),
                status="needs_approval",
                confidence=compute_confidence(prev.get("articles"), resolve_min_score()),
                approval=pending,
                ticket_id=None,
                trace=[],
            )

        seen_trace = len(prev.get("trace", []))
        seen_msgs = len(prev.get("messages", []))
        seen_perms = len(prev.get("permission_decisions", []))
        seen_tokens = len(prev.get("token_usage", []))

        try:
            result = graph.invoke({"messages": [("user", req.message)]}, config)
        except AllModelsFailedError as err:
            print(redact_secrets(str(err)), flush=True)
            lang = detect_language(req.message, fallback=prev.get("language", "en"))
            return ChatResponse(
                reply=BUSY_MESSAGES.get(lang, BUSY_MESSAGES["en"]),
                status="answered",
                confidence=compute_confidence(prev.get("articles"), resolve_min_score()),
                token_totals=_sum_tokens(prev.get("token_usage", [])),
                approval=None,
                ticket_id=None,
                trace=["error: all models failed"],
            )
        return _build_turn_response(
            result=result,
            seen_trace=seen_trace,
            seen_msgs=seen_msgs,
            seen_perms=seen_perms,
            seen_tokens=seen_tokens,
            thread_id=req.thread_id,
            user_id=user["id"],
            log_path=get_log_path(),
            min_score=resolve_min_score(),
        )

    @api.post("/approve", response_model=ChatResponse)
    def approve_endpoint(req: ApproveRequest, approver: dict = Depends(_get_user)):
        if req.conversation_user_id not in DATA["users"]:
            raise HTTPException(status_code=404, detail="Conversation user not found")
        if approver["role"] != "support" and approver["id"] != req.conversation_user_id:
            raise HTTPException(status_code=403, detail="Only the conversation owner or support can answer this approval")
        conv_user = {"id": req.conversation_user_id, **DATA["users"][req.conversation_user_id]}

        graph = get_graph()
        config = {
            "configurable": {
                "thread_id": _graph_thread_id(req.conversation_user_id, req.thread_id),
                "user": conv_user,
            }
        }
        snapshot = graph.get_state(config)
        pending = _pending_approval(snapshot)
        if pending is None:
            raise HTTPException(status_code=400, detail="No pending approval for this conversation")

        prev = snapshot.values or {}
        seen_trace = len(prev.get("trace", []))
        seen_msgs = len(prev.get("messages", []))
        seen_perms = len(prev.get("permission_decisions", []))
        seen_tokens = len(prev.get("token_usage", []))

        # Approver's role ALWAYS comes from server data (DATA["users"]), never from request body.
        try:
            result = graph.invoke(
                Command(resume={"approved": bool(req.approved), "role": approver["role"]}),
                config,
            )
        except AllModelsFailedError as err:
            print(redact_secrets(str(err)), flush=True)
            lang = prev.get("language", "en")
            return ChatResponse(
                reply=BUSY_MESSAGES.get(lang, BUSY_MESSAGES["en"]),
                status="answered",
                confidence=compute_confidence(prev.get("articles"), resolve_min_score()),
                token_totals=_sum_tokens(prev.get("token_usage", [])),
                approval=None,
                ticket_id=None,
                trace=["error: all models failed"],
            )
        return _build_turn_response(
            result=result,
            seen_trace=seen_trace,
            seen_msgs=seen_msgs,
            seen_perms=seen_perms,
            seen_tokens=seen_tokens,
            thread_id=req.thread_id,
            user_id=req.conversation_user_id,
            log_path=get_log_path(),
            min_score=resolve_min_score(),
            approver_id=approver["id"],
        )

    @api.get("/conversations/{thread_id}")
    def get_conversation(thread_id: str, user_id: Optional[str] = None, user: dict = Depends(_get_user)):
        owner_id = user_id or user["id"]
        if owner_id != user["id"] and user["role"] != "support":
            raise HTTPException(status_code=404, detail="Conversation not found")
        if owner_id not in DATA["users"]:
            raise HTTPException(status_code=404, detail="Conversation not found")

        graph = get_graph()
        snapshot = graph.get_state({"configurable": {"thread_id": _graph_thread_id(owner_id, thread_id)}})
        values = snapshot.values if snapshot else None
        if not values or not values.get("messages"):
            raise HTTPException(status_code=404, detail="Conversation not found")

        pending = None
        if snapshot.tasks and snapshot.tasks[0].interrupts:
            pending = snapshot.tasks[0].interrupts[0].value

        return {
            "thread_id": thread_id,
            "user_id": owner_id,
            "category": values.get("category"),
            "specialist": values.get("specialist"),
            "language": values.get("language", "en"),
            "confidence": (
                "low"
                if values.get("escalate_reason") == "backend failure"
                else compute_confidence(values.get("articles"), resolve_min_score())
            ),
            "token_totals": _sum_tokens(values.get("token_usage", [])),
            "tickets": values.get("tickets") or {},
            "pending_approval": pending,
            "messages": [
                {
                    "type": m.type,
                    "content": m.text if hasattr(m, "text") else m.content,
                    **({"name": m.name} if getattr(m, "name", None) else {}),
                    **({"tool_calls": m.tool_calls} if getattr(m, "tool_calls", None) else {}),
                }
                for m in values.get("messages", [])
            ],
            "trace": values.get("trace", []),
        }

    @api.get("/tickets")
    def list_all_tickets(user: dict = Depends(_get_user)):
        if user["role"] != "support":
            raise HTTPException(status_code=403, detail="Support role required")
        resolved_db = Path(db_path) if db_path is not None else app_config.TICKET_DB_PATH
        return {"tickets": list_tickets(resolved_db)}

    @api.get("/tickets/{ticket_id}")
    def get_single_ticket(ticket_id: str, user: dict = Depends(_get_user)):
        if user["role"] != "support":
            raise HTTPException(status_code=403, detail="Support role required")
        resolved_db = Path(db_path) if db_path is not None else app_config.TICKET_DB_PATH
        ticket = get_ticket(ticket_id, resolved_db)
        if not ticket:
            raise HTTPException(status_code=404, detail="Ticket not found")
        return ticket

    @api.post("/tickets/{ticket_id}/reply")
    def reply_ticket(ticket_id: str, req: ReplyTicketRequest, user: dict = Depends(_get_user)):
        if user["role"] != "support":
            raise HTTPException(status_code=403, detail="Support role required")
        if not req.message.strip():
            raise HTTPException(status_code=400, detail="Reply message cannot be empty")
        resolved_db = Path(db_path) if db_path is not None else app_config.TICKET_DB_PATH
        updated = reply_to_ticket(
            ticket_id=ticket_id,
            message=req.message,
            support_user=user,
            resolve=req.resolve,
            db_path=resolved_db,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Ticket not found")

        graph_thread_id = updated.get("thread_id")
        if graph_thread_id:
            graph = get_graph()
            reply_msg = AIMessage(content=f"FoodChow Support ({user['name']}): {req.message.strip()}")
            trace_note = f"support_reply ({ticket_id}): {req.message.strip()[:120]}"
            if req.resolve:
                trace_note += " | ticket resolved"
            graph.update_state(
                {"configurable": {"thread_id": graph_thread_id}},
                {"messages": [reply_msg], "trace": [trace_note]},
            )
        return updated

    return api


app = create_app()

