# FoodChow AI Support Agent — Architecture Notes

## Main Parts

1. **Streamlit Dashboard (`ui/streamlit_app.py`)**
   - Talks only to the Support API on port `8000` (`REQUEST_TIMEOUT = 180.0`, `trust_env=False`).
   - Has a user picker (`U1`, `U2`, `U3`, `S1`), `New chat` / `Load thread`, chat with loading spinners, `Approve` / `Reject` buttons, `Confidence` display, line-wrapped `Trace View` (`wrap_lines=True`), and a `Tickets (Support)` tab.

2. **Support API (`app/main.py`)**
   - FastAPI server on port `8000` using `X-User-Id` for mock login.
   - Preloads the embedding model, Chroma vectorstore, and `MIN_SCORE` via `init_rag()` in its `lifespan` startup hook (skipped when tests inject custom `search_fn`/`min_score_fn`).
   - Saves conversation checkpoints in SQLite (`SqliteSaver` in `foodchow.db`) and appends one JSON line per turn to `logs/turns.jsonl`.

3. **Supervisor, Specialists & Permission Rules (`app/graph.py`, `app/permissions.py`, `app/config.py`)**
   - `classify()` acts as supervisor, routing to one of four specialists (`devices`, `ordering`, `payments`, `account`) with scoped tools (`SPECIALIST_TOOLS`) and short domain prompts (`SPECIALIST_PROMPTS`).
   - `trim_messages_at_user_boundary()` keeps only the recent `MAX_HISTORY_MESSAGES` (`8`) cut on a `HumanMessage` boundary; `extract_token_usage()` records per-turn and cumulative tokens.
   - `SafeLLM` orchestrates models per role via `get_llm(role)` and records which model answered each step (plus any earlier failures, with keys redacted via `redact_secrets()`) into `trace`, keeping Gemini's `InMemoryRateLimiter` (`0.2 req/s`) and `text_only()` cleanup for OpenAI-compatible providers. Providers without a key in `.env` are skipped; passing `llm_client` to `build_graph()` routes all roles to that client.

| Role | Model | Backup |
| --- | --- | --- |
| `classify` (router) | `Groq` (`openai/gpt-oss-20b` via `GROQ_ROUTER_MODEL`) | `Gemini` (`gemini-3.1-flash-lite`) -> `Hugging Face` (`openai/gpt-oss-120b`) |
| `devices` specialist | `Gemini` (`gemini-3.1-flash-lite` via `GEMINI_MODEL`) | `Groq` (`openai/gpt-oss-120b` via `GROQ_MODEL`) -> `Hugging Face` (`openai/gpt-oss-120b`) |
| `ordering` specialist | `Gemini` (`gemini-3.1-flash-lite` via `GEMINI_MODEL`) | `Groq` (`openai/gpt-oss-120b` via `GROQ_MODEL`) -> `Hugging Face` (`openai/gpt-oss-120b`) |
| `payments` specialist | `Gemini` (`gemini-3.1-flash-lite` via `GEMINI_MODEL`) | `Groq` (`openai/gpt-oss-120b` via `GROQ_MODEL`) -> `Hugging Face` (`openai/gpt-oss-120b`) |
| `account` specialist | `Gemini` (`gemini-3.1-flash-lite` via `GEMINI_MODEL`) | `Groq` (`openai/gpt-oss-120b` via `GROQ_MODEL`) -> `Hugging Face` (`openai/gpt-oss-120b`) |
   - `check_permission()` enforces rules in Python across all specialists: staff cannot refund, managers confirm up to `500` rupees, refunds over `500` rupees need `support_approval`, and sync/KDS/menu changes need confirmation.
   - `run_tools()` collects all `interrupt(...)` approvals in Pass 1 before running any tool in Pass 2, verifies every successful action via its matching read tool (`ACTION_VERIFY_MAP`), counts verification failures toward 2-strike escalation, and stops at `MAX_TOOL_ROUNDS = 6` with a ticket.
   - `_build_turn_plan()` logs up to 4 checks into `trace` before the first tool call of a turn without an extra model call.
   - Code checks block false `payment_dispute` flags on refund/deducted-pending messages, block `create_support_ticket` unless the user asked for a human, run `get_payment_status` when a stuck/pending order skipped it, and strip `"Is it resolved?"` whenever a ticket is created.

4. **Tools & Mock Backend (`app/tools.py`, `mock_api/main.py`)**
   - All 20 tools call `mock_api` on port `8001` with `httpx.Client(trust_env=False)`.
   - Reads retry 3 times (`0.05s`, `0.10s` wait) and validate response JSON keys; actions run once and never retry.
   - Tickets are saved in one SQLite `tickets` table with unique `TKT-XXX` IDs.
