# FoodChow AI Support Agent — Architecture Notes

## System Components

1. **Client Layer (`ui/streamlit_app.py`)**
   - Communicates exclusively with the Support API on port `8000` (`REQUEST_TIMEOUT = 180.0`, `trust_env=False`).
   - Provides a user switcher (`U1`, `U2`, `U3`, `S1`), thread controls (`New chat`, `Load thread`), chat UI with loading spinners, `Approve` / `Reject` buttons for LangGraph interrupts, line-wrapped `Trace View`, and a support-only `Tickets` tab.

2. **Support API Layer (`app/main.py`)**
   - FastAPI server on port `8000` with mock `X-User-Id` authentication.
   - Preloads the RAG vectorstore and `MIN_SCORE` via `init_rag()` in its `lifespan` startup hook (skipped only when tests inject custom `search_fn`/`min_score_fn`).
   - Persists LangGraph checkpoints in SQLite (`SqliteSaver` in `foodchow.db`) and logs one JSON line per turn to `logs/turns.jsonl`.

3. **Agent & Policy Layer (`app/graph.py`, `app/permissions.py`, `app/config.py`)**
   - `SafeLLM` tries Gemini (`GEMINI_MODEL`, default `gemini-3.1-flash-lite`), then Hugging Face, then Groq (`openai/gpt-oss-120b`), sanitizing provider-specific fields with `text_only()`.
   - `check_permission()` enforces restaurant/role rules in Python code (`staff` cannot refund; managers confirm `<= 500` Rs; `> 500` Rs requires `support_approval`; mutating sync/KDS/menu tools require `confirm`).
   - `run_tools()` uses a two-pass design so multiple interrupts in one turn collect all human decisions before any tool executes.
   - Code guards prevent false `payment_dispute` classification on refund/deducted-pending messages, block `create_support_ticket` unless the user asked for a human, automatically check `get_payment_status` for stuck/pending/unconfirmed orders, and strip `"Is it resolved?"` whenever a ticket is created.

4. **Tools & Mock Backend (`app/tools.py`, `mock_api/main.py`)**
   - All 20 tools call `mock_api` on port `8001` via `httpx.Client(trust_env=False)`.
   - Reads retry up to 3 times with exponential backoff (`RETRY_BASE_DELAY * 2 ** attempt`) and validate JSON response schemas; actions call `_action_post()` once and never retry.
   - Tickets are stored in a single SQLite `tickets` table with auto-incremented `TKT-XXX` IDs.

