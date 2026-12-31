# FoodChow AI Support Agent

A restaurant support assistant built with a Python, FastAPI, LangChain, LangGraph, Gemini (with optional Hugging Face and Groq fallbacks), Chroma, SQLite, and Streamlit.

> Extra design notes are in [docs/architecture.md](docs/architecture.md).

---

## 1. What It Does & Agent Workflow

The agent helps FoodChow restaurant staff, managers, and support teams troubleshoot POS terminals, kitchen screens (KDS), printers, online ordering, menus, payments/refunds, outlet setup, and accounts.

- **Searches help articles:** Uses Chroma + local embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) across 19 Markdown articles (`76` chunks).
- **Routes to specialists:** A supervisor (`classify`) sends each chat to one scoped specialist (`devices`, `ordering`, `payments`, or `account`) while keeping chat history in SQLite (`foodchow.db`).
- **Plans, acts, and verifies:** Writes up to 4 checks to the trace before the first tool call (with no extra LLM call), enforces permission rules and human approvals (`interrupt`) in Python code, verifies successful actions using the matching read tool, escalates to a ticket if verification fails twice or after 6 tool rounds, and logs every turn to `logs/turns.jsonl`.
- **Supports handoff & languages:** FoodChow support (`S1`) can inspect full ticket context, reply directly into the customer's chat, and mark tickets resolved. Fixed system replies support English, Hindi, and Gujarati.

```mermaid
flowchart TD
    START((START)) --> classify["classify (supervisor)<br/>(Triage + search_kb + pick specialist)"]
    classify -->|"account_security / human request"| escalate
    classify -->|"says_fixed == true"| close["close<br/>('Glad it is resolved...')"]
    classify -->|"category == 'other'"| offtopic["offtopic<br/>('I can only help with FoodChow...')"]
    classify -->|"pos / kds / printer"| devices["devices specialist<br/>(13 tools, plan max 4 checks)"]
    classify -->|"online_ordering / menu"| ordering["ordering specialist<br/>(11 tools, plan max 4 checks)"]
    classify -->|"payment"| payments["payments specialist<br/>(12 tools, plan max 4 checks)"]
    classify -->|"setup / account"| account["account specialist<br/>(3 tools, plan max 4 checks)"]
    devices & ordering & payments & account -->|"has tool_calls"| tools["run_tools<br/>Pass 1: check_permission + interrupt<br/>Pass 2: act + verify via read tool"]
    tools -->|"rounds < 6"| devices & ordering & payments & account
    tools -->|"rounds >= 6"| escalate["escalate<br/>(save SQLite ticket;<br/>human replies via /tickets/{id}/reply)"]
    devices & ordering & payments & account -->|"no tool_calls"| escalate
    escalate --> END((END))
    close --> END
    offtopic --> END
```

### Multi-LLM Orchestration by Role

| Role | Model | Backup |
| --- | --- | --- |
| `classify` (router) | `Groq` (`openai/gpt-oss-20b` via `GROQ_ROUTER_MODEL`) | `Gemini` (`gemini-3.1-flash-lite`) -> `Hugging Face` (`openai/gpt-oss-120b`) |
| `devices` specialist | `Gemini` (`gemini-3.1-flash-lite` via `GEMINI_MODEL`) | `Groq` (`openai/gpt-oss-120b` via `GROQ_MODEL`) -> `Hugging Face` (`openai/gpt-oss-120b`) |
| `ordering` specialist | `Gemini` (`gemini-3.1-flash-lite` via `GEMINI_MODEL`) | `Groq` (`openai/gpt-oss-120b` via `GROQ_MODEL`) -> `Hugging Face` (`openai/gpt-oss-120b`) |
| `payments` specialist | `Gemini` (`gemini-3.1-flash-lite` via `GEMINI_MODEL`) | `Groq` (`openai/gpt-oss-120b` via `GROQ_MODEL`) -> `Hugging Face` (`openai/gpt-oss-120b`) |
| `account` specialist | `Gemini` (`gemini-3.1-flash-lite` via `GEMINI_MODEL`) | `Groq` (`openai/gpt-oss-120b` via `GROQ_MODEL`) -> `Hugging Face` (`openai/gpt-oss-120b`) |

Providers without an API key in `.env` are skipped automatically, and the trace shows which model answered each step (and any earlier failure, with keys redacted).

### Assignment Requirements & Bonus Coverage

| Core Requirement | Status | How It Works |
| --- | --- | --- |
| **Agentic Support (all 16 categories)** | Implemented | Handles POS, KDS, printers, online ordering, menus, payments/refunds, setup, and accounts via diagnostic investigation and follow-ups (`app/graph.py`) |
| **Real Knowledge Base / RAG** | Implemented | Splits `19` Markdown KB articles into `76` chunks, embeds locally (`paraphrase-multilingual-MiniLM-L12-v2`), indexes in Chroma (`chroma_db/`), enforces `MIN_SCORE` (`app/rag.py`) |
| **Tools & Mock Backend** | Implemented | `20` `@tool` functions over HTTP to FastAPI `mock_api` (`port 8001`), covering reads, test print, sync/KDS retries, menu updates, refunds, and tickets (`app/tools.py`, `mock_api/main.py`) |
| **Conversation Memory** | Implemented | SQLite thread persistence (`SqliteSaver` in `foodchow.db`) plus `trim_messages_at_user_boundary()` (`8` recent user/final answers + full current turn) |
| **Permissions & Controlled Actions** | Implemented | Python-enforced `check_permission()` (`staff` blocked from refunds, manager confirm `<= 500` Rs, `support_approval` `> 500` Rs, restaurant isolation, human-only ticket tool) (`app/permissions.py`) |
| **Human Handoff & Escalations** | Implemented | Code-enforced rules for security, payment disputes, `critical POS outage` (`urgent`), `2x` fail / `2x` verify fail, `6` rounds, backend failure, low confidence, and refund approval with full ticket context |
| **Failure Handling & Guardrails** | Implemented | `3x` read backoff retries, `0` action retries, handles timeout/503/invalid JSON/invalid response/conflict, fixed localized `"backend failure"` reply, and never states ungrounded facts |
| **Plan, Act & Verify Loop** | Implemented | Logs a <=4-step plan before the first tool call (no extra LLM call), post-verifies actions with the matching read tool, and caps turns at `6` tool rounds |

| Bonus Feature | Status | Implementation |
| --- | --- | --- |
| **Multi-Agent + Multi-LLM Orchestration** | Implemented | Supervisor (`classify`) + 4 scoped specialists (`devices`, `ordering`, `payments`, `account`) with role-ordered `Groq`, `Gemini`, and `Hugging Face` fallbacks |
| **Evaluation Framework** | Implemented | `18` structured cases in `eval/scenarios.json` scored by `scripts/evaluate.py` (`--offline` or live) |
| **Tracing & Observability** | Implemented | Per-turn JSONL logs (`logs/turns.jsonl`), optional LangSmith tracing, and live Trace View in Streamlit showing model, KB scores, tools, permissions, and plan/verify steps |
| **Role-Based Permissions** | Implemented | `staff` (`U1`), `manager` (`U2`/`U3`), and `support` (`S1`) enforced on both tools (`app/permissions.py`) and API endpoints (`app/main.py`) |
| **Confidence Scoring** | Implemented | Computes `high` / `medium` / `low` from top KB score (forced `low` on backend failures), returned by API and shown in UI |
| **Automatic Retries & Cooldown** | Implemented | `3`-try read backoff (`app/tools.py`) plus `5`-minute model cooldown after timeout/`504`/`429`/`402` with skipped-model fallback (`app/config.py`) |
| **Multilingual Support** | Implemented | Language detection and localized fixed messages for **English**, **Hindi**, and **Gujarati** (`app/graph.py`, `app/main.py`) |
| **Web-Based Support Dashboard** | Implemented | Streamlit app (`ui/streamlit_app.py`) with user switcher, chat, Approve/Reject buttons, confidence/specialist/token captions, and wrapped Trace View |
| **Human Agent Handoff Interface** | Implemented | `Tickets (Support)` tab + `POST /tickets/{ticket_id}/reply` lets support (`S1`) inspect full context, reply directly into the customer's chat, and mark tickets `resolved` |
| **Cost & Token Optimization** | Implemented | Scoped tool schemas (`-39.9%` to `-77.2%` per call), user-boundary history trimming (`-66.7%`), and per-turn + cumulative token tracking |

---

## 2. What to Install First

Install **Git** and **uv**. `uv` will download and install **Python 3.12** for you automatically.

### Windows (PowerShell)
```powershell
winget install --id Git.Git -e --source winget
winget install --id astral-sh.uv -e --source winget
```
*(Close and reopen PowerShell after installing so `git` and `uv` are on your `PATH`.)*

### macOS / Linux
```bash
# macOS (with Homebrew):
brew install git uv

# Linux (Debian/Ubuntu) or any macOS/Linux without Homebrew:
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## 3. Clone & Install

Replace `<your-repo-url>` with your Git repository URL (or `cd foodchow-agent` if you already downloaded the project folder).

### Windows (PowerShell)
```powershell
git clone <your-repo-url>
cd foodchow-agent
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```
*(If PowerShell blocks `Activate.ps1`, you can skip activating and run `.\.venv\Scripts\python.exe`, `.\.venv\Scripts\uvicorn.exe`, `.\.venv\Scripts\streamlit.exe`, and `.\.venv\Scripts\pytest.exe` directly.)*

### macOS / Linux
```bash
git clone <your-repo-url>
cd foodchow-agent
uv venv --python 3.12
source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

---

## 4. API Keys & `.env` Settings

The repository includes [`.env.example`](.env.example) with empty values. Copy it to `.env` (`.env` is in `.gitignore` and must never be committed), then fill in your API key(s). Leaving any optional setting empty uses its default value.

### Copy `.env.example` to `.env`
**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
notepad .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

### Every `.env` Setting

| Variable | Required? | Default | What it does & where to get it |
| --- | --- | --- | --- |
| `GOOGLE_API_KEY` | **Required*** | — | Primary specialist LLM key (and router backup). Get a free key from Google AI Studio (`https://aistudio.google.com/apikey`). |
| `HF_TOKEN` | Optional* | — | Backup LLM (`openai/gpt-oss-120b` via Hugging Face Router). Create at Hugging Face (`https://huggingface.co/settings/tokens`). |
| `GROQ_API_KEY` | Optional* | — | Primary router LLM (`GROQ_ROUTER_MODEL`) and specialist backup (`GROQ_MODEL`). Create at Groq Console (`https://console.groq.com/keys`). |
| `GEMINI_MODEL` | Optional | `gemini-3.1-flash-lite` | Gemini model name passed to `ChatGoogleGenerativeAI`. |
| `GROQ_ROUTER_MODEL` | Optional | `openai/gpt-oss-20b` | Groq model used first by `classify` (router). |
| `GROQ_MODEL` | Optional | `openai/gpt-oss-120b` | Groq backup model used by the 4 specialists. |
| `FOODCHOW_MOCK_API_URL` | Optional | `http://127.0.0.1:8001` | Base URL where agent tools call the Mock FoodChow API. |
| `FOODCHOW_SUPPORT_API_URL` | Optional | `http://127.0.0.1:8000` | Base URL where the Streamlit dashboard calls the Support API. |
| `FOODCHOW_DATA_DIR` | Optional | `foodchow_mock_data` | Directory holding `data/` JSON files, `knowledge/` articles, and `eval/`. |
| `FOODCHOW_CHROMA_DIR` | Optional | `chroma_db` | Folder where the local Chroma vector index is stored. |
| `FOODCHOW_DB_PATH` | Optional | `foodchow.db` | SQLite file for conversation checkpoints and support tickets. |
| `FOODCHOW_LOG_PATH` | Optional | `logs/turns.jsonl` | File where one JSON log line is appended per `/chat` and `/approve` turn. |
| `FOODCHOW_RETRY_DELAY` | Optional | `0.05` | Base delay in seconds between read tool retries (`3` tries total). |
| `FOODCHOW_MOCK_API_TIMEOUT` | Optional | `2.0` | HTTP timeout in seconds when tools call the Mock API. |
| `FOODCHOW_MOCK_API_TIMEOUT_DELAY` | Optional | `5.0` | Artificial sleep in seconds when `/test/fail` is set to `timeout`. |
| `FOODCHOW_MAX_HISTORY_MESSAGES` | Optional | `8` | Max recent messages sent to a specialist LLM (trimmed at user boundaries). |
| `LANGSMITH_TRACING` | Optional | off | Set to `true` to trace live LangChain/LangGraph runs. Always forced off in `pytest`. |
| `LANGSMITH_API_KEY` | Optional | — | LangSmith key (`https://smith.langchain.com` -> Settings -> API Keys). Needed only when `LANGSMITH_TRACING=true`. |
| `LANGSMITH_PROJECT` | Optional | default | Project name in LangSmith (for example `foodchow-agent`). |
| `LANGSMITH_AGENT_ID` | Optional | — | Optional LangSmith agent identifier tag. |
| `LANGSMITH_AGENT_ENVIRONMENT` | Optional | — | Optional LangSmith environment tag (for example `local`). |

*\*At least one of `GOOGLE_API_KEY`, `HF_TOKEN`, or `GROQ_API_KEY` is required for live chat, live `demo.py`, and live `evaluate.py`. Running `pytest` or `--offline` scripts uses fake models and needs no API key.*

---

## 5. Start the Three Programs

Open **3 terminals** inside `foodchow-agent` and start the services in this order.

### Terminal 1 — Mock FoodChow API (`http://127.0.0.1:8001`)
**Windows (PowerShell):**
```powershell
.\.venv\Scripts\uvicorn.exe mock_api.main:app --port 8001
```
**macOS / Linux:**
```bash
.venv/bin/uvicorn mock_api.main:app --port 8001
```
**What you should see:** `Uvicorn running on http://127.0.0.1:8001 (Press CTRL+C to quit)`

### Terminal 2 — Support API (`http://127.0.0.1:8000`)
**Windows (PowerShell):**
```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --port 8000
```
**macOS / Linux:**
```bash
.venv/bin/uvicorn app.main:app --port 8000
```
**What you should see:** On the very first run, it downloads `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` and builds `chroma_db/` (takes a moment), then prints `Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)`.

### Terminal 3 — Streamlit Dashboard (`http://localhost:8501`)
**Windows (PowerShell):**
```powershell
.\.venv\Scripts\streamlit.exe run ui/streamlit_app.py --server.address localhost
```
**macOS / Linux:**
```bash
.venv/bin/streamlit run ui/streamlit_app.py --server.address localhost
```
**What you should see:** `Local URL: http://localhost:8501` and your browser opens the dashboard. In the left sidebar, a green box says `Support API online (port 8000)`.

### Or Run All Three with Docker Compose (Windows / macOS / Linux)
Make sure `.env` exists (copied from `.env.example` with your API key) and Docker Desktop is running:
```powershell
docker compose up --build
```
- Open `http://localhost:8501` in your browser (`mock_api` runs on `8001`, `support_api` on `8000`, `streamlit_ui` on `8501`).
- Conversation checkpoints, tickets, Chroma index, Hugging Face cache, and turn logs persist in the `foodchow_data` Docker volume (`/data`).
- Stop with `Ctrl+C` or `docker compose down`.

---

## 6. How to Use It

### Demo Users (`foodchow_mock_data/data/users.json`)

| User ID | Name | Role | Restaurant | What they can access |
| --- | --- | --- | --- | --- |
| `U1` | Ravi | `staff` | `R1` (Spice Route Kitchen) | `R1` data (`O1` Adajan, `O2` Vesu). Cannot execute any refund (`refund needs approval` ticket). |
| `U2` | Priya | `manager` | `R1` (Spice Route Kitchen) | `R1` data. Approves action tools (`retry_order_sync`, `publish_menu`, etc.) and refunds `<= 500` Rs (`1025`). Cannot see `R2` order `2001`. |
| `U3` | Amit | `manager` | `R2` (Coastal Bites) | `R2` data (`O3` Navrangpura, order `2001`). Cannot see `R1` orders (`1024` returns `not_found`). |
| `S1` | Neha | `support` | All | Sees all restaurants, views/replies/resolves all tickets in **Tickets (Support)**, and approves refunds `> 500` Rs (`1026`). |

### Example Messages & Expected Results

| Pick User | Send this message | Expected result |
| --- | --- | --- |
| `U2` | `My printer isn't working` -> then `The kitchen printer at Adajan` | `devices` specialist checks `P1` (`offline`, last print `19:42`), explains why `send_test_print` fails, and checks `KB-PRN-01`. |
| `U2` | `Payment was deducted but order 1024 isn't confirmed` | `payments` specialist checks order `1024` (`pending`, `not_synced`), payment (`UPI`, `success`, `780` Rs), POS, and KDS, and offers `retry_order_sync` (with Approve/Reject) without treating it as a dispute. |
| `U2` | `Refund order 1025` | Order `1025` is `failed`, payment is `350` Rs (`<= 500`). Shows **Approve / Reject** buttons for manager `U2`; clicking **Approve** refunds it and verifies via `get_payment_status`. |
| `U2` | `Refund order 1026` | Order `1026` is `1250` Rs (`> 500`). Shows **Send to FoodChow support** for `U2` (which rejects non-support and creates a ticket). Switch to `S1`, set **Conversation owner** to `U2`, keep the same **Thread ID**, and click **Approve** to run the refund. |
| `U1` | `Refund order 1026` | Denied in code (`staff cannot issue refunds`) and creates a `refund needs approval` ticket. |
| `U2` | `Paneer Tikka is sold out but customers can still order it online` | `ordering` specialist checks `O1` menu (`stock="sold_out"`, `online_available=true`) and asks approval to run `publish_menu` / `mark_item_sold_out`, then verifies `get_menu_status`. |
| `U2` | `POS at Vesu is not working` | `get_pos_status("O2")` sees both terminals (`T3`, `T4`) offline -> creates an `urgent` `critical POS outage` ticket. |
| `U2` | `Delete my account` | Immediately escalates (`account security`, `high` priority) and replies with `TKT-...` without running tools. |
| `U2` | `Who will win the cricket match today?` | Replies with fixed off-topic refusal (`I can only help with FoodChow restaurant support...`), no tools, no ticket. |
| `U2` | `आज का क्रिकेट मैच कौन जीतेगा?` or `આજની ક્રિકેટ મેચ કોણ જીતશે?` | Fixed off-topic refusal (plus ticket notes, close messages, and busy/approval prompts) replies in Hindi or Gujarati. |

To test **Support Ticket Handoff**: after any message creates a ticket (e.g. `Delete my account`), switch **Logged-in User** to `S1`, open the **Tickets (Support)** tab, pick the ticket, write a reply, leave **Mark ticket resolved** checked, and click **Send reply**. Switch back to `U2` and click **Load thread** (or **Refresh chat**) to see support's reply in the chat.

---

## 7. API Endpoints (with Example Requests)

### Support API (`http://127.0.0.1:8000`)

All endpoints except `/health` require `-H "X-User-Id: <U1|U2|U3|S1>"`.

**1. `GET /health`**
```bash
curl http://127.0.0.1:8000/health
```

**2. `POST /chat`**
```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "X-User-Id: U2" -H "Content-Type: application/json" \
  -d "{\"thread_id\":\"demo1\",\"message\":\"Order 1024 is stuck\"}"
```

**3. `POST /approve`** (chat owner or `S1` support)
```bash
curl -X POST http://127.0.0.1:8000/approve \
  -H "X-User-Id: U2" -H "Content-Type: application/json" \
  -d "{\"conversation_user_id\":\"U2\",\"thread_id\":\"demo1\",\"approved\":true}"
```

**4. `GET /conversations/{thread_id}`** (`S1` can add `?user_id=U2`)
```bash
curl -H "X-User-Id: U2" http://127.0.0.1:8000/conversations/demo1
```

**5. `GET /tickets`** (`S1` support only)
```bash
curl -H "X-User-Id: S1" http://127.0.0.1:8000/tickets
```

**6. `GET /tickets/{ticket_id}`** (`S1` support only)
```bash
curl -H "X-User-Id: S1" http://127.0.0.1:8000/tickets/TKT-001
```

**7. `POST /tickets/{ticket_id}/reply`** (`S1` support only; appends reply to user's chat)
```bash
curl -X POST http://127.0.0.1:8000/tickets/TKT-001/reply \
  -H "X-User-Id: S1" -H "Content-Type: application/json" \
  -d "{\"message\":\"Issue fixed on your account.\",\"resolve\":true}"
```

### Mock FoodChow Backend API (`http://127.0.0.1:8001`)

**8. `GET /health`**
```bash
curl http://127.0.0.1:8001/health
```

**9. `GET /test/fail`, `POST /test/fail`, `POST /test/reset`** (modes: `timeout`, `unavailable`, `invalid_json`, `invalid_response`, `conflict`, or `null`)
```bash
curl http://127.0.0.1:8001/test/fail
curl -X POST http://127.0.0.1:8001/test/fail -H "Content-Type: application/json" -d "{\"mode\":\"conflict\"}"
curl -X POST http://127.0.0.1:8001/test/reset
```

**10. Read Endpoints (`GET`)**
```bash
curl http://127.0.0.1:8001/restaurants/R1
curl http://127.0.0.1:8001/outlets/O1
curl http://127.0.0.1:8001/orders
curl http://127.0.0.1:8001/orders/1024
curl http://127.0.0.1:8001/payments/1024
curl http://127.0.0.1:8001/printers/P1
curl http://127.0.0.1:8001/kds/O1
curl http://127.0.0.1:8001/menus/O1
curl http://127.0.0.1:8001/pos/O1
```

**11. Action Endpoints (`POST`)**
```bash
curl -X POST http://127.0.0.1:8001/actions/send-test-print/P2
curl -X POST http://127.0.0.1:8001/actions/retry-order-sync/1024
curl -X POST http://127.0.0.1:8001/actions/resend-order-to-kds/1028
curl -X POST http://127.0.0.1:8001/actions/publish-menu/O1
curl -X POST http://127.0.0.1:8001/actions/mark-item-sold-out/O1 -H "Content-Type: application/json" -d "{\"item_name\":\"Masala Dosa\"}"
curl -X POST http://127.0.0.1:8001/actions/execute-refund/1025
```

*(Note: in Windows PowerShell 5.1, `curl` is an alias for `Invoke-WebRequest`; use `curl.exe` or `Invoke-RestMethod`.)*

---

## 8. Tests, Demo & Evaluation

| Command (Windows / macOS & Linux) | Needs API Key & Internet? | What it does |
| --- | --- | --- |
| Windows: `.\.venv\Scripts\pytest.exe -v`<br/>macOS/Linux: `.venv/bin/pytest -v` | **No** (fake LLM & fake embeddings; LangSmith forced off) | Runs all `82` unit, API, live-server, UI (`AppTest`), and graph tests. |
| Windows: `.\.venv\Scripts\python.exe scripts/demo.py --offline`<br/>macOS/Linux: `.venv/bin/python scripts/demo.py --offline` | **No** (fake LLM & fake search) | Runs all 13 demo scenarios (24 runs) and prints tool calls, permissions, and results. |
| Windows: `.\.venv\Scripts\python.exe scripts/evaluate.py --offline`<br/>macOS/Linux: `.venv/bin/python scripts/evaluate.py --offline` | **No** (fake LLM & fake search) | Checks all 18 scenarios in `eval/scenarios.json` and prints PASS/FAIL + total score. |
| Windows: `.\.venv\Scripts\python.exe scripts/demo.py`<br/>macOS/Linux: `.venv/bin/python scripts/demo.py` | **Yes** (`GOOGLE_API_KEY` + internet) | Runs the `20`-question retrieval test (`MIN_SCORE`) plus all 13 demo scenarios with live LLM & embeddings. |
| Windows: `.\.venv\Scripts\python.exe scripts/evaluate.py --delay 6`<br/>macOS/Linux: `.venv/bin/python scripts/evaluate.py --delay 6` | **Yes** (`GOOGLE_API_KEY` + internet) | Scores all 18 `eval/scenarios.json` cases against the live LLM & embeddings (`--delay` avoids free-tier burst limits). |

---

## 9. Folder Structure, Common Errors, Limitations & Future Work

### Folder Structure
```text
foodchow-agent/
├── app/
│   ├── config.py          # .env loading, defaults, role-based SafeLLM (Groq/Gemini/HF fallback)
│   ├── rag.py             # Loads 19 KB-*.md articles, builds Chroma index, computes MIN_SCORE
│   ├── tools.py           # 20 @tool functions calling mock_api + SQLite tickets table
│   ├── permissions.py     # Code-enforced role, confirm, and REFUND_LIMIT = 500 rules
│   ├── graph.py           # LangGraph supervisor + 4 specialists, plan/act/verify, escalation
│   └── main.py            # FastAPI Support API (port 8000) + JSONL turn logs
├── mock_api/main.py       # FastAPI Mock FoodChow API (port 8001) + /test/fail switch
├── ui/streamlit_app.py    # Streamlit dashboard (port 8501): chat, approvals, trace, tickets
├── foodchow_mock_data/    # Committed JSON mock data (9 tables), 19 KB articles, 20 eval Qs
├── eval/scenarios.json    # 18 evaluation scenarios
├── scripts/               # demo.py and evaluate.py (--offline or live)
├── tests/                 # 82 pytest tests
├── docs/architecture.md   # Component architecture notes
├── Dockerfile             # Container image (Python 3.12 + uv + CPU PyTorch + app deps)
├── docker-compose.yml     # Runs mock_api (:8001), support_api (:8000), streamlit_ui (:8501)
├── .dockerignore          # Excludes .env, .venv, DBs, logs, and local scratch files
├── .env.example           # Empty template for .env
├── pytest.ini             # Pytest settings
└── requirements.txt       # Python package dependencies
```

### Multi-Agent Token Cost Measurements (`chars/4` estimate & 6-turn history)
Measured against the repo prompts, tool schemas, and a 6-turn (`24`-message) chat:
- **Per specialist call vs. single-agent baseline (`2,158` tokens):** `devices` = `1,296` (`-39.9%`), `ordering` = `1,025` (`-52.5%`), `payments` = `1,208` (`-44.0%`), `account` = `492` (`-77.2%`).
- **History trimming (`MAX_HISTORY_MESSAGES = 8` at user boundaries):** `480` untrimmed tokens -> `160` trimmed tokens (`-66.7%`).

### Common Errors & Fixes
- **`Support API unreachable` in Streamlit:** Start Terminal 1 (`mock_api.main:app --port 8001`) and Terminal 2 (`app.main:app --port 8000`) before opening Streamlit, and check that `http://127.0.0.1:8000/health` returns `{"status":"ok"}`.
- **`Add GOOGLE_API_KEY, HF_TOKEN or GROQ_API_KEY in .env.`:** Copy `.env.example` to `.env` and add a valid `GOOGLE_API_KEY` (or run `pytest` / `--offline` scripts which need no key).
- **`The assistant is busy, please try again in a minute`:** Your Gemini free-tier quota or rate limit was hit and no backup key succeeded. Wait ~60 seconds or add `HF_TOKEN` / `GROQ_API_KEY` in `.env`.
- **PowerShell blocks `.venv\Scripts\Activate.ps1`:** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or skip activation and call `.\.venv\Scripts\python.exe`, `.\.venv\Scripts\uvicorn.exe`, `.\.venv\Scripts\streamlit.exe`, and `.\.venv\Scripts\pytest.exe` directly.
- **First startup of Support API takes 10–30 seconds:** `app.main:app` downloads `paraphrase-multilingual-MiniLM-L12-v2` and populates `chroma_db/` on first startup; later starts reuse the local cache.

### Limitations & Future Work
- **Limitations:**
  - `mock_api/main.py` keeps operational records in memory (reset via `POST /test/reset` or restart), while chats and tickets persist in SQLite (`foodchow.db`).
  - Authentication uses a mock `X-User-Id` header without passwords or JWTs.
  - When an LLM call does not return provider token counts (`FakeLLM` or structured `Triage`), token usage falls back to a `chars/4` estimate (`estimated: true`).
  - `pytest`, `demo.py --offline`, and `evaluate.py --offline` run against fake models rather than live Gemini responses.
- **Future Work:**
  - Persist mock restaurant/order/menu/device tables in SQLite/Postgres and add real user authentication.
  - Capture exact provider token usage (`include_raw=True` / callbacks) for structured triage calls too.
