# Multi-Agent Workflow System

Agents that **plan, call tools, remember context, review their own
work, and hand off to a human when unsure** — a supervisor/planner,
researcher, writer and reviewer/critic working as one graph.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![Agents](https://img.shields.io/badge/Agents-planner·researcher·writer·reviewer-purple)
![Human-in-the-loop](https://img.shields.io/badge/Human--in--the--loop-handoff-orange)

## Why

Most agent projects are single-agent demos. This one shows the
production shape: supervision, real tool calls, persistent memory,
a reviewer loop with a confidence score, and human escalation —
the parts that make teams trust an agent system.

**Runs fully offline with zero API keys** (deterministic mock brain).
Set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` and the writer agent
uses that model instead, falling back to the mock on any error.

## Quick start

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# open http://localhost:8000  (built-in web UI, no build step)
```

Try in the UI or via API:

```bash
curl -X POST localhost:8000/api/tasks -H "Content-Type: application/json" \
  -d '{"goal":"What is Redis used for?","session_id":"demo"}'

curl -X POST localhost:8000/api/tasks -H "Content-Type: application/json" \
  -d '{"goal":"Calculate 12 * (3 + 4)"}'

# Vague goal -> reviewer confidence stays low -> needs_human
curl -X POST localhost:8000/api/tasks -H "Content-Type: application/json" \
  -d '{"goal":"Do something"}'

# Human approves and the workflow resumes / draft is accepted
curl -X POST localhost:8000/api/tasks/<task_id>/approve \
  -H "Content-Type: application/json" -d '{"note":"verified"}'
```

## Architecture

```
                        ┌─────────────┐
              goal ───▶ │  SUPERVISOR │ ── sensitive goal? ──▶ needs_human
                        └──────┬──────┘        (approve → resume)
                               ▼
                        ┌─────────────┐
                        │   PLANNER   │  decomposes goal into steps
                        └──────┬──────┘
                               ▼
                        ┌─────────────┐   tools: calculator (safe AST),
                        │ RESEARCHER  │   knowledge search (cited),
                        └──────┬──────┘   date/time
                               ▼
                        ┌─────────────┐
                        │   WRITER    │  mock brain offline, or
                        └──────┬──────┘  OpenAI / Anthropic via env key
                               ▼
                        ┌─────────────┐  confidence ≥ 0.6 ──▶ completed
                        │  REVIEWER   │  low ──▶ revise (max 2 loops)
                        └─────────────┘  still low ──▶ needs_human

        Memory: SQLite (tasks + conversation events per session)
        Async:  optional Celery worker over Redis (guarded import)
```

The graph is a **LangGraph-style state machine** (typed state, named
nodes, conditional edges, revision loop) implemented directly in
`app/graph.py` so the project installs and tests offline with no
heavy dependencies. Each node is a `state -> state` function, so
porting to LangGraph's `StateGraph` is mechanical.

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | Built-in web UI (goal input, agent trace, approve button) |
| `GET /health` | Status + agent list |
| `POST /api/tasks` | Run a goal through the agent graph |
| `GET /api/tasks?session_id=` | Task history |
| `GET /api/tasks/{id}` | Full task state: plan, tool calls, draft, trace |
| `POST /api/tasks/{id}/approve` | Human approves a `needs_human` task; workflow resumes |
| `POST /api/tasks/{id}/reject` | Human rejects a `needs_human` task (409 otherwise) |
| `GET /api/memory/{session_id}` | Conversation memory for a session |

## Human handoff rules

- **Sensitive goals** (passwords, account deletion, payments,
  medical/legal) pause *before* execution → `needs_human`
  (`pre_execution`); approval runs the workflow.
- **Low reviewer confidence** (< 0.6 after up to 2 revision loops,
  e.g. vague goals or no evidence found) → `needs_human`
  (`post_review`); approval accepts the draft, rejection closes it.

## Configuration

| Env var | Purpose |
|---|---|
| `OPENAI_API_KEY` / `OPENAI_MODEL` | Optional real writer model |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | Optional real writer model |
| `MEMORY_DB` | SQLite memory file (default `memory.db`) |
| `REDIS_URL` | Celery broker for async mode |

## Docker (API + worker + Redis + PostgreSQL)

```bash
cp .env.example .env
docker compose up --build
# api :8000 · redis :6379 · postgres :5432
```

Honest scope note: memory defaults to SQLite; PostgreSQL and Redis
are provisioned in Compose for the production path (Celery uses
Redis today; the `MemoryStore` interface is the seam for a Postgres
adapter). Knowledge search is keyword retrieval over a built-in
sample corpus — swap in Chroma/pgvector behind the same interface.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q   # 16 tests: tools, graph, handoff, approve/reject, memory, security regressions
```

## Roadmap

- [ ] LangGraph `StateGraph` port (nodes/edges already map 1:1)
- [ ] Chroma / pgvector semantic memory + document ingestion
- [ ] PostgreSQL `MemoryStore` adapter
- [ ] Streaming agent trace over WebSocket/SSE
- [ ] More tools (web search, code execution sandbox, SQL)
