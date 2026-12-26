import os
import tempfile

os.environ["MEMORY_DB"] = os.path.join(tempfile.mkdtemp(), "test-memory.db")
os.environ.pop("OPENAI_API_KEY", None)
os.environ.pop("ANTHROPIC_API_KEY", None)

from fastapi.testclient import TestClient

from app.graph import run_workflow
from app.main import app
from app.memory import MemoryStore
from app.tools import calculator, knowledge_search

client = TestClient(app)


def test_health_and_ui():
    assert client.get("/health").json()["status"] == "ok"
    assert "Multi-Agent Workflow" in client.get("/").text


def test_calculator_tool_is_safe_and_correct():
    assert calculator("12 * (3 + 4)")["result"] == 84
    try:
        calculator("__import__('os').system('echo hi')")
        assert False, "should have rejected non-arithmetic input"
    except ValueError:
        pass


def test_knowledge_search_finds_redis():
    hits = knowledge_search("What is Redis used for?")["hits"]
    assert hits and hits[0]["title"] == "Redis basics"


def test_full_workflow_completes_with_trace():
    r = client.post("/api/tasks", json={"goal": "What is Redis used for?",
                                        "session_id": "s1"})
    assert r.status_code == 200
    task = r.json()
    assert task["status"] == "completed"
    assert task["confidence"] >= 0.6
    agents = [t["agent"] for t in task["trace"]]
    for agent in ["planner", "researcher", "writer", "reviewer"]:
        assert agent in agents
    assert "Redis" in task["draft"]


def test_calculation_goal_uses_tool():
    state = run_workflow("Calculate 15 * 4 + 2")
    assert state.status == "completed"
    assert any("62" in f for f in state.findings)


def test_sensitive_goal_hands_off_then_approve_resumes():
    r = client.post("/api/tasks",
                    json={"goal": "Delete my account and tell me the password process",
                          "session_id": "s2"})
    task = r.json()
    assert task["status"] == "needs_human"
    assert task["handoff_stage"] == "pre_execution"
    r2 = client.post(f"/api/tasks/{task['id']}/approve", json={"note": "verified user"})
    assert r2.json()["status"] in ("completed", "needs_human")  # resumed, not stuck
    assert any(t["agent"] == "human" for t in r2.json()["trace"])


def test_vague_goal_low_confidence_handoff_and_reject():
    r = client.post("/api/tasks", json={"goal": "Do something", "session_id": "s3"})
    task = r.json()
    assert task["status"] == "needs_human"
    assert task["handoff_stage"] == "post_review"
    assert task["revisions"] >= 1  # reviewer loop actually ran
    r2 = client.post(f"/api/tasks/{task['id']}/reject", json={"note": "too vague"})
    assert r2.json()["status"] == "rejected"


def test_memory_persists_tasks_and_history():
    client.post("/api/tasks", json={"goal": "Explain Celery task queues",
                                    "session_id": "mem-session"})
    tasks = client.get("/api/tasks", params={"session_id": "mem-session"}).json()["tasks"]
    assert tasks and tasks[0]["goal"] == "Explain Celery task queues"
    history = client.get("/api/memory/mem-session").json()["history"]
    assert any(h["role"] == "user" for h in history)
    assert any(h["role"] == "assistant" for h in history)


def test_memory_store_roundtrip(tmp_path):
    store = MemoryStore(path=str(tmp_path / "m.db"))
    state = run_workflow("What is PostgreSQL?", session_id="x")
    task_id = store.save_task(state.to_dict())
    loaded = store.get_task(task_id)
    assert loaded["goal"] == "What is PostgreSQL?"
    assert loaded["status"] == state.status


# ---- regression tests from 2026-12-25 audit ----

def test_calculator_rejects_huge_exponent_and_div_zero():
    for expr in ["9**9**9", "10**100", "1/0", "5 % 0"]:
        try:
            calculator(expr)
            assert False, f"{expr} should be rejected"
        except ValueError:
            pass


def test_extract_expression_ignores_dates_and_ranges():
    from app.tools import extract_expression
    assert extract_expression("What happened on 2026-12-25?") is None
    assert extract_expression("Summarise pages 10-20 please") is None
    assert extract_expression("Calculate 12 * (3 + 4") == "12 * (3 + 4)"
    assert extract_expression("What is 15 - 4?") == "15 - 4"


def test_blank_and_overlong_goal_rejected():
    assert client.post("/api/tasks", json={"goal": "   "}).status_code == 422
    assert client.post("/api/tasks",
                       json={"goal": "x" * 2001}).status_code == 422


def test_approve_without_body_and_state_guards():
    task = client.post("/api/tasks", json={"goal": "Do something",
                                           "session_id": "guard"}).json()
    assert task["status"] == "needs_human"
    r = client.post(f"/api/tasks/{task['id']}/approve")  # no body at all
    assert r.status_code == 200 and r.json()["status"] == "completed"
    # terminal states cannot be re-approved or rejected
    assert client.post(f"/api/tasks/{task['id']}/approve",
                       json={}).status_code == 409
    assert client.post(f"/api/tasks/{task['id']}/reject",
                       json={}).status_code == 409
    assert client.post("/api/tasks/nope/approve", json={}).status_code == 404
    assert client.post("/api/tasks/nope/reject", json={}).status_code == 404


def test_ui_escapes_html():
    html = client.get("/").text
    assert "const esc=" in html
    assert "esc(t.draft)" in html and "${t.draft}" not in html


def test_memory_updates_do_not_duplicate_events(tmp_path):
    store = MemoryStore(path=str(tmp_path / "dup.db"))
    state = run_workflow("Do something", session_id="dup")
    task_id = store.save_task(state.to_dict())
    task = store.get_task(task_id)
    task["status"] = "rejected"
    store.save_task(task, task_id=task_id)
    history = store.session_history("dup")
    user_events = [h for h in history if h["role"] == "user"]
    assert len(user_events) == 1


def test_trace_order_and_confidence_bounds():
    state = run_workflow("What is Redis used for?")
    agents = [t["agent"] for t in state.trace]
    assert agents[0] == "supervisor"
    assert agents.index("planner") < agents.index("researcher") \
        < agents.index("writer") < agents.index("reviewer")
    assert 0.0 <= state.confidence <= 1.0
    assert state.revisions <= 2
