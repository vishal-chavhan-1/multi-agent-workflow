"""Optional Celery worker for async task execution.

Guarded import: the API runs fine without Celery/Redis installed.
With Redis up (docker compose), run a worker with:

    celery -A app.celery_app worker --loglevel=info

and submit work via run_workflow_task.delay(goal, session_id).
"""
import os

try:
    from celery import Celery

    celery_app = Celery(
        "multi_agent_workflow",
        broker=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        backend=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
    )

    @celery_app.task(name="run_workflow_task")
    def run_workflow_task(goal, session_id="default"):
        from .graph import run_workflow
        from .memory import MemoryStore

        state = run_workflow(goal, session_id=session_id)
        task_id = MemoryStore().save_task(state.to_dict())
        return {"task_id": task_id, "status": state.status}

except ImportError:  # Celery not installed — async mode unavailable
    celery_app = None
    run_workflow_task = None
