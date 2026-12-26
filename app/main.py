"""Multi-Agent Workflow System — FastAPI backend + built-in web UI.

Agents plan, call tools, remember context (SQLite), review their own
work, and hand off to a human when confidence is low or a goal is
sensitive. Runs offline with zero API keys (mock brain); set
OPENAI_API_KEY / ANTHROPIC_API_KEY to use a real model for writing.

Run:  uvicorn app.main:app --reload   ->  http://localhost:8000
"""
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from .graph import run_workflow
from .memory import MemoryStore

app = FastAPI(title="Multi-Agent Workflow System", version="1.0.0")
store = MemoryStore()


class TaskRequest(BaseModel):
    goal: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field("default", min_length=1, max_length=64)

    @field_validator("goal", "session_id")
    @classmethod
    def _strip_nonempty(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("must not be blank")
        return v


class ApproveRequest(BaseModel):
    note: str = Field("", max_length=500)


@app.get("/health")
def health():
    return {"status": "ok", "agents": ["planner", "researcher", "writer", "reviewer"]}


@app.post("/api/tasks")
def create_task(req: TaskRequest):
    state = run_workflow(req.goal, session_id=req.session_id)
    task_id = store.save_task(state.to_dict())
    return store.get_task(task_id)


@app.get("/api/tasks")
def list_tasks(session_id: str | None = None):
    return {"tasks": store.list_tasks(session_id=session_id)}


@app.get("/api/tasks/{task_id}")
def get_task(task_id: str):
    task = store.get_task(task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    return task


@app.post("/api/tasks/{task_id}/approve")
def approve_task(task_id: str, req: ApproveRequest = Body(default_factory=ApproveRequest)):
    """Human approves a needs_human task and the workflow resumes.

    pre_execution handoff -> run the workflow now (human approved).
    post_review handoff   -> accept the draft as final.
    """
    task = store.get_task(task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    if task["status"] != "needs_human":
        raise HTTPException(409, f"Task is {task['status']}, not needs_human")
    if task["handoff_stage"] == "pre_execution":
        state = run_workflow(task["goal"], session_id=task["session_id"],
                             human_approved=True)
        state.trace.insert(0, {"agent": "human",
                               "message": f"Approved execution. {req.note}".strip()})
        store.save_task(state.to_dict(), task_id=task_id)
    else:
        task["status"] = "completed"
        task["trace"].append({"agent": "human",
                              "message": f"Approved draft despite low confidence. {req.note}".strip()})
        store.save_task(task, task_id=task_id)
    return store.get_task(task_id)


@app.post("/api/tasks/{task_id}/reject")
def reject_task(task_id: str, req: ApproveRequest = Body(default_factory=ApproveRequest)):
    task = store.get_task(task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    if task["status"] != "needs_human":
        raise HTTPException(409, f"Task is {task['status']}, not needs_human")
    task["status"] = "rejected"
    task["trace"].append({"agent": "human",
                          "message": f"Rejected. {req.note}".strip()})
    store.save_task(task, task_id=task_id)
    return store.get_task(task_id)


@app.get("/api/memory/{session_id}")
def session_memory(session_id: str):
    return {"session_id": session_id, "history": store.session_history(session_id)}


UI = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Multi-Agent Workflow</title>
<style>body{font-family:system-ui;background:#0f172a;color:#e2e8f0;margin:0;padding:20px}
.card{max-width:760px;margin:auto;background:#1e293b;border-radius:16px;padding:20px}
input{width:100%;padding:12px;border-radius:10px;border:1px solid #334155;background:#0f172a;color:#fff;box-sizing:border-box}
button{margin-top:10px;padding:12px 20px;border:0;border-radius:10px;background:#38bdf8;font-weight:700;cursor:pointer}
pre{white-space:pre-wrap;background:#0f172a;padding:14px;border-radius:10px}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;background:#334155}
small{color:#94a3b8}</style></head><body><div class="card">
<h2>🤖 Multi-Agent Workflow</h2>
<p><small>Planner → Researcher (tools) → Writer → Reviewer → human handoff if unsure.
Try: “What is Redis used for?”, “Calculate 12 * (3 + 4)”, or “Do something”.</small></p>
<input id="goal" placeholder="Give the agents a goal...">
<button onclick="run()">Run agents</button>
<div id="out"></div></div>
<script>
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function run(){
  const goal=document.getElementById('goal').value;
  const out=document.getElementById('out'); out.innerHTML='<p>Agents working...</p>';
  const r=await fetch('/api/tasks',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({goal})});
  const t=await r.json();
  if(!r.ok){out.innerHTML=`<p>⚠️ ${esc(t.detail||'Request failed')}</p>`;return;}
  let h=`<p><span class="badge">${esc(t.status)}</span> confidence ${esc(t.confidence)} · brain ${esc(t.brain)}</p>`;
  if(t.handoff_reason) h+=`<p>⚠️ ${esc(t.handoff_reason)}</p>
    <button onclick="approve('${t.id}')">Approve & resume</button>`;
  h+=`<h3>Agent trace</h3><pre>${esc(t.trace.map(x=>'['+x.agent+'] '+x.message).join('\\n'))}</pre>`;
  if(t.draft) h+=`<h3>Result</h3><pre>${esc(t.draft)}</pre>`;
  out.innerHTML=h;
}
async function approve(id){
  await fetch(`/api/tasks/${id}/approve`,{method:'POST',
    headers:{'Content-Type':'application/json'},body:'{}'});
  const r=await fetch(`/api/tasks/${id}`); const t=await r.json();
  document.getElementById('out').innerHTML=
   `<p><span class="badge">${esc(t.status)}</span></p><pre>${esc(t.draft||'')}</pre>`;
}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return UI
