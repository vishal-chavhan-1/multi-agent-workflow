"""The multi-agent graph: supervisor/planner -> researcher -> writer
-> reviewer, with a revision loop and human handoff.

This is a LangGraph-style state machine (typed state, named nodes,
conditional edges) implemented directly so the project runs offline
with no heavy dependencies. Each node is a pure function
state -> state, so porting to LangGraph's StateGraph is mechanical:
register the same functions as nodes and the same edges.
"""
import re
from dataclasses import dataclass, field, asdict

from . import tools
from .llm import write_draft

MAX_REVISIONS = 2
CONFIDENCE_THRESHOLD = 0.6

SENSITIVE_PATTERNS = [
    r"\bpassword\b", r"\bdelete (my|the) account\b", r"\bpay(ment)?\b.*\b(card|bank)\b",
    r"\bmedical diagnosis\b", r"\blegal advice\b", r"\btransfer money\b",
]
VAGUE_WORDS = {"something", "anything", "stuff", "whatever", "somehow"}


@dataclass
class WorkflowState:
    goal: str
    session_id: str = "default"
    status: str = "running"          # running | completed | needs_human | rejected
    plan: list = field(default_factory=list)
    findings: list = field(default_factory=list)
    tool_calls: list = field(default_factory=list)
    draft: str = ""
    brain: str = "mock"
    confidence: float = 0.0
    revisions: int = 0
    handoff_reason: str = ""
    handoff_stage: str = ""          # pre_execution | post_review
    trace: list = field(default_factory=list)   # agent-by-agent log

    def log(self, agent, message):
        self.trace.append({"agent": agent, "message": message})

    def to_dict(self):
        return asdict(self)


# ---------------- nodes ----------------

def planner_node(state: WorkflowState) -> WorkflowState:
    goal = state.goal
    steps = []
    if tools.extract_expression(goal):
        steps.append({"step": "calculate", "detail": "Evaluate the arithmetic in the goal"})
    if re.search(r"\b(date|time|today|now)\b", goal, re.I):
        steps.append({"step": "datetime", "detail": "Get the current date/time"})
    steps.append({"step": "search", "detail": "Search the knowledge base for relevant facts"})
    steps.append({"step": "write", "detail": "Synthesise findings into an answer"})
    steps.append({"step": "review", "detail": "Reviewer checks quality and confidence"})
    state.plan = steps
    state.log("planner", f"Decomposed goal into {len(steps)} steps: "
                         + ", ".join(s["step"] for s in steps))
    return state


def researcher_node(state: WorkflowState) -> WorkflowState:
    for step in state.plan:
        kind = step["step"]
        try:
            if kind == "calculate":
                expr = tools.extract_expression(state.goal)
                out = tools.calculator(expr)
                state.tool_calls.append(out)
                state.findings.append(f"Calculator: {expr} = {out['result']}")
            elif kind == "datetime":
                out = tools.current_datetime()
                state.tool_calls.append(out)
                state.findings.append(f"Current date/time: {out['human']}")
            elif kind == "search":
                out = tools.knowledge_search(state.goal)
                state.tool_calls.append(out)
                for hit in out["hits"]:
                    state.findings.append(f"[{hit['title']}] {hit['snippet']}")
        except Exception as e:  # tool failure is data, not a crash
            state.tool_calls.append({"tool": kind, "error": str(e)})
            state.log("researcher", f"Tool {kind} failed: {e}")
    state.log("researcher", f"Collected {len(state.findings)} findings "
                            f"from {len(state.tool_calls)} tool calls")
    return state


def writer_node(state: WorkflowState, feedback=None) -> WorkflowState:
    state.draft, state.brain = write_draft(state.goal, state.findings, feedback)
    state.log("writer", f"Draft written with {state.brain} brain "
                        f"({len(state.draft)} chars)"
                        + (" after reviewer feedback" if feedback else ""))
    return state


def reviewer_node(state: WorkflowState) -> WorkflowState:
    """Score confidence; decide accept / revise / hand to human."""
    score = 0.45
    if not state.draft.strip():
        score -= 0.45                      # empty draft is never acceptable
    if state.findings:
        score += 0.25
    if any("[" in f for f in state.findings):      # cited sources
        score += 0.15
    if any("error" in c for c in state.tool_calls):
        score -= 0.2
    if any(c.get("tool") == "calculator" and "result" in c
           for c in state.tool_calls):
        score += 0.2                                # exact tool answer
    words = set(re.findall(r"[^\W_]+", state.goal.lower()))
    if (len(words) < 4 or words & VAGUE_WORDS) and not tools.extract_expression(state.goal):
        score -= 0.35                               # ambiguous goal
    state.confidence = round(max(0.0, min(1.0, score)), 2)
    state.log("reviewer", f"Confidence {state.confidence} "
                          f"(threshold {CONFIDENCE_THRESHOLD})")
    return state


def safety_check(state: WorkflowState):
    """Return a handoff reason if the goal is sensitive, else None."""
    for pattern in SENSITIVE_PATTERNS:
        if re.search(pattern, state.goal, re.I):
            return f"Goal matches a sensitive pattern ({pattern}); human approval required"
    return None


# ---------------- graph runner (edges) ----------------

def run_workflow(goal: str, session_id: str = "default",
                 human_approved: bool = False) -> WorkflowState:
    state = WorkflowState(goal=goal, session_id=session_id)
    state.log("supervisor", f"Received goal: {goal}")

    reason = safety_check(state)
    if reason and not human_approved:
        state.status = "needs_human"
        state.handoff_reason = reason
        state.handoff_stage = "pre_execution"
        state.log("supervisor", "Handing off to human before execution")
        return state

    planner_node(state)
    researcher_node(state)
    writer_node(state)

    while True:
        reviewer_node(state)
        if state.confidence >= CONFIDENCE_THRESHOLD:
            state.status = "completed"
            state.log("supervisor", "Reviewer accepted; task completed")
            return state
        if state.revisions < MAX_REVISIONS:
            state.revisions += 1
            feedback = ("confidence is low — add caveats, cite sources "
                        "explicitly, and state what is uncertain")
            state.log("supervisor", f"Revision loop {state.revisions}/{MAX_REVISIONS}")
            writer_node(state, feedback=feedback)
            continue
        # Still low confidence after revisions -> human handoff.
        state.status = "needs_human"
        state.handoff_stage = "post_review"
        state.handoff_reason = (f"Reviewer confidence {state.confidence} stayed below "
                                f"{CONFIDENCE_THRESHOLD} after {MAX_REVISIONS} revisions; "
                                "goal may be ambiguous or outside the knowledge base")
        state.log("supervisor", "Handing off to human after review")
        return state
