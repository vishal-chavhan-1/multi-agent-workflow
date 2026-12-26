"""Tools the researcher agent can call.

All tools run offline: a safe calculator (AST-based, no eval),
keyword search over a small built-in knowledge base, and a
date/time tool. Swap KNOWLEDGE_BASE for Chroma/pgvector retrieval
in production — the interface (query -> cited snippets) stays.
"""
import ast
import operator
import re
from datetime import datetime, timezone

KNOWLEDGE_BASE = [
    {"title": "Redis basics",
     "text": "Redis is an in-memory data store used for caching, "
             "rate limiting, queues and pub/sub. It supports strings, "
             "hashes, lists, sets and sorted sets with optional persistence."},
    {"title": "PostgreSQL basics",
     "text": "PostgreSQL is a relational database with ACID transactions, "
             "JSONB support, full-text search and the pgvector extension "
             "for embedding similarity search."},
    {"title": "FastAPI basics",
     "text": "FastAPI is a Python web framework for building APIs with "
             "type hints, automatic OpenAPI docs and async support "
             "on top of Starlette and Pydantic."},
    {"title": "RAG overview",
     "text": "Retrieval-Augmented Generation grounds an LLM answer in "
             "retrieved documents: chunk documents, embed them, retrieve "
             "the most relevant chunks, then generate with citations."},
    {"title": "Celery basics",
     "text": "Celery is a distributed task queue for Python. Workers "
             "execute background jobs pulled from a broker such as Redis, "
             "with retries, scheduling and result backends."},
    {"title": "LLM gateway pattern",
     "text": "An LLM gateway proxies all model calls through one service "
             "that enforces per-team budgets, rate limits and automatic "
             "provider failover between OpenAI, Anthropic and local models."},
    {"title": "Agent orchestration",
     "text": "Multi-agent systems split work between specialised agents: "
             "a planner decomposes the goal, workers call tools, a writer "
             "synthesises, and a reviewer checks quality before delivery. "
             "Low-confidence results are handed to a human."},
]

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


MAX_RESULT = 1e15


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 16 or abs(left) > 1e6):
            raise ValueError("Exponent too large")
        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise ValueError("Division by zero")
        value = _OPS[type(node.op)](left, right)
        if isinstance(value, complex) or abs(value) > MAX_RESULT:
            raise ValueError("Result too large")
        return value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Unsupported expression")


def calculator(expression: str) -> dict:
    """Safely evaluate an arithmetic expression like '12 * (3 + 4)'."""
    expr = expression.strip()
    if len(expr) > 100 or not re.fullmatch(r"[0-9\.\+\-\*/%\(\)\s]+", expr):
        raise ValueError(f"Not a pure arithmetic expression: {expression!r}")
    tree = ast.parse(expr, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 50:
        raise ValueError("Expression too complex")
    value = _eval_node(tree)
    return {"tool": "calculator", "input": expr, "result": value}


def extract_expression(text: str):
    """Pull an arithmetic expression out of a natural-language goal.

    Avoids false positives: ISO dates (2026-12-25) and ranges
    (pages 10-20) are not arithmetic unless the goal asks to calculate.
    """
    cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text)
    asks_calc = bool(re.search(r"\b(calculate|compute|evaluate|solve)\b|=",
                               cleaned, re.I))
    pattern = (r"(\(?\s*\d+(?:\.\d+)?\s*"
               r"(?:(?:\*\*|[+*/%])\s*\(?\s*-?\d+(?:\.\d+)?\)?\s*"
               r"|\s+-\s+\(?\s*\d+(?:\.\d+)?\)?\s*)+)")
    m = re.search(pattern, cleaned)
    if not m and asks_calc:
        m = re.search(r"(\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?)", cleaned)
    if not m:
        return None
    expr = m.group(1).strip().rstrip(".,")
    while expr.count(")") > expr.count("(") and expr.endswith(")"):
        expr = expr[:-1].strip()
    expr += ")" * (expr.count("(") - expr.count(")"))
    return expr or None


def knowledge_search(query: str, top_k: int = 3) -> dict:
    """Keyword-overlap retrieval over the built-in knowledge base."""
    stop = {"what", "is", "the", "for", "used", "use", "how", "does",
            "explain", "tell", "about", "please", "and", "basics"}
    words = {w for w in re.findall(r"[^\W_]+", query.lower())
             if len(w) > 2 and w not in stop}
    scored = []
    for doc in KNOWLEDGE_BASE:
        title_words = set(re.findall(r"[^\W_]+", doc["title"].lower()))
        doc_words = set(re.findall(r"[^\W_]+",
                                   (doc["title"] + " " + doc["text"]).lower()))
        score = len(words & doc_words) + 2 * len(words & title_words)
        if score:
            scored.append((score, doc))
    scored.sort(key=lambda s: -s[0])
    hits = [{"title": d["title"], "snippet": d["text"], "score": s}
            for s, d in scored[:top_k]]
    return {"tool": "knowledge_search", "input": query, "hits": hits}


def current_datetime() -> dict:
    now = datetime.now(timezone.utc)
    return {"tool": "datetime", "result": now.isoformat(),
            "human": now.strftime("%A, %d %B %Y, %H:%M UTC")}
