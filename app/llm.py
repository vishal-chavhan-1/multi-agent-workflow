"""LLM brain for the writer agent.

Default: deterministic mock synthesis (zero API keys, fully offline).
If OPENAI_API_KEY or ANTHROPIC_API_KEY is set, the writer uses that
provider instead and falls back to the mock on any error — the
workflow never breaks because a provider is down.
"""
import os

import httpx


def _mock_write(goal, findings, feedback=None):
    lines = [f"## Answer: {goal}", ""]
    if findings:
        lines.append("Based on the research step:")
        for f in findings:
            lines.append(f"- {f}")
        lines.append("")
    lines.append("In short: the agents planned the task, gathered the "
                 "evidence above with tool calls, and this draft "
                 "synthesises it into one answer.")
    if feedback:
        lines.append("")
        lines.append(f"Revision note (reviewer feedback addressed): {feedback}")
    return "\n".join(lines)


def _openai_write(goal, findings, feedback):
    r = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        json={"model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
              "messages": [
                  {"role": "system", "content": "You are the writer agent in a "
                   "multi-agent workflow. Write a clear, cited answer."},
                  {"role": "user", "content":
                   f"Goal: {goal}\nFindings:\n" + "\n".join(findings) +
                   (f"\nReviewer feedback to address: {feedback}" if feedback else "")}]},
        timeout=30)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def _anthropic_write(goal, findings, feedback):
    r = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                 "anthropic-version": "2023-06-01"},
        json={"model": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
              "max_tokens": 1024,
              "messages": [{"role": "user", "content":
                            f"Goal: {goal}\nFindings:\n" + "\n".join(findings) +
                            (f"\nReviewer feedback to address: {feedback}" if feedback else "")}]},
        timeout=30)
    r.raise_for_status()
    return "".join(b.get("text", "") for b in r.json().get("content", []))


def write_draft(goal, findings, feedback=None):
    """Return (draft_text, brain_name)."""
    for env, fn, name in [("OPENAI_API_KEY", _openai_write, "openai"),
                          ("ANTHROPIC_API_KEY", _anthropic_write, "anthropic")]:
        if os.getenv(env):
            try:
                text = fn(goal, findings, feedback)
                if text and text.strip():
                    return text, name
            except Exception:
                continue  # fall through to next provider / mock
    return _mock_write(goal, findings, feedback), "mock"
