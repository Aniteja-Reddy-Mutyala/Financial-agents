"""Presentation helper shared by the Streamlit pages (no business logic)."""
import re

_UNESCAPED_DOLLAR = re.compile(r"(?<!\\)\$")


def escape_dollars(text: str) -> str:
    """Escape `$` so Streamlit's markdown doesn't treat "$10,000 ... $5,000"
    as an inline LaTeX span (issue #29). Already-escaped `\\$` is left alone."""
    return _UNESCAPED_DOLLAR.sub(r"\\$", text or "")


def answer_body(answer: str, subtasks=None) -> str:
    """Drop a trailing "Citations: ..." line — but only when it is actually
    safe to assume it's trailing. That line is the Compliance agent's own
    answer format (demo.py wants it inline; this UI would otherwise render
    it twice when a single-compliance-subtask plan forwards that answer
    verbatim with no extra composition — see orchestrator_agent.py's
    compose_node, the only path that forwards an agent's answer unmodified).

    GitHub #71: when more than one subtask ran, the final answer may be
    several agents' answers concatenated (the Orchestrator's ChatterUnavailable
    fallback when the composer LLM fails) or otherwise contain an earlier
    agent's own embedded "Citations:" footer that is NOT the end of the
    overall answer. `rsplit("\\n\\nCitations:", 1)[0]` would then cut off
    everything after that footer, silently dropping every later agent's
    whole answer. So only strip it in the one case the docstring above
    actually describes: at most one subtask (including the no-subtask
    clarify/ack replies, which never have this footer anyway)."""
    answer = answer or ""
    if subtasks and len(subtasks) > 1:
        return answer
    return answer.rsplit("\n\nCitations:", 1)[0]
