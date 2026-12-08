"""Phase 1 (see the branch's exploration notes): a structured subtask schema
for the top-level Planner, explored as an alternative to
orchestrator_agent.py's free-text reference-resolution regexes
(_is_vague/_refers_to_result/_with_context/_with_case_number/
_with_history_answer/... — see edit-orchestrator-agent). Wired into
planner_agent.plan_node/orchestrator_agent.dispatch_node behind the
structured_plan_enabled() flag below — OFF by default, so today's behavior
is unchanged unless USE_STRUCTURED_PLAN is set. Also exercised directly by
tests/test_subtask_schema.py.

The core idea: instead of asking the Planner LLM for free-text subtasks and
then having code GUESS where a vague task's content comes from (a pronoun
pointing at a same-turn subtask? a fact from a prior conversation turn? an
explicit id already in the text?), the Planner is asked to STATE that
explicitly per subtask as a `content_source`, and code only resolves and
validates what the Planner already named — "guarantees in code, hints go in
prompts" (CLAUDE.md), applied to reference resolution instead of just date
arithmetic.

content_source kinds:
  - {"kind": "self"} - subtask is self-contained, nothing to attach (default).
  - {"kind": "same_turn", "subtask_index": int} - the result of an earlier
    subtask in THIS turn's plan (0-based index into the plan).
  - {"kind": "history_turn", "turn_index": int} - a specific prior
    conversation turn's answer (negative index, Python-style: -1 = most
    recent turn).
  - {"kind": "entity", "entity_type": "case", "entity_id": int} - an
    explicit record reference (e.g. a case id), so a later subtask that says
    "the case" or "that case" carries a real id instead of leaving the
    receiving agent's own LLM parse to infer it from prose (see issue #73).

Any field the Planner gets wrong or omits is repaired to {"kind": "self"} in
_repair_content_source, not dropped or raised — the subtask still dispatches
("self-contained but maybe missing context" is a less bad failure than a
dispatch that errors)."""
import json
import os
import re

from agent_common import STATUS_OK

VALID_KINDS = frozenset({"self", "same_turn", "history_turn", "entity"})
_RESULT_CHARS = 1500
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def structured_plan_enabled() -> bool:
    """USE_STRUCTURED_PLAN=1 (or true/yes/on) switches plan_node/dispatch_node
    to this schema-based path. Default OFF: unset or any other value keeps
    today's free-text PLANNER_SYSTEM_PROMPT + regex-resolution behavior
    byte-for-byte unchanged (see edit-orchestrator-agent, edit-planner-agent)."""
    return (os.environ.get("USE_STRUCTURED_PLAN") or "").strip().lower() in ("1", "true", "yes", "on")


def _repair_content_source(raw) -> dict:
    """Validate/normalize whatever the Planner LLM put in content_source.
    Anything malformed or out of the known shapes becomes {"kind": "self"}
    rather than raising or silently keeping bad data."""
    if not isinstance(raw, dict):
        return {"kind": "self"}
    kind = raw.get("kind")
    if kind not in VALID_KINDS:
        return {"kind": "self"}
    if kind == "same_turn":
        idx = raw.get("subtask_index")
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
            return {"kind": "self"}
        return {"kind": "same_turn", "subtask_index": idx}
    if kind == "history_turn":
        idx = raw.get("turn_index", -1)
        if not isinstance(idx, int) or isinstance(idx, bool):
            return {"kind": "self"}
        return {"kind": "history_turn", "turn_index": idx}
    if kind == "entity":
        etype = raw.get("entity_type")
        eid = raw.get("entity_id")
        if etype != "case" or isinstance(eid, bool) or not isinstance(eid, (int, str)) or not str(eid).strip().isdigit():
            return {"kind": "self"}
        return {"kind": "entity", "entity_type": "case", "entity_id": int(str(eid).strip())}
    return {"kind": "self"}


def parse_structured_plan(raw: str, available_agents):
    """Parse the Planner's JSON-array reply into [{"agent", "task",
    "content_source"}, ...]. Returns ([], reason) on total failure (bad
    JSON, not a list, no valid entries) so the caller can fall back to the
    existing keyword/DEFAULT_AGENT fallback — same contract as plan_node's
    existing handling of a malformed free-text plan."""
    if not isinstance(raw, str):
        return [], "not_a_string"
    text = _FENCE.sub("", raw).strip()
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return [], f"json_parse_error: {exc}"
    if not isinstance(data, list):
        return [], "not_a_json_array"

    subtasks = []
    for item in data:
        if not isinstance(item, dict):
            continue
        agent = str(item.get("agent", "")).strip().lower()
        task = str(item.get("task", "")).strip()
        if agent == "none":
            return [{"agent": "none", "task": task or "not a request for any available agent", "content_source": {"kind": "self"}}], None
        if agent not in available_agents or not task:
            continue
        subtasks.append({
            "agent": agent,
            "task": task,
            "content_source": _repair_content_source(item.get("content_source")),
        })
    if not subtasks:
        return [], "no_valid_subtasks"
    return subtasks, None


def resolve_subtask_task(subtask: dict, index: int, same_turn_results: list, history: list) -> str:
    """Code-enforced content resolution for one subtask, using the
    content_source it declared (already validated by _repair_content_source).
    Returns the task text unchanged for "self", or for any reference that
    doesn't actually resolve (out-of-range index, earlier step not ok, empty
    history) — the same "safe no-op on an unresolvable reference" behaviour
    the regex helpers already have, just driven by an explicit field instead
    of a pronoun guess."""
    task = subtask["task"]
    source = subtask.get("content_source") or {"kind": "self"}
    kind = source.get("kind", "self")

    if kind == "same_turn":
        idx = source.get("subtask_index")
        if idx is None or idx >= index or idx < 0 or idx >= len(same_turn_results):
            return task
        ref = same_turn_results[idx]
        if ref.get("status") != STATUS_OK or not ref.get("answer"):
            return task
        return f"{task}\n\n[result of step {idx}, {ref['agent']}]\n{ref['answer'][:_RESULT_CHARS]}"

    if kind == "history_turn":
        if not history:
            return task
        idx = source.get("turn_index", -1)
        try:
            turn = history[idx]
        except IndexError:
            return task
        answer = str(turn.get("answer", "")).strip()
        if not answer:
            return task
        return f"{task}\n\n[prior turn's result]\n{answer[:_RESULT_CHARS]}"

    if kind == "entity" and source.get("entity_type") == "case":
        return f"{task} (regarding case {source['entity_id']})"

    return task
