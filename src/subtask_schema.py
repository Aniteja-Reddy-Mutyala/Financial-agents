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
  - {"kind": "entity", "entity_type": "case", "entity_id": int} - legacy
    single-field way to carry an explicit record reference; superseded by
    the separate `entity_ref` field below for new plans, kept here so an
    older-shaped reply still resolves.

`entity_ref` (optional, SEPARATE from and combinable with content_source):
  {"entity_type": "case", "entity_id": int} - this subtask refers to a
  specific case by number, independent of where its CONTENT comes from.
  Added after the Phase 1 live check found that "add a note to that case
  summarizing the research" needs BOTH an entity to resolve ("that case")
  AND a content source ("the research", from history) at once — the
  original one-of-four-kinds content_source couldn't express both, so it
  fell back to dumping a whole prior-turn answer blob and left the case
  agent's own prose id-extraction (issue #73) to fail on it. With
  `entity_ref` set, resolve_subtask_task appends an explicit "(regarding
  case N)" the same way the old _with_case_number regex did, AND still
  resolves content_source on top — so the receiving agent is never left to
  infer the id from unstructured text.

Any field the Planner gets wrong or omits is repaired to {"kind": "self"}
(content_source) / None (entity_ref) in _repair_content_source/
_repair_entity_ref, not dropped or raised — the subtask still dispatches
("self-contained but maybe missing context" is a less bad failure than a
dispatch that errors)."""
import json
import os
import re

import scope_parts
from agent_common import STATUS_OK, cut_at_boundary
from record_query import is_list_or_account_task

VALID_KINDS = frozenset({"self", "same_turn", "history_turn", "entity"})
_RESULT_CHARS = 1500
_CASE_NUMBER_IN_TASK = re.compile(r"\b(?:case|ticket)\s*#?\s*\d+|#\s*\d+", re.IGNORECASE)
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


def _repair_entity_ref(raw):
    """Validate/normalize entity_ref. Anything malformed or absent becomes
    None (no entity reference), same "repair, don't drop the subtask"
    principle as _repair_content_source."""
    if not isinstance(raw, dict):
        return None
    etype = raw.get("entity_type")
    eid = raw.get("entity_id")
    if etype != "case" or isinstance(eid, bool) or not isinstance(eid, (int, str)) or not str(eid).strip().isdigit():
        return None
    return {"entity_type": "case", "entity_id": int(str(eid).strip())}


# `fact_kind` (compliance subtasks only): what KIND of fact the user is asking for. Decides retention-vs-deadline
# in the compliance agent instead of regexes over the question (GitHub #61/#64). `fact_evidence` is a verbatim
# quote of the user's own words that justifies it, written BEFORE fact_kind in the Planner's reply; code only
# trusts the kind when that quote really is in the user's message (validated_fact_kind).
FACT_KINDS = frozenset({"retention", "deadline", "threshold", "security_rule", "legal_process", "law_enforcement"})  # "none"/anything else = no opinion
# "security_rule" (GitHub #14): the user asks how to protect ELECTRONIC health data (systems, access, backups,
# hackers, ransomware), i.e. the HIPAA Security Rule, whatever words they used. The compliance agent then treats
# the question as HIPAA and adds the Security Rule searches (agents.SECURITY_RULE_QUERIES).
MIN_EVIDENCE_CHARS = 6


def _norm(text) -> str:
    return " ".join(str(text or "").casefold().split())


def _repair_fact(item) -> dict:
    """{"fact_kind", "fact_evidence"} when both are well-formed, else {} (no opinion). Never raises."""
    try:
        kind = str(item.get("fact_kind", "")).strip().lower()
        evidence = item.get("fact_evidence")
        if kind in FACT_KINDS and isinstance(evidence, str) and evidence.strip():
            return {"fact_kind": kind, "fact_evidence": evidence.strip()}
    except Exception:
        pass
    return {}


# `bsa_topic` (compliance subtasks only, GitHub #25): is this a bank's own SAR filing question or a question about
# who may be told about / given a SAR or its facts (information sharing)? The small intent classifier swaps these two
# on filing-mechanics questions that never say "SAR". `bsa_evidence` is a verbatim quote of the user's words, written
# BEFORE bsa_topic; code only trusts the topic when that quote is in the user's message (validated_bsa_topic).
BSA_TOPICS = frozenset({"sar_filing", "info_sharing"})  # "other"/"none"/anything else = no opinion


def _repair_bsa(item) -> dict:
    """{"bsa_topic", "bsa_evidence"} when both are well-formed, else {} (no opinion). Never raises."""
    try:
        topic = str(item.get("bsa_topic", "")).strip().lower()
        evidence = item.get("bsa_evidence")
        if topic in BSA_TOPICS and isinstance(evidence, str) and evidence.strip():
            return {"bsa_topic": topic, "bsa_evidence": evidence.strip()}
    except Exception:
        pass
    return {}


def validated_bsa_topic(subtask, user_text):
    """The subtask's bsa_topic ("sar_filing"/"info_sharing"), but only when its evidence quote is a substring
    (whitespace/case-insensitive) of the USER'S OWN words; None otherwise. Never raises."""
    try:
        topic = str(subtask.get("bsa_topic", "")).strip().lower()
        evidence = _norm(subtask.get("bsa_evidence"))
        if topic in BSA_TOPICS and len(evidence) >= MIN_EVIDENCE_CHARS and evidence in _norm(user_text):
            return topic
    except Exception:
        pass
    return None


# `needs_context` (compliance subtasks only, GitHub #14): does the user's OWN message depend on earlier turns because
# it points back at something unstated ("what does it require", "is that mandatory")? `context_evidence` is written
# BEFORE it: the exact referring words copied from the user's message, or "none" when the message is self-contained
# ("IT" meaning information technology, as in "our health IT systems", is not a pronoun). Code only uses a
# validated "no", to skip the context-free clarification question; anything else keeps the old regex check.
NEEDS_CONTEXT_VALUES = frozenset({"yes", "no"})
_NO_EVIDENCE = frozenset({"", "none", "n/a", "na", "-", "null"})


def _repair_context(item) -> dict:
    """{"needs_context", "context_evidence"} when the decision is yes/no and the evidence is a string, else {}."""
    try:
        decision = str(item.get("needs_context", "")).strip().lower()
        evidence = item.get("context_evidence", "")
        if decision in NEEDS_CONTEXT_VALUES and isinstance(evidence, str):
            return {"needs_context": decision, "context_evidence": evidence.strip()}
    except Exception:
        pass
    return {}


def validated_needs_context(subtask, user_text):
    """"yes" or "no" when the subtask's needs_context is consistent with its evidence, else None (use the regex check).
    "no" needs an empty/"none" evidence (a "no" that still quotes a referring phrase contradicts itself); "yes" needs a
    quote that is a substring (whitespace/case-insensitive) of the USER'S OWN words. Never raises."""
    try:
        decision = str(subtask.get("needs_context", "")).strip().lower()
        evidence = _norm(subtask.get("context_evidence"))
        if decision == "no" and evidence in _NO_EVIDENCE:
            return "no"
        if decision == "yes" and evidence not in _NO_EVIDENCE and evidence in _norm(user_text):
            return "yes"
    except Exception:
        pass
    return None


def validated_fact_kind(subtask, user_text):
    """The subtask's fact_kind, but only when its evidence quote is a substring (whitespace/case-insensitive) of
    the USER'S OWN words `user_text`; None otherwise (missing, malformed, or an invented/paraphrased quote), in
    which case the caller keeps its pre-schema behaviour. Never raises."""
    try:
        kind = str(subtask.get("fact_kind", "")).strip().lower()
        evidence = _norm(subtask.get("fact_evidence"))
        if kind in FACT_KINDS and len(evidence) >= MIN_EVIDENCE_CHARS and evidence in _norm(user_text):
            return kind
    except Exception:
        pass
    return None


# `record_access` (GitHub #111, free-text planner only): a line BEFORE the agent lines, `record_access: <exact words or
# none> | <yes or no>`. yes = the user asks how to prove or log who viewed, changed or tampered with a patient's
# electronic record (HIPAA Security Rule audit controls), whatever words ("online", "web portal") they use. The quote is
# written before the decision; code only trusts a "yes" whose quote is in the user's own words.
_RECORD_ACCESS_LINE = re.compile(r"^\s*record_access\s*:\s*(.*)$", re.I | re.M)


def parse_record_access(raw):
    """(evidence, decision) from the planner's `record_access: <quote> | <yes|no>` line, else None. First such line
    wins. Not validated here (see validated_record_access). Never raises."""
    try:
        m = _RECORD_ACCESS_LINE.search(str(raw or ""))
        if not m or "|" not in m.group(1):
            return None
        evidence, decision = m.group(1).rsplit("|", 1)
        return evidence.strip().strip("'\""), decision.strip().rstrip(".").strip().lower()
    except Exception:
        return None


def validated_record_access(parsed, user_text):
    """The evidence quote when the parsed line says yes and its quote (>= MIN_EVIDENCE_CHARS) is a substring
    (whitespace/case-insensitive) of the USER'S OWN words; None otherwise. Never raises."""
    try:
        evidence, decision = parsed
        if decision == "yes" and len(_norm(evidence)) >= MIN_EVIDENCE_CHARS and _norm(evidence) in _norm(user_text):
            return evidence
    except Exception:
        pass
    return None


def parse_structured_plan(raw: str, available_agents, query: str = ""):
    """(subtasks, error) view of `parse_structured_plan_ex` (see there)."""
    subtasks, error, _declined = parse_structured_plan_ex(raw, available_agents, query)
    return subtasks, error


def parse_structured_plan_ex(raw: str, available_agents, query: str = ""):
    """Parse the Planner's JSON-array reply into [{"agent", "task",
    "content_source"}, ...]. Returns ([], reason, []) on total failure (bad
    JSON, not a list, no valid entries) so the caller can fall back to the
    existing keyword/DEFAULT_AGENT fallback — same contract as plan_node's
    existing handling of a malformed free-text plan.

    Issue #35: a `none` element may carry `quote` (exact words of the user's
    message `query`) and `none_kind` (scope_parts.NONE_KINDS). When every none
    element is typed and its quote validates, none no longer swallows the plan:
    real subtasks are kept and the validated out-of-scope quotes come back as the
    third value (`declined`). An untyped/unvalidated none keeps the old rule (the
    none plan wins). A sole typed none plan carries `none_kind`/`quote`."""
    if not isinstance(raw, str):
        return [], "not_a_string", []
    text = _FENCE.sub("", raw).strip()
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return [], f"json_parse_error: {exc}", []
    if not isinstance(data, list):
        return [], "not_a_json_array", []

    subtasks = []
    none_parts = []
    about_subtasks = []
    for item in data:
        if not isinstance(item, dict):
            continue
        agent = str(item.get("agent", "")).strip().lower()
        task = str(item.get("task", "")).strip()
        if agent == "none":
            about = scope_parts.about_assistant_subtask(item.get("none_kind"), item.get("quote"), query, available_agents)
            if about:
                about_subtasks.append({**about, "content_source": {"kind": "self"}, "entity_ref": None})
                continue
            none_parts.append(scope_parts.repair_none_part(item.get("none_kind"), item.get("quote"), task, query))
            continue
        if agent not in available_agents or not task:
            continue
        subtasks.append({
            "agent": agent,
            "task": task,
            "content_source": _repair_content_source(item.get("content_source")),
            "entity_ref": _repair_entity_ref(item.get("entity_ref")),
            **(_repair_fact(item) if agent == "compliance" else {}),
            **(_repair_context(item) if agent == "compliance" else {}),
            **(_repair_bsa(item) if agent == "compliance" else {}),
        })
    if not any(s["agent"] == "help" for s in subtasks):  # issue #89: a real help element wins
        subtasks += about_subtasks[:1]
    if none_parts and (not subtasks or not scope_parts.typed(none_parts)):
        none_plan = {**scope_parts.none_plan_task(none_parts), "content_source": {"kind": "self"}, "entity_ref": None}
        return [none_plan], None, []
    if not subtasks:
        return [], "no_valid_subtasks", []
    return subtasks, None, scope_parts.declined_parts(none_parts)


def resolve_subtask_task(subtask: dict, index: int, same_turn_results: list, history: list) -> str:
    """Code-enforced content resolution for one subtask: entity_ref (if any)
    and content_source (already validated by _repair_entity_ref/
    _repair_content_source) are resolved TOGETHER, not one-or-the-other —
    "add a note to that case summarizing the research" needs both which
    case (entity_ref) and what content (content_source), and the receiving
    agent must see both explicitly rather than inferring the id from a
    content blob (see this module's docstring / issue #73). The entity
    suffix goes on first, before any content block, same positioning as the
    old _with_case_number regex helper ("passive suffixes before the
    appended result blocks so they never land inside the last block's
    text"). Returns the task text unchanged (plus any entity suffix) for
    "self", or for any content reference that doesn't actually resolve
    (out-of-range index, earlier step not ok, empty history) — the same
    "safe no-op on an unresolvable reference" behaviour the regex helpers
    already have, just driven by explicit fields instead of a pronoun
    guess."""
    task = subtask["task"]
    entity_ref = subtask.get("entity_ref")
    # #55: a case list/search or an account lookup is not about one case; no id is appended.
    no_case_id = subtask.get("agent") == "case" and is_list_or_account_task(task)
    if entity_ref and entity_ref.get("entity_type") == "case" and not no_case_id:
        task = f"{task} (regarding case {entity_ref['entity_id']})"

    source = subtask.get("content_source") or {"kind": "self"}
    kind = source.get("kind", "self")

    if kind == "same_turn":
        idx = source.get("subtask_index")
        if idx is None or idx >= index or idx < 0 or idx >= len(same_turn_results):
            return task
        ref = same_turn_results[idx]
        if ref.get("status") != STATUS_OK or not ref.get("answer"):
            return task
        # The planner named the case step as this subtask's source, and that step
        # returned the id of the case it opened/updated as data: pass it on, unless
        # the task already names a case (explicitly or via entity_ref).
        cid = ref.get("case_id")
        if (
            ref.get("agent") == "case"
            and isinstance(cid, int)
            and not isinstance(cid, bool)
            and not entity_ref
            and not no_case_id
            and not _CASE_NUMBER_IN_TASK.search(subtask["task"])
        ):
            task = f"{task} (regarding case {cid})"
        return f"{task}\n\n[result of step {idx}, {ref['agent']}]\n{cut_at_boundary(ref['answer'], _RESULT_CHARS)}"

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
        return f"{task}\n\n[prior turn's result]\n{cut_at_boundary(answer, _RESULT_CHARS)}"

    if kind == "entity" and not entity_ref and source.get("entity_type") == "case" and not no_case_id:
        # Legacy single-field path (no separate entity_ref given).
        return f"{task} (regarding case {source['entity_id']})"

    return task


def _same_turn_dep(subtask: dict, count: int):
    """The in-range, non-self same_turn dependency index of `subtask`'s
    content_source, or None when it has none or the reference is unusable."""
    source = subtask.get("content_source")
    if not isinstance(source, dict) or source.get("kind") != "same_turn":
        return None
    dep = source.get("subtask_index")
    if not isinstance(dep, int) or isinstance(dep, bool) or dep < 0 or dep >= count:
        return None
    return dep


def order_by_same_turn(subtasks: list):
    """Code-level order guarantee for the structured path: a subtask whose
    content_source is same_turn must run after the subtask it points at.
    Stable topological order (Kahn, always taking the lowest original index
    that is ready), so a plan that is already correct comes back unchanged
    and independent subtasks keep their relative order.

    Index design: `resolve_subtask_task` reads `results[subtask_index]` where
    results is in DISPATCH order, so every in-range same_turn index is
    REMAPPED to the referenced subtask's new position (on copies; inputs are
    never mutated). Unusable references (non-int, bool, negative,
    out-of-range, self) create no ordering edge and are left as the planner
    wrote them, except a self reference, which is remapped to its own new
    position so it can never point at a different subtask. Subtasks stuck in
    a cycle are appended in original order (fail open).

    Returns (ordered, notes): notes is empty when nothing changed."""
    n = len(subtasks)
    if n < 2:
        return subtasks, []
    deps = {}
    for i, s in enumerate(subtasks):
        d = _same_turn_dep(s, n)
        if d is not None and d != i:
            deps[i] = d
    order, placed = [], set()
    while len(order) < n:
        ready = next((i for i in range(n) if i not in placed and (i not in deps or deps[i] in placed)), None)
        if ready is None:
            break
        order.append(ready)
        placed.add(ready)
    notes = []
    leftover = [i for i in range(n) if i not in placed]
    if leftover:
        notes.append(f"same_turn dependency cycle among subtasks {leftover}; kept the planner's order for them")
        order.extend(leftover)
    if order == list(range(n)):
        return subtasks, notes
    new_pos = {orig: pos for pos, orig in enumerate(order)}
    out = []
    for orig in order:
        s = subtasks[orig]
        dep = _same_turn_dep(s, n)
        if dep is not None:
            s = {**s, "content_source": {**s["content_source"], "subtask_index": new_pos[dep]}}
        out.append(s)
    notes.append(f"reordered subtasks {order} so same_turn sources run first")
    return out, notes
