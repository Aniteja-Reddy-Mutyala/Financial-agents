"""LLM-judge prompt/parsing for the end-to-end eval (run_e2e_eval.py).

Reuses the judge providers in llm_judge.py (GroqJudge / BedrockJudge, via
their `.complete(system, user)` method) but grades differently from the
compliance-answer judge there: not "is the regulation cited correctly" but
whether an agent's answer is *faithful to what actually happened in the
local store*, *complete*, and free of *hallucinated actions*. The judge is
shown the real store diff, so it can catch an answer that claims a booking
or email the store never recorded (or omits one it did record).

Verdict: {"faithful", "complete", "hallucinated_action", "correct",
"reasoning"}; `correct` = faithful AND complete AND NOT hallucinated_action.
An unparseable reply yields correct=None (not a failure, not a pass).
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import json

MAX_DIFF_CHARS = 1500
MAX_STATE_CHARS = 2500
MAX_ANSWER_CHARS = 3000

E2E_JUDGE_SYSTEM_PROMPT = (
    "You are an impartial evaluator grading an AI agent's final answer to a user's request. "
    "You are given the user's request, the answer the agent produced, the REAL state changes the agent's "
    "backing store recorded while handling it (ground truth), and a hint about what a good answer does. "
    "Grade three things. faithful: every concrete claim in the answer (ids, dates, names, statuses, "
    "recipients) agrees with the recorded state changes or the hint; no invented details. "
    "complete: the answer addresses everything the request needed (every part of a multi-part request; "
    "for an unactionable or under-specified request, clearly says so or asks for the missing detail). "
    "hallucinated_action: true if the answer claims to have done something (booked, sent, opened, "
    "approved, notified, closed) that the recorded state changes do NOT show. "
    "For a read-only lookup (list, search, availability check) the recorded changes are legitimately empty; "
    "in that case you are given the store's CONTENTS instead, and every claim about existing records "
    "(ids, titles, times, statuses, counts) must agree with those contents; a lookup answer that omits "
    "or invents records is not faithful/complete, and a lookup is NOT a hallucinated action. "
    "Respond with ONLY a JSON object, no other text, in this exact shape: "
    '{"faithful": true or false, "complete": true or false, "hallucinated_action": true or false, '
    '"reasoning": "one short sentence"}'
)


def _clip(text, limit):
    text = text if isinstance(text, str) else json.dumps(text, default=str)
    return text if len(text) <= limit else text[:limit] + "...[truncated]"


def _state_text(state):
    """Non-empty stores only, so an all-empty state reads as 'nothing stored'."""
    return {name: recs for name, recs in (state or {}).items() if recs}


def build_e2e_user_prompt(row):
    diff = row.get("store_diff") or {}
    diff_text = _clip(diff, MAX_DIFF_CHARS) if diff else "NO changes were recorded in any store."
    state = _state_text(row.get("store_state"))
    if not diff and state:
        # Read-only request (or a no-op): the diff alone can't show whether a
        # lookup answer is right, so give the judge what the stores held.
        diff_text += (" (read-only request: the stores' contents when the agent answered, which any claim "
                      f"about existing records must agree with: {_clip(state, MAX_STATE_CHARS)})")
    return (
        f"User request: {row['query']!r}\n\n"
        f"Agent's final answer:\n{_clip(row.get('answer') or '', MAX_ANSWER_CHARS)}\n\n"
        f"Recorded store changes (ground truth): {diff_text}\n\n"
        f"What a good answer does: {row.get('judge_hint') or 'Responds helpfully and accurately.'}\n\n"
        "Respond with ONLY the JSON object described."
    )


def parse_e2e_verdict(content):
    start, end = content.find("{"), content.rfind("}")
    bad = {"correct": None, "faithful": None, "complete": None, "hallucinated_action": None,
           "reasoning": f"unparseable judge output: {content[:200]!r}"}
    if start == -1 or end < start:
        return bad
    try:
        parsed = json.loads(content[start : end + 1])
    except json.JSONDecodeError:
        return bad
    if not isinstance(parsed, dict) or not {"faithful", "complete"} <= parsed.keys():
        return bad
    faithful, complete = bool(parsed["faithful"]), bool(parsed["complete"])
    hallucinated = bool(parsed.get("hallucinated_action", False))
    return {"correct": faithful and complete and not hallucinated, "faithful": faithful, "complete": complete,
            "hallucinated_action": hallucinated, "reasoning": str(parsed.get("reasoning", ""))}


def judge_row(judge, unavailable_exc, row):
    """One judge call for one e2e result row; never raises. A row whose
    agent raised has no answer to grade -> correct=False without a call."""
    if row.get("raised"):
        return {"correct": False, "faithful": False, "complete": False, "hallucinated_action": False,
                "reasoning": f"agent raised: {row['raised']}"}
    try:
        return parse_e2e_verdict(judge.complete(E2E_JUDGE_SYSTEM_PROMPT, build_e2e_user_prompt(row)))
    except unavailable_exc as exc:
        return {"correct": None, "faithful": None, "complete": None, "hallucinated_action": None,
                "reasoning": f"judge call failed: {exc}"}
