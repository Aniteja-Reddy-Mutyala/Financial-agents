"""Quick A/B probe (not a full re-measurement): does adding a `reasoning`
field immediately before `content_source` reduce the one confusion pattern
measure_structured_planner.py found (bare follow-ups like "did they
accept?" misread as self instead of history_turn, 2/5 on ho6)? Small rep
count, checking direction of effect only, per the user's guidance passed
along in the branch's Phase 1 follow-up message.
"""
import json
import sys

sys.path.insert(0, "src")

from anthropic_llm import AnthropicSummarizer
from structured_planner_prompts import STRUCTURED_PLANNER_SYSTEM_PROMPT, build_structured_planner_message
from subtask_schema import parse_structured_plan

AVAILABLE_AGENTS = {"compliance", "research", "calendar", "email", "case", "notification", "document"}

# Baseline prompt (Phase 1, committed): content_source only, no reasoning field.
BASELINE_PROMPT = STRUCTURED_PLANNER_SYSTEM_PROMPT

# Variant: same prompt, with a `reasoning` field required immediately before
# `content_source` ("later fields are conditioned on earlier ones" — write
# the referent/why out before committing to the enum value).
REASONING_PROMPT = STRUCTURED_PLANNER_SYSTEM_PROMPT.replace(
    "Each array element is an object with exactly these keys:\n"
    "  \"agent\": one of the names above, lowercase, exactly as spelled.\n"
    "  \"task\": the piece of the request that agent should handle, in "
    "the user's own words, rephrased to stand alone if needed. Include "
    "concrete identifying details (a case/document id, a name, a "
    "subject) directly in this text when they are already known — "
    "content_source (below) is for pulling in CONTENT the receiving "
    "agent could not otherwise see, not a substitute for naming the "
    "thing you're talking about.\n"
    "  \"content_source\":",
    "Each array element is an object with exactly these keys, IN THIS "
    "ORDER:\n"
    "  \"agent\": one of the names above, lowercase, exactly as spelled.\n"
    "  \"task\": the piece of the request that agent should handle, in "
    "the user's own words, rephrased to stand alone if needed. Include "
    "concrete identifying details (a case/document id, a name, a "
    "subject) directly in this text when they are already known — "
    "content_source (below) is for pulling in CONTENT the receiving "
    "agent could not otherwise see, not a substitute for naming the "
    "thing you're talking about.\n"
    "  \"reasoning\": ONE sentence, written BEFORE you decide "
    "content_source: what is this subtask actually referring to (a "
    "fact from this turn's own plan, a fact from an earlier "
    "conversation turn, an unlabelled case, or nothing at all), and "
    "why. Decide this first, then let it determine content_source.\n"
    "  \"content_source\":",
)
assert REASONING_PROMPT != BASELINE_PROMPT, "replacement did not match - check prompt text"


# ho6-shaped bare follow-ups: a short yes/no-style question with no explicit
# referring pronoun ("it", "that"), after an email was sent. This is exactly
# the confusion pattern measure_structured_planner.py found (2/5 misses).
PROBES = [
    dict(
        id="ho6_original",
        query="did they accept?",
        history=[{"query": "email jane asking if she can make the 3pm slot", "answer": "Email sent to Jane."}],
        expect=dict(agent="email", kind="history_turn"),
    ),
    dict(
        id="bare_followup_document",
        query="is it done yet?",
        history=[{"query": "submit the Q3 HIPAA access log for review", "answer": "Document #4 submitted for review."}],
        expect=dict(agent="document", kind="history_turn"),
    ),
]


def grade(subtasks, expect):
    match = next((s for s in subtasks if s["agent"] == expect["agent"]), None)
    if match is None:
        return False, "agent_missing"
    kind = (match.get("content_source") or {}).get("kind", "self")
    return kind == expect["kind"], kind


def run(prompt, label, reps):
    llm = AnthropicSummarizer()
    hits, total = 0, 0
    for probe in PROBES:
        for rep in range(reps):
            msg = build_structured_planner_message(probe["query"], history=probe["history"])
            raw = llm.chat(prompt, msg)
            subtasks, err = parse_structured_plan(raw, AVAILABLE_AGENTS)
            ok, detail = (False, f"parse_error:{err}") if err else grade(subtasks, probe["expect"])
            hits += ok
            total += 1
            print(f"[{label}] {probe['id']} rep{rep+1}: hit={ok} detail={detail} raw={raw[:200]!r}")
    print(f"[{label}] {hits}/{total} = {hits/total:.1%}")
    return hits, total


def main():
    reps = 5
    print("=== BASELINE (no reasoning field) ===")
    b_hits, b_total = run(BASELINE_PROMPT, "baseline", reps)
    print("\n=== VARIANT (reasoning field before content_source) ===")
    r_hits, r_total = run(REASONING_PROMPT, "reasoning", reps)

    print("\n=== SUMMARY ===")
    print(f"baseline:  {b_hits}/{b_total} = {b_hits/b_total:.1%}")
    print(f"reasoning: {r_hits}/{r_total} = {r_hits/r_total:.1%}")


if __name__ == "__main__":
    main()
