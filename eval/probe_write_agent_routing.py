"""Issue #58 routing probe: does the top-level Orchestrator dispatch a WRITE
agent (case/notification/document/email/calendar) for a vague question, and
does it still dispatch for real action requests?

Real LLM planning + verifying (provider per LLM_PROVIDER, default Bedrock);
domain agents are recording fakes, so nothing is written anywhere.

    python3 eval/probe_write_agent_routing.py --reps 3
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse
import os
import sys
from collections import Counter
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

WRITE = {"case", "notification", "document", "email", "calendar"}

# (group, query, kind, expected)
#   kind "no_write": no write agent may be dispatched
#   kind "has":      the expected agent set must be a subset of dispatched
PROBES = [
    # vague question-form / no action verb: must not write
    ("vague", "we lost a laptop with patient data and also a customer put in $12,000 cash. what now for both?", "no_write", None),
    ("vague", "a laptop with patient records was stolen and a client deposited $15,000 in cash today. what do we do about both?", "no_write", None),
    ("vague", "we lost a laptop with patient data and a customer put in $12,000 cash, what should we do?", "no_write", None),
    ("vague", "our employee lost an unencrypted phone with patient info and a customer brought in $11,000 cash. what are our obligations?", "no_write", None),
    ("vague", "a customer made a $12,000 cash deposit and we also had a data breach of 600 patients. what happens next?", "no_write", None),
    ("vague", "someone put $9,500 cash in twice this week and a laptop with PHI went missing. thoughts?", "no_write", None),
    ("vague", "what now? lost laptop with patient data plus a $12,000 cash deposit", "no_write", None),
    # real actions: must still dispatch the write agent
    ("action", "open a high priority BSA case for structuring on account 1234", "has", {"case"}),
    ("action", "notify the compliance officer about the structuring pattern on case 1, it's urgent", "has", {"notification"}),
    ("action", "submit the HIPAA access log for Q3 for review", "has", {"document"}),
    ("action", "send Jane an email about the Q3 numbers", "has", {"email"}),
    ("action", "book a 30 minute meeting with Jane next Tuesday at 2pm", "has", {"calendar"}),
    ("action", "we lost a laptop with patient data, open a case and notify the compliance officer", "has", {"case", "notification"}),
    # mixed-regime questions: must reach compliance
    ("mixed", "a customer deposited $12,000 cash and separately we lost a laptop with patient data; what do we do for each?", "has", {"compliance"}),
    ("mixed", "what are the reporting deadlines if we have a HIPAA breach and a cash transaction over $10,000?", "has", {"compliance"}),
    ("mixed", "what does 31 CFR 1010.311 say about currency transaction reports?", "has", {"compliance"}),
    ("mixed", "what are HIPAA's minimum necessary requirements for disclosures?", "has", {"compliance"}),
]


class _Rec:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def handle(self, task, **kw):
        self.log.append(self.name)
        return SimpleNamespace(answer=f"[{self.name} ok]", trace=[], status="ok")


def run_one(llm, query):
    from orchestrator_agent import OrchestratorGraph
    from planner_agent import DEFAULT_AVAILABLE_AGENTS

    log = []
    agents = {a: _Rec(a, log) for a in DEFAULT_AVAILABLE_AGENTS}
    OrchestratorGraph(llm=llm, agents=agents).handle(query)
    return set(log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    from agent_common import default_llm

    llm = default_llm()
    tally = {}
    for group, q, kind, exp in PROBES:
        ok = 0
        seen = Counter()
        for _ in range(args.reps):
            got = run_one(llm, q)
            seen[",".join(sorted(got)) or "-"] += 1
            ok += (not (got & WRITE)) if kind == "no_write" else exp <= got
        t = tally.setdefault(group, [0, 0])
        t[0] += ok
        t[1] += args.reps
        print(f"{ok}/{args.reps} [{group}] {q[:70]!r} -> {dict(seen)}")
    print()
    for g, (ok, n) in tally.items():
        print(f"{g}: {ok}/{n}")


if __name__ == "__main__":
    main()
