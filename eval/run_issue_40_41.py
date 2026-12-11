"""Live answer check for GitHub #40 (SAR $5,000 / HIPAA 60-day) and #41 (SOX answered from BSA content).

Cases live in eval/issue_40_41_cases.json (written BEFORE the fix; do not edit to improve numbers).
Scoring is code-only: every `must` group needs a regex match in the answer body, no `must_not`
regex may match, and every title-prefixed CFR citation in the body must be among the retrieved
sections (an "invented" citation fails the case). A ~30-query regression slice of the existing
held-out sets (answer_threshold_heldout / answer_notes_heldout, seed 0) is scored with their own scorers.

  set -a && source .env && set +a && unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
  LLM_PROVIDER=bedrock python3 eval/run_issue_40_41.py --reps 3 --out /tmp/x.json
  python3 eval/run_issue_40_41.py --slice-reps 0     # only the issue cases
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import agents  # noqa: E402
import run_answer_notes  # noqa: E402
import run_answer_threshold as rat  # noqa: E402

CITE_RE = re.compile(r"\b(\d{1,2}) CFR (?:Part |§ ?)?(\d+)(?:\.(\d+[A-Za-z0-9]*(?:-\d+)?))?")


def invented(body, retrieved):
    ids = [str(i) for i in retrieved]
    bad = []
    for m in CITE_RE.finditer(body):
        title, part, sec = m.group(1), m.group(2), m.group(3)
        ok = any(
            i.startswith(f"{title} CFR {part}.") and (sec is None or i == f"{title} CFR {part}.{sec}") for i in ids
        )
        if not ok:
            bad.append(m.group(0))
    return bad


def score_issue(case, result):
    v = getattr(result, "verification", None) or {}
    retrieved = v.get("retrieved_citations") or v.get("citations", [])
    body = (result.answer or "").split("\n\nCitations:")[0]
    ok = all(any(re.search(p, body, re.I) for p in grp) for grp in case["must"])
    ok = ok and not any(re.search(p, body, re.I) for p in case["must_not"])
    bad = invented(body, retrieved)
    return ok and not bad, bool(bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--slice-reps", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ablate", default="", help="comma list: regime_note, relocate, contradiction, duration")
    a = ap.parse_args()
    ablate = set(filter(None, a.ablate.split(",")))
    if "regime_note" in ablate:
        import answer_hints
        answer_hints.regime_note = lambda q: ""
    if "relocate" in ablate:  # old layout: hints inline in the 'Detected intent' line, before the excerpts
        import bedrock_llm

        def old_layout(query, intent_description, evidence):
            block = "\n\n".join(f"{e['source_id']} \u2014 {e['title']}\n{e['text']}" for e in evidence)
            return (f"Compliance question: {query}\nDetected intent: {intent_description}\n\nRegulatory excerpts:\n{block}\n\n"
                    "Write a short, conversational answer (3-6 sentences) for a compliance analyst, as connected prose rather "
                    "than a list of citations, citing the specific regulatory sections used (as given above) naturally within "
                    "the sentences.")
        bedrock_llm.build_user_message = old_layout
    if "contradiction" in ablate:
        agents.contradiction_notes = lambda *x: []
    if "duration" in ablate:
        agents.unsupported_durations = lambda *x: set()
    cases = json.loads((HERE / "issue_40_41_cases.json").read_text())
    thr = json.loads((HERE / "answer_threshold_heldout.json").read_text())
    notes = json.loads((HERE / "answer_notes_heldout.json").read_text())
    rnd = random.Random(0)
    thr_s, notes_s = rnd.sample(thr, 20), rnd.sample(notes, 10)

    graph = agents.ComplianceAgentGraph()
    graph.retriever = rat.CachedRetriever(graph.retriever)
    graph.app = graph._build_graph()

    per_case, inv, answers = defaultdict(int), defaultdict(int), defaultdict(list)
    for _ in range(a.reps):
        for c in cases:
            r = graph.handle(c["query"])
            ok, bad = score_issue(c, r)
            per_case[c["id"]] += ok
            inv[c["id"]] += bad
            answers[c["id"]].append(r.answer)
    by_set = defaultdict(lambda: [0, 0])
    for c in cases:
        by_set[c["set"]][0] += per_case[c["id"]]
        by_set[c["set"]][1] += a.reps
        by_set[c["topic"]][0] += per_case[c["id"]]
        by_set[c["topic"]][1] += a.reps
    print("issue cases (correct/reps):", {c["id"]: per_case[c["id"]] for c in cases})
    print("invented-citation answers:", {k: v for k, v in inv.items() if v})
    print({k: f"{v[0]}/{v[1]}" for k, v in by_set.items()})

    slice_res = {}
    if a.slice_reps:
        t_ok = n_ok = 0
        slice_cases = defaultdict(int)
        for _ in range(a.slice_reps):
            for c in thr_s:
                q = c["query"] + (rat.SUFFIX if c["kind"] == "threshold" else "")
                ok = rat.score(c, graph.handle(q))["ok"]
                t_ok += ok
                slice_cases[f"thr{c['id']}"] += ok
            for c in notes_s:
                r = graph.handle(c["query"])
                v = getattr(r, "verification", None) or {}
                ok = run_answer_notes.score(c, r.answer, v.get("retrieved_citations") or v.get("citations", []))[0]
                n_ok += ok
                slice_cases[f"note{c['id']}"] += ok
        slice_res = {"threshold": f"{t_ok}/{len(thr_s) * a.slice_reps}", "notes": f"{n_ok}/{len(notes_s) * a.slice_reps}",
                     "per_case": dict(slice_cases)}
        print("regression slice:", {k: v for k, v in slice_res.items() if k != "per_case"})
        print("slice cases below full:", {k: v for k, v in slice_res["per_case"].items() if v < a.slice_reps})
    Path(a.out).write_text(json.dumps({"reps": a.reps, "per_case": per_case, "invented": inv,
                                       "by_set": {k: v for k, v in by_set.items()}, "slice": slice_res,
                                       "answers": answers}, indent=1))


if __name__ == "__main__":
    main()
