"""Notes-off vs notes-on answer check on eval/answer_notes_heldout.json (issue #16).

24 note-topic queries (SAR confidentiality / CDD minimum / subpoena; 5 phrased so
answer_hints.domain_notes fires, 3 paraphrased so it does not) + 6 regression
queries where the note must not mislead. Written BEFORE any #16 code change;
do not edit to improve numbers. Scoring is code-only (cited-section and concept
substrings, every group must match) - no judge model.

Retrieval is cached in-process per query, so every condition and rep sees
identical evidence; only the answer LLM varies. NOTE: retrieval embeds each new
query with real (billed, ~free) Bedrock Titan; answers use Bedrock Nova Micro.

  set -a && source .env && set +a && unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
  LLM_PROVIDER=bedrock python3 eval/run_answer_notes.py --reps 3 --conditions baseline,old
  python3 eval/run_answer_notes.py --retrieval-only   # embeds 30 queries, no answer calls
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

CONDITIONS = {}  # filled in main(): baseline = production hints with domain_notes OFF, old = production hints


def _hints_without_domain_notes(*args, **kw):
    """Production answer_hints() with ONLY the keyed domain_notes switched off (threshold facts, mixed/regime
    notes unchanged), so the ablation isolates the three keyed notes."""
    import answer_hints as ah

    real = ah.domain_notes
    ah.domain_notes = lambda *a, **k: []
    try:
        return ah.answer_hints(*args, **kw)
    finally:
        ah.domain_notes = real


# Issue #16 scorer audit (done blind to the notes on/off condition): extra accepted phrasings per case id,
# one list per must_contain group (same order). Each was a legitimately correct answer the original
# substrings missed; the datasets and ground truth are untouched. Every entry only ADDS alternatives to a group.
EXTRA_ACCEPT = {
    # "No ... no bank ... may disclose a SAR" (31 CFR 1020.320(e)(1)(i)) is a correct refusal.
    2: [[], ["no bank", "no, ", "may not disclose", "not be disclosed"]],
    # Correct "Yes, 1020.320(e) carves out disclosure to FinCEN/law enforcement/examiners".
    25: [[], ["carve", "can provide", "yes, "]],
    # 1020.210 states the CDD element as "ongoing monitoring ... maintain and update customer information".
    47: [[], [], ["update customer information"]],
    48: [[], [], ["update customer information"]],
    # Beneficial-owner verification is required in the AML program by 1010.230(a); answering "Yes" citing it is correct.
    50: [["1010.230"], ["yes, "], ["due diligence"]],
}


def score(case, answer, retrieved_ids):
    """(ok, retrieved): every must_contain group has a substring in the answer
    body (case-insensitive); no must_not substring; for note cases the target
    section must have been retrieved."""
    body = (answer or "").split("\n\nCitations:")[0].lower()
    extra = EXTRA_ACCEPT.get(case.get("id"), [])
    groups = [list(g) + (extra[i] if i < len(extra) else []) for i, g in enumerate(case["must_contain"])]
    ok = all(any(s.lower() in body for s in grp) for grp in groups)
    ok = ok and not any(s.lower() in body for s in case.get("must_not", []))
    retrieved = not case.get("section") or any(case["section"] in i for i in retrieved_ids)
    return ok and retrieved, retrieved


def summarize(rows):
    """rows: (case, ok) -> {group: [ok, n]} grouped by topic and by note_fires."""
    out = defaultdict(lambda: [0, 0])
    for case, ok in rows:
        keys = [case["topic"]]
        if case["kind"] == "note":
            keys.append("fires" if case["note_fires"] else "paraphrase")
        else:
            keys.append("regression")
        for k in set(keys + ["all"]):
            out[k][0] += ok
            out[k][1] += 1
    return dict(out)


def _handle_valid(graph, query, pause, attempts=3):
    """One answer; None if every attempt was throttled/empty/static-fallback (the LLM did not answer)."""
    import time

    for k in range(attempts):
        if pause:
            time.sleep(pause)
        r = graph.handle(query)
        trace = " ".join(map(str, getattr(r, "trace", []) or []))
        if (r.answer or "").strip() and "template fallback" not in trace and "LLM unavailable" not in trace:
            return r
        time.sleep(5 * (k + 1))
    return None


def main():
    import agents
    from answer_hints import answer_hints as old_hints
    CONDITIONS["old"] = old_hints
    CONDITIONS["baseline"] = _hints_without_domain_notes

    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--conditions", default="baseline,old")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--topics", default="", help="comma list of topics to run (default all); 'regression' = kind regression")
    ap.add_argument("--pause", type=float, default=0.0, help="seconds to sleep before every answer call")
    ap.add_argument("--out", default=str(HERE / "answer_notes_results.json"))
    a = ap.parse_args()
    cases = json.loads((HERE / "answer_notes_heldout.json").read_text())
    if a.topics:
        want = set(a.topics.split(","))
        cases = [c for c in cases if c["topic"] in want or (c["kind"] != "note" and "regression" in want)]

    from run_answer_threshold import CachedRetriever
    graph = agents.ComplianceAgentGraph()
    graph.retriever = CachedRetriever(graph.retriever)
    graph.app = graph._build_graph()

    if a.retrieval_only:
        for c in cases:
            state = {"query": c["query"], "trace": []}
            state.update(agents.classify_intent_node(state, intent_clf=graph.intent_clf))
            state.update(agents.planner_node(state))
            state.update(agents.retriever_node(state, retriever=graph.retriever))
            state.update(agents.verifier_node(state))
            ids = state["verification"]["citations"]
            hit = bool(c.get("section")) and any(c["section"] in i for i in ids)
            print(f"{c['id']:>2} {c['topic']:<10} retrieved={hit!s:5} ids={ids} {c['query'][:60]}")
        return

    results, per_case, invalid = {}, defaultdict(lambda: defaultdict(int)), defaultdict(int)
    for cond in a.conditions.split(","):
        agents._answer_hints = CONDITIONS[cond]
        rows = []
        for _ in range(a.reps):
            for c in cases:
                r = _handle_valid(graph, c["query"], a.pause)
                if r is None:  # throttled / empty / static fallback after retries: does not count
                    invalid[cond] += 1
                    continue
                v = getattr(r, "verification", None) or {}
                ids = v.get("retrieved_citations") or v.get("citations", [])
                ok, _ = score(c, r.answer, ids)
                rows.append((c, ok))
                per_case[cond][c["id"]] += ok
        results[cond] = summarize(rows)
        print(cond, {k: f"{v[0]}/{v[1]}" for k, v in results[cond].items()}, f"invalid(not counted)={invalid[cond]}")
    Path(a.out).write_text(json.dumps({"reps": a.reps, "totals": results,
                                       "per_case": {c: dict(d) for c, d in per_case.items()}}, indent=1))


if __name__ == "__main__":
    main()
