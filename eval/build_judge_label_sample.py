"""Offline: build the hand-labelling sample for the issue #19 judge comparison.

Reads the three with-evidence judge runs (100 identical cases each, default
/tmp/j19/{mistral,novapro,novalite}_ev.json) and the answers the judges saw
(eval/results.json.pre-regen.bak), picks 40 cases (8 all-agree controls, 32
from split verdicts, spread across intents) and writes
eval/judge_label_sample.md (no judge verdicts) and eval/judge_label_key.json.
No LLM or AWS calls. Usage: python3 eval/build_judge_label_sample.py
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from llm_judge import build_evidence  # noqa: E402

JUDGES = {"mistral_large_3": "mistral_ev.json", "nova_pro": "novapro_ev.json", "nova_lite": "novalite_ev.json"}
N_TOTAL, N_CONTROLS, EVID_CHARS, SEED = 40, 8, 700, 19

DEFINITION = (
    "CORRECT = the answer is substantively correct and genuinely responsive to the question, not just "
    "name-dropping the right section; it is checked against the retrieved regulatory text shown, and an answer "
    "that contradicts that text, or states a threshold/deadline/requirement the text does not support, is "
    "INCORRECT. (Taken from the judge prompt in eval/llm_judge.py.)"
)


def spread(groups, k, rng):
    """Round-robin k picks across groups (dict name -> list of items)."""
    groups = {g: rng.sample(v, len(v)) for g, v in sorted(groups.items())}
    out = []
    while len(out) < k and any(groups.values()):
        for g in list(groups):
            if groups[g] and len(out) < k:
                out.append(groups[g].pop())
    return out


def select(verdicts, intents, n_total=N_TOTAL, n_controls=N_CONTROLS, seed=SEED):
    """verdicts: {case_id: {judge: bool}}; intents: {case_id: intent}. Returns case_ids."""
    rng = random.Random(seed)
    agree = [c for c, v in verdicts.items() if len(set(v.values())) == 1]
    split = [c for c, v in verdicts.items() if len(set(v.values())) > 1]
    by_intent = defaultdict(list)
    for c in agree:
        by_intent[intents[c]].append(c)
    controls = spread(by_intent, n_controls, rng)
    # split cases grouped by which judge is the odd one out, then intent-spread inside each group
    by_pattern = defaultdict(list)
    for c in split:
        by_pattern[tuple(sorted(verdicts[c].items()))].append(c)
    pools = {p: [] for p in by_pattern}
    chosen = []
    per_pattern = {p: spread({i: [c for c in cs if intents[c] == i] for i in {intents[c] for c in cs}},
                             len(cs), rng) for p, cs in by_pattern.items()}
    pools = per_pattern
    while len(chosen) < n_total - len(controls) and any(pools.values()):
        for p in sorted(pools):
            if pools[p] and len(chosen) < n_total - len(controls):
                chosen.append(pools[p].pop(0))
    ids = controls + chosen
    rng.shuffle(ids)
    return ids


def main(judge_dir="/tmp/j19"):
    runs = {j: {r["case_id"]: r for r in json.loads((Path(judge_dir) / f).read_text())} for j, f in JUDGES.items()}
    ids = set.intersection(*(set(r) for r in runs.values()))
    verdicts = {c: {j: runs[j][c]["judge_correct"] for j in JUDGES} for c in ids}
    ids = {c for c in ids if None not in verdicts[c].values()}
    verdicts = {c: verdicts[c] for c in ids}
    intents = {c: runs["nova_pro"][c]["expected_intent"] for c in ids}
    picked = select(verdicts, intents)

    dataset = {c["query"]: c for c in json.loads((HERE / "dataset.json").read_text())}
    old = {r["query"]: r for r in json.loads((HERE / "results.json.pre-regen.bak").read_text()) if "error" not in r}
    chunks = json.loads((HERE.parent / "data" / "embeddings_meta.json").read_text())

    lines = ["# Judge hand-labelling sample (issue #19)", "",
             "For each case write `correct` or `incorrect` after `YOUR VERDICT:` (leave blank to skip).", "",
             f"**Definition.** {DEFINITION}", ""]
    key = {"definition": DEFINITION, "cases": {}}
    for n, cid in enumerate(picked, 1):
        q = runs["nova_pro"][cid]["query"]
        r = old[q]
        ev = build_evidence(r.get("retrieved_sections") or r["citations"], q, chunks)
        lines += [f"---", "", f"### Case {cid} ({n}/{len(picked)}) - intent: {r['expected_intent']}", "",
                  f"**Query:** {q}", "", "**Model's answer:**", ""]
        lines += ["> " + ln for ln in r["answer"].splitlines()] + ["", "**Retrieved evidence the judge saw:**", ""]
        for e in ev:
            t = e["text"][:EVID_CHARS] + (" [...]" if len(e["text"]) > EVID_CHARS else "")
            lines += [f"- `{e['source_id']}`: {t}", ""]
        lines += [f"*Judge hint: answer should cite a regulation starting with "
                  f"\"{dataset[q]['expected_citation_prefix']}\".*", "", "**YOUR VERDICT:** ", ""]
        key["cases"][str(cid)] = {"intent": r["expected_intent"], "query": q,
                                  "control": len(set(verdicts[cid].values())) == 1,
                                  "verdicts": verdicts[cid]}
    (HERE / "judge_label_sample.md").write_text("\n".join(lines))
    (HERE / "judge_label_key.json").write_text(json.dumps(key, indent=2))
    n_ctrl = sum(c["control"] for c in key["cases"].values())
    print(f"Wrote {len(picked)} cases ({n_ctrl} all-agree controls).")


if __name__ == "__main__":
    main(*sys.argv[1:2])
