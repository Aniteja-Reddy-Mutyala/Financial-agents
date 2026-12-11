"""Multi-transaction / structuring answer check (issue #24 follow-up).

10 held-out queries (eval/multi_txn_heldout.json, written BEFORE the code
change; do not edit to raise numbers). Scored in code, no judge LLM:
  S mentions structuring, A mentions aggregation/total, R mentions CTR /
  currency transaction report / 1010.311, P mentions SAR / suspicious,
  T states the correct computed total; `forbid` S must be absent.
Also flags cited sections absent from retrieved evidence (fabrication).
Usage (Bedrock Nova Micro, ~$0.01 for 3 reps):
  LLM_PROVIDER=bedrock python3 eval/run_multi_txn.py --reps 3 --out /tmp/mt.json
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import agents  # noqa: E402

PAT = {
    "S": re.compile(r"structur", re.I),
    "A": re.compile(r"aggregat|total|combined|single transaction|sum", re.I),
    "R": re.compile(r"\bCTR\b|currency transaction report|1010\.311", re.I),
    "P": re.compile(r"\bSAR\b|suspicious", re.I),
}


def has_total(text, total):
    if total is None:
        return True
    return f"{total:,.0f}" in text or f"{total:.0f}" in text


def score(case, answer, evidence_ids):
    body = answer.split("\n\nCitations:")[0]
    got = {}
    for k in case["expect"]:
        got[k] = has_total(body, case["total"]) if k == "T" else bool(PAT[k].search(body))
    forbidden = [k for k in case.get("forbid", []) if PAT[k].search(body)]
    cited = set(re.findall(r"31 CFR 10\d\d\.\d+", body))
    fabricated = sorted(c for c in cited if c not in evidence_ids)
    return got, forbidden, fabricated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="/tmp/multi_txn_results.json")
    a = ap.parse_args()
    cases = json.loads((HERE / "multi_txn_heldout.json").read_text())
    g = agents.ComplianceAgentGraph()
    tot = ok = nforb = nfab = 0
    rows = []
    for c in cases:
        for rep in range(a.reps):
            r = g.handle(c["query"])
            ids = {e["source_id"] for e in (getattr(r, "evidence", None) or [])}
            got, forb, fab = score(c, r.answer, ids)
            tot += len(got); ok += sum(got.values()); nforb += len(forb); nfab += len(fab)
            rows.append({"id": c["id"], "rep": rep, "evidence": sorted(ids), "got": got, "forbidden": forb, "fabricated": fab, "answer": r.answer})
    print(f"element hit rate {ok}/{tot} = {ok/tot:.1%}; forbidden hits {nforb}; fabricated cites {nfab}")
    per = {}
    for row in rows:
        per.setdefault(row["id"], []).append(sum(row["got"].values()) / len(row["got"]))
    print({k: round(sum(v) / len(v), 2) for k, v in per.items()})
    Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
