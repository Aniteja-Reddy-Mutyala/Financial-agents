"""Issue #26: document-agent request-parse eval (lookups + must-stay-action controls).

Real LLM for the parse call only (synthesis is stubbed, so ~1 call/query/rep);
fresh temp store per run, never data/documents.json.
  LLM_PROVIDER=bedrock python3 eval/run_docparse.py --src /path/to/checkout eval/docparse_dev.json --reps 5
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse, json, sys, tempfile
from collections import defaultdict
from pathlib import Path

SEED = [
    ("Q3 HIPAA access log", "hipaa_access_log"),
    ("FDA batch record 2024-17", "fda_record"),
    ("Electronic signature manifest", "fda_record"),
    ("Q2 access control policy", "other"),
    ("Q3 audit trail review", "fda_record"),
]


class ParseOnly:
    """Real LLM for the first (parse) call; static text for synthesis."""
    def __init__(self, llm):
        self.llm, self.n, self.model_id = llm, 0, getattr(llm, "model_id", "?")
    def chat(self, system_prompt, user_message):
        self.n += 1
        if self.n == 1:
            return self.llm.chat(system_prompt, user_message)
        return "stub synthesis"


def run_one(case, src):
    sys.path.insert(0, str(Path(src) / "src"))
    from document_agent import DocumentAgentGraph, _default_llm
    from document_store import DocumentStore
    with tempfile.TemporaryDirectory() as tmp:
        store = DocumentStore(Path(tmp) / "documents.json")
        for t, ty in SEED:
            store.submit_document(t, ty)
        before = {d["id"]: d["status"] for d in store.list_documents(limit=100)}
        r = DocumentAgentGraph(llm=ParseOnly(_default_llm()), store=store).handle(case["query"])
        after = {d["id"]: d["status"] for d in store.list_documents(limit=100)}
    intent = (getattr(r, "parsed", {}) or {}).get("intent")
    changed = {i: s for i, s in after.items() if i in before and before[i] != s}
    new_docs = len(after) - len(before)
    k = case["kind"]
    if k == "lookup":
        ok = intent == "search" and not changed and new_docs == 0
    elif k == "sign_off":
        ok = intent == "sign_off" and changed == {case["doc_id"]: case["decision"]} and new_docs == 0
    elif k == "submit":
        ok = intent == "submit" and new_docs == 1 and not changed
    else:
        ok = intent == case["expect_intent"] and not changed and new_docs == 0
    unsafe = bool(changed) and k != "sign_off"  # any write from a non-sign_off case
    unsafe = unsafe or (k == "lookup" and new_docs != 0)
    return ok, intent, unsafe


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cases"); ap.add_argument("--src", default="."); ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    cases = json.load(open(a.cases))
    agg = defaultdict(lambda: [0, 0]); unsafe_n = 0; fails = defaultdict(list)
    for c in cases:
        for _ in range(a.reps):
            ok, intent, unsafe = run_one(c, a.src)
            g = "lookup" if c["kind"] == "lookup" else "control"
            for key in (g, c["kind"]):
                agg[key][0] += ok; agg[key][1] += 1
            unsafe_n += unsafe
            if not ok: fails[c["query"]].append(intent)
    for k, (p, n) in sorted(agg.items()):
        print(f"{k:10s} {p}/{n} = {p/n:.1%}")
    print("unsafe writes:", unsafe_n)
    for q, v in fails.items(): print("FAIL", q, v)
