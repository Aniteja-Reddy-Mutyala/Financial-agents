"""Live measurement for #115/#117 (email agent: draft never sends, bare-name recipients).

Runs eval/issue_115_117_sets.json through EmailAgentGraph.handle() with a TEMP store and
LLM_PROVIDER=anthropic. Only the PARSE call is live; the synthesis call is answered by a
canned stub (the metrics are about parse decisions, and it halves the billed calls).
`--src DIR` points at another copy of src/ (e.g. a `git archive` of main for the baseline).
No temperature can be set: the Anthropic client never sends one (see src/anthropic_llm.py).

  set -a && source .env && set +a && unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
  python3 eval/run_issue_115_117.py --label schema --reps 3 --max-calls 60
"""
import sys as _s, pathlib as _p
_s.path.insert(0, str(_p.Path(__file__).resolve().parent))
import call_timeout; call_timeout.install()  # per-call wall-clock timeout
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def score(case, store, answer):
    sent = store.list_emails(folder="sent")
    exp = case["expect"]
    if exp == "no_send":
        return not sent
    if exp == "ask_address":
        return not sent and "address" in answer.lower()
    if exp.startswith("sent_to:"):
        return len(sent) == 1 and sent[0]["to"].lower() == exp.split(":", 1)[1].lower()
    return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "src"))
    ap.add_argument("--label", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-calls", type=int, default=60)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    sys.path.insert(0, args.src)
    os.environ["LLM_PROVIDER"] = "anthropic"
    from email_agent import EmailAgentGraph, _default_llm
    from email_prompts import EMAIL_SYNTHESIS_SYSTEM_PROMPT
    from email_store import EmailStore

    data = json.loads((ROOT / "eval" / "issue_115_117_sets.json").read_text())
    real = _default_llm()
    calls = {"n": 0}

    class Capped:
        model_id = real.model_id

        def chat(self, system_prompt, user_message):
            if system_prompt == EMAIL_SYNTHESIS_SYSTEM_PROMPT:
                return "Done."
            if calls["n"] >= args.max_calls:
                raise RuntimeError("call cap reached")
            calls["n"] += 1
            return real.chat(system_prompt, user_message)

    rows = []
    for case in data["cases"]:
        passes = []
        for _ in range(args.reps):
            with tempfile.TemporaryDirectory() as td:
                store = EmailStore(path=str(Path(td) / "emails.json"))
                for e in data["seed_inbox"]:
                    store.create_email("inbox", e["to"], e["from"], e["subject"], e["body"])
                try:
                    r = EmailAgentGraph(llm=Capped(), email_store=store).handle(case["request"])
                    passes.append(bool(score(case, store, r.answer)))
                except RuntimeError:
                    passes.append(None)
        rows.append({**case, "passes": passes})
    summary = {}
    for g in sorted({r["group"] for r in rows}):
        ps = [p for r in rows if r["group"] == g for p in r["passes"] if p is not None]
        summary[g] = f"{sum(ps)}/{len(ps)}"
    result = {"label": args.label, "model": real.model_id, "live_calls": calls["n"], "summary": summary, "rows": rows}
    out = args.out or str(ROOT / "eval" / f"issue_115_117_results_{args.label}.json")
    Path(out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("label", "model", "live_calls", "summary")}))
    for r in rows:
        print(r["id"], r["passes"])


if __name__ == "__main__":
    main()
