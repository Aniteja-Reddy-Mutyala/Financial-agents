"""Measures the #119 case-agent note behaviour on eval/issue_119_sets.json.

One run = one CaseAgentGraph.handle(request) against a fresh TEMP case store (never data/*.json),
scored in code from the store and the answer. The parse call is real; the synthesis call is a fixed
reply, so the note guarantee (store state + code-built answer lines) is what is measured and each
request costs one LLM call. A hard cap on real calls stops the run.

  python3 eval/run_issue_119.py --src /tmp/i119_base/src --label baseline --reps 3
  python3 eval/run_issue_119.py --src src --label schema --reps 3
Needs LLM_PROVIDER=anthropic + ANTHROPIC_API_KEY (billed Haiku); use --offline to dry-run with a stub.
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT)
import argparse
import json
import sys
import tempfile
from pathlib import Path

EVAL = Path(__file__).resolve().parent
SET_PATH = EVAL / "issue_119_sets.json"
CANNED = "Done."


class CappedLLM:
    """Real parse call; fixed synthesis reply. Counts real calls and refuses past the cap."""

    def __init__(self, real, cap):
        self.real, self.cap, self.calls = real, cap, 0
        self.model_id = getattr(real, "model_id", "stub")

    def chat(self, system_prompt, user_message):
        if "write a short, natural-language reply" in system_prompt.lower() or "Case tracker result:" in user_message:
            return CANNED
        if self.calls >= self.cap:
            raise RuntimeError("live call cap reached")
        self.calls += 1
        return self.real.chat(system_prompt, user_message)


def score(item, store, answer, before_ids):
    kind = item["kind"]
    cases = store.list_cases()
    new = [c for c in cases if c["id"] not in before_ids]
    low = answer.lower()
    kw = item.get("keywords", [])
    if kind in ("note", "missing", "nonote"):
        if len(new) != 1:
            return False, f"{len(new)} new cases"
        notes = [n["text"].lower() for n in new[0].get("notes", [])]
        if kind == "note":
            ok = len(notes) == 1 and all(k in notes[0] for k in kw) and "note saved" in low
        elif kind == "missing":
            ok = not notes and "no note was saved" in low
        else:
            ok = not notes and "note saved" not in low and "no note was saved" not in low
        return ok, f"notes={notes}"
    if kind == "lookup":
        return (not new) and all(k in low for k in kw), "answer lacks notes" if not all(k in low for k in kw) else ""
    if kind == "update":
        notes = [n["text"].lower() for n in store.get_case(1).get("notes", [])]
        return any(all(k in n for k in kw) for n in notes) and not new, f"notes={notes}"
    raise ValueError(kind)


def run(src, label, reps, cap, offline):
    sys.path.insert(0, str(Path(src).resolve()))
    from case_agent import CaseAgentGraph
    from case_store import CaseStore
    data = json.loads(SET_PATH.read_text())
    if offline:
        class _Stub:
            model_id = "stub"
            def chat(self, s, u):
                return json.dumps({"intent": "none"})
        real = _Stub()
    else:
        from agent_common import default_llm
        real = default_llm()
    llm = CappedLLM(real, cap)
    results = []
    for rep in range(reps):
        for item in data["items"]:
            with tempfile.TemporaryDirectory() as d:
                store = CaseStore(path=str(Path(d) / "cases.json"))
                seed = data["seed_case"]
                c = store.create_case(seed["title"], domain=seed["domain"], priority=seed["priority"])
                store.update_case(c["id"], note=seed["note"])
                before = {x["id"] for x in store.list_cases()}
                try:
                    answer = CaseAgentGraph(llm=llm, case_store=store).handle(item["request"]).answer
                    ok, detail = score(item, store, answer, before)
                except RuntimeError as exc:
                    ok, detail = False, f"ABORT {exc}"
                except Exception as exc:  # never-raise is part of the contract: record it
                    ok, detail = False, f"CRASH {type(exc).__name__}: {exc}"
                results.append({"label": label, "rep": rep, "id": item["id"], "kind": item["kind"], "ok": ok, "detail": detail})
    return results, llm.calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(EVAL.parent / "src"))
    ap.add_argument("--label", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cap", type=int, default=70)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(EVAL.parent / "src"))
    res, calls = run(a.src, a.label, a.reps, a.cap, a.offline)
    out = Path(a.out or EVAL / f"issue_119_results_{a.label}.json")
    out.write_text(json.dumps({"label": a.label, "live_calls": calls, "results": res}, indent=1))
    kinds = sorted({r["kind"] for r in res})
    print(f"{a.label}: live calls {calls}")
    for k in kinds:
        rs = [r for r in res if r["kind"] == k]
        print(f"  {k:8s} {sum(r['ok'] for r in rs)}/{len(rs)}")
    for r in res:
        if not r["ok"]:
            print("  FAIL", r["id"], r["rep"], r["detail"])


if __name__ == "__main__":
    main()
