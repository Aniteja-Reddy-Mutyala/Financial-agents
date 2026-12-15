"""Live measurement for issue #120 (calendar availability windows / denial replies).

Runs eval/issue_120_sets.json through CalendarAgentGraph.handle() on a fresh
temp calendar per run. Point --src at a src/ directory to compare versions
(e.g. a `git archive` of the baseline commit) on identical inputs.

  set -a && source .env && set +a && unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
  LLM_PROVIDER=anthropic python3 eval/run_issue_120.py --src src --label schema --reps 3 --out /tmp/schema.json

Billed: 2 LLM calls per run (parse + reply). --estimate-only prints the count.
"""
import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT)

SETS = Path(__file__).with_name("issue_120_sets.json")


def _mentions(answer: str, ev: dict) -> bool:
    """Independent of the agent's own check: title, or the start time as 24h or 12h."""
    a = (answer or "").casefold()
    if ev["title"].casefold() in a:
        return True
    h, m = (int(x) for x in ev["start_time"].split(":"))
    h12 = h % 12 or 12
    forms = [ev["start_time"], f"{h12}:{m:02d}\\s*[ap]m" if m else f"{h12}(?::00)?\\s*[ap]m"]
    return any(re.search(r"(?<![\d:])" + f + r"(?!\d)", a) for f in forms)


def score(case: dict, events: list, r) -> dict:
    res = getattr(r, "result", None) or {}
    days = res.get("days") or ([res] if res else [])
    got_dates = [d.get("date") for d in days]
    found = [e for d in days for e in (d.get("busy_events") or d.get("events") or [])]
    titles = {e["title"] for e in found}
    want = set(case["busy"])
    expected_events = [e for e in events if e["title"] in want]
    out = {
        "parsed": getattr(r, "status", "") != "failed",
        "dates": got_dates == case["dates"],
        "window": (days[0].get("window") if days else None) == case["window"],
        "busy_listed": titles == want,
        "reply_mentions": all(_mentions(r.answer, e) for e in expected_events),
    }
    out["pass"] = all(out.values())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="src")
    ap.add_argument("--label", default="run")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out")
    ap.add_argument("--estimate-only", action="store_true")
    args = ap.parse_args()
    data = json.loads(SETS.read_text())
    n = len(data["cases"]) * args.reps
    print(f"{n} runs, about {2 * n} LLM calls")
    if args.estimate_only:
        return
    sys.path.insert(0, str(Path(args.src).resolve()))
    from calendar_agent import CalendarAgentGraph  # noqa: E402
    from calendar_store import CalendarStore  # noqa: E402

    results = []
    for case in data["cases"]:
        for rep in range(args.reps):
            with tempfile.TemporaryDirectory() as tmp:
                store = CalendarStore(Path(tmp) / "events.json")
                for e in data["events"]:
                    store.create_event(e["date"], e["start_time"], e["end_time"], e["title"], [])
                try:
                    r = CalendarAgentGraph(calendar_store=store).handle(case["request"], today=data["today"])
                    s = score(case, data["events"], r)
                    s["answer"] = r.answer[:400]
                except Exception as exc:  # never abort the whole run
                    s = {"pass": False, "error": repr(exc)[:200]}
            s.update(id=case["id"], rep=rep)
            results.append(s)
            print(args.label, case["id"], rep, "PASS" if s["pass"] else "FAIL", flush=True)
    by = {}
    for s in results:
        by.setdefault(s["id"], []).append(s["pass"])
    print("\n" + args.label)
    for k, v in by.items():
        print(f"  {k:22s} {sum(v)}/{len(v)}")
    print(f"  TOTAL {sum(s['pass'] for s in results)}/{len(results)}")
    if args.out:
        Path(args.out).write_text(json.dumps({"label": args.label, "results": results}, indent=1))


if __name__ == "__main__":
    main()
