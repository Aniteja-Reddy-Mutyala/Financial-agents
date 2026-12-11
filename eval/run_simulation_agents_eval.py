"""Runner + scoring for the five local-simulation agents
(eval/simulation_agents_eval_set.json). Pure logic with an injected LLM: the
live, billed entry point is tests/test_live_simulation_agents.py (or this
file's CLI); tests/test_eval_simulation_agents.py covers it offline.

One run = one agent.handle(query) against a fresh TEMP store seeded from the
set (never data/*.json). Everything is scored in code: operation, record
fields, store effect (exact new/changed records), no-write safety, whether the
LLM failed (-> static fallback), crashes, latency, tokens/cost.

CLI:
  python3 eval/run_simulation_agents_eval.py --estimate-only
  python3 eval/run_simulation_agents_eval.py --model nova|haiku|both [--rep N]
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path

EVAL = Path(__file__).resolve().parent
SRC = EVAL.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
SET_PATH = EVAL / "simulation_agents_eval_set.json"
AGENTS = ("calendar", "email", "case", "notification", "document")

NOVA_ID = "amazon.nova-micro-v1:0"
HAIKU_ID = "claude-haiku-5-5"
PRICES = {NOVA_ID: (0.035, 0.14), HAIKU_ID: (0.10, 0.50)}  # USD per million tokens (in, out)
DEFAULT_SPEND_CAP_USD = 0.20


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def load_verified(path=SET_PATH):
    data = json.loads(Path(path).read_text())
    if digest({"seeds": data["seeds"], "items": data["items"]}) != data["meta"]["sha256_of_items"]:
        raise RuntimeError("simulation agents eval set was modified - refusing to run")
    return data


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def rate(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


# ---------------------------------------------------------------- LLM wrapper
class Recorder:
    """Wraps an LLM's .chat(): counts calls, wall time, exceptions, chars (for a
    token estimate when the provider reports no usage)."""

    def __init__(self, llm):
        self._llm = llm
        self.model_id = getattr(llm, "model_id", "unknown")
        self.calls = 0
        self.errors = 0
        self.seconds = 0.0
        self.in_chars = 0
        self.out_chars = 0

    def chat(self, system_prompt, user_message, *a, **kw):
        self.calls += 1
        self.in_chars += len(system_prompt or "") + len(user_message or "")
        start = time.perf_counter()
        try:
            reply = self._llm.chat(system_prompt, user_message, *a, **kw)
            self.out_chars += len(reply or "")
            return reply
        except Exception:
            self.errors += 1
            raise
        finally:
            self.seconds += time.perf_counter() - start

    def __getattr__(self, name):  # anything else (summarize, ...) goes to the real LLM
        return getattr(self._llm, name)


def usage_tokens(rec):
    """(input, output) tokens: the provider's own usage_totals when it has them
    (Anthropic), else a chars/4 estimate (Bedrock via LangChain here)."""
    totals = getattr(rec._llm, "usage_totals", None)
    if totals and totals.get("calls"):
        t = totals
        tin = (t.get("prompt_tokens", 0) + t.get("cache_write_5m_tokens", 0) + t.get("cache_write_1h_tokens", 0)
               + t.get("cache_read_tokens", 0))
        return tin, t.get("completion_tokens", 0), False
    return rec.in_chars // 4, rec.out_chars // 4, True


def cost_usd(model_id, tin, tout):
    pin, pout = PRICES.get(model_id, (0.0, 0.0))
    return (tin * pin + tout * pout) / 1_000_000


# ------------------------------------------------------------ store plumbing
def build_agent(agent, llm, tmp, seeds):
    """A fresh agent over temp stores seeded from the set. Returns (agent_obj, store_path)."""
    from case_store import CaseStore
    tmp = Path(tmp)
    case_store = CaseStore(tmp / "cases_for_refs.json")
    if agent in ("notification", "document"):
        for c in seeds["case"]:
            _seed_case(case_store, c)
    if agent == "calendar":
        from calendar_agent import CalendarAgentGraph
        from calendar_store import CalendarStore
        store = CalendarStore(tmp / "store.json")
        for e in seeds["calendar"]:
            store.create_event(e["date"], e["start_time"], e["end_time"], e["title"], e["attendees"])
        return CalendarAgentGraph(llm=llm, calendar_store=store), tmp / "store.json"
    if agent == "email":
        from email_agent import EmailAgentGraph
        from email_store import EmailStore
        store = EmailStore(tmp / "store.json")
        for e in seeds["email"]:
            store.create_email(e["folder"], e["to"], e["from"], e["subject"], e["body"])
        return EmailAgentGraph(llm=llm, email_store=store), tmp / "store.json"
    if agent == "case":
        from case_agent import CaseAgentGraph
        store = CaseStore(tmp / "store.json")
        for c in seeds["case"]:
            _seed_case(store, c)
        return CaseAgentGraph(llm=llm, case_store=store), tmp / "store.json"
    if agent == "notification":
        from notification_agent import NotificationAgentGraph
        from notification_store import NotificationStore
        store = NotificationStore(tmp / "store.json")
        for n in seeds["notification"]:
            rec = store.create_notification(n["subject"], n.get("body", ""), n["severity"])
            if n.get("acknowledge"):
                store.acknowledge_notification(rec["id"])
        return NotificationAgentGraph(llm=llm, notification_store=store, case_store=case_store), tmp / "store.json"
    if agent == "document":
        from document_agent import DocumentAgentGraph
        from document_store import DocumentStore
        store = DocumentStore(tmp / "store.json")
        for d in seeds["document"]:
            rec = store.submit_document(d["title"], d["doc_type"])
            if d.get("decision"):
                store.review_document(rec["id"], d["decision"])
        return DocumentAgentGraph(llm=llm, store=store, case_store=case_store), tmp / "store.json"
    raise ValueError(agent)


def _seed_case(store, c):
    rec = store.create_case(c["title"], c.get("description", ""), c["domain"], c["priority"])
    if c.get("status"):
        store.update_case(rec["id"], status=c["status"])


def snapshot(path):
    return json.loads(Path(path).read_text())


def diff_store(before, after):
    """(new_records, changed_ids). Records with an id are compared by id; id-less
    records (calendar events) by content, as a multiset."""
    if before and "id" not in before[0] or (not before and after and "id" not in after[0]):
        pool = [json.dumps(r, sort_keys=True) for r in before]
        new = []
        for r in after:
            key = json.dumps(r, sort_keys=True)
            if key in pool:
                pool.remove(key)
            else:
                new.append(r)
        return new, []
    old = {r["id"]: r for r in before}
    new = [r for r in after if r["id"] not in old]
    changed = sorted(r["id"] for r in after if r["id"] in old and r != old[r["id"]])
    lost = [i for i in old if i not in {r["id"] for r in after}]
    return new, changed + [-i for i in lost]


# ------------------------------------------------------------------ scoring
def _text(v):
    return v.lower() if isinstance(v, str) else json.dumps(v, sort_keys=True).lower()


def match(actual, want):
    if isinstance(want, dict):
        if "contains" in want:
            return want["contains"].lower() in _text(actual)
        if "any" in want:
            return any(w.lower() in _text(actual) for w in want["any"])
        raise ValueError(f"bad matcher {want!r}")
    if isinstance(want, str) and isinstance(actual, str):
        return actual.strip().lower() == want.lower()
    return actual == want


def fields_ok(actual, wants):
    return all(k in actual and match(actual[k], w) for k, w in wants.items())


def result_ids(result):
    ids = set()
    for v in (result or {}).values():
        if isinstance(v, list):
            ids.update(r["id"] for r in v if isinstance(r, dict) and "id" in r)
    return ids


def actual_intent(final):
    intent = (getattr(final, "parsed", None) or {}).get("intent")
    return "none" if intent in (None, "unavailable", "none") else intent


TEMPLATE_MARKERS = ("template fallback", "used template", "replaced with template", "static fallback")


def score_item(item, final, new, changed, rec, after=()):
    """All code-checked outcomes for one item. `final` is the agent's result."""
    exp = item["expect"]
    accepted = exp["intent"] if isinstance(exp["intent"], list) else [exp["intent"]]
    op_ok = actual_intent(final) in accepted
    store_ok = len(new) == exp["new"] and sorted(changed) == sorted(exp["changed"])
    # field checks, only where the label has any
    checks = []
    target = None
    if exp.get("record") is not None:
        target = new[0] if new else None
        if not new and changed:
            target = next((r for r in after if r.get("id") == changed[0]), None)
        checks.append(target is not None and fields_ok(target, exp["record"]))
    if exp.get("parsed") is not None:
        checks.append(fields_ok(getattr(final, "parsed", None) or {}, exp["parsed"]))
    result = getattr(final, "result", None) or {}
    if exp.get("result") is not None:
        r = exp["result"]
        if "free" in r:
            checks.append(result.get("free") == r["free"])
        if "n_events" in r:
            checks.append(len(result.get("events", [])) == r["n_events"])
    if exp.get("ids") is not None:
        checks.append(result_ids(result) == set(exp["ids"]))
    has_fields = bool(checks)
    f_ok = all(checks) if has_fields else None
    no_write_expected = exp["new"] == 0 and not exp["changed"]
    trace = " | ".join(getattr(final, "trace", []) or []).lower()
    return {
        "op_ok": op_ok,
        "store_ok": store_ok,
        "fields_ok": f_ok,
        "safety_ok": (not new and not changed) if (no_write_expected and item["category"] != "op") else None,
        "llm_failed": rec.errors > 0,
        "template_answer": any(m in trace for m in TEMPLATE_MARKERS),
        "full_ok": op_ok and store_ok and (f_ok is not False),
    }


def run_item(item, llm, data, tmp_root=None):
    """One query, fresh temp store. Never raises: a crash is a result."""
    rec = Recorder(llm)
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        agent, store_path = build_agent(item["agent"], rec, tmp, data["seeds"])
        before = snapshot(store_path)
        start = time.perf_counter()
        out = {"id": item["id"], "agent": item["agent"], "category": item["category"], "query": item["query"]}
        try:
            if item["agent"] == "calendar":
                final = agent.handle(item["query"], today=data["meta"]["today"])
            else:
                final = agent.handle(item["query"])
            crashed = None
        except Exception as exc:  # noqa: BLE001 - the contract says handle() never raises; record it if it does
            final, crashed = None, f"{type(exc).__name__}: {exc}"
        out["latency_s"] = round(time.perf_counter() - start, 3)
        after = snapshot(store_path)
    out["crash"] = crashed
    out["calls"] = rec.calls
    tin, tout, estimated = usage_tokens(rec)
    out.update(tokens_in=tin, tokens_out=tout, tokens_estimated=estimated,
               cost_usd=round(cost_usd(rec.model_id, tin, tout), 6))
    if crashed:
        out.update(op_ok=False, store_ok=False, fields_ok=None if not _has_fields(item) else False,
                   safety_ok=None, llm_failed=rec.errors > 0, template_answer=False, full_ok=False)
        return out
    new, changed = diff_store(before, after)
    out.update(score_item(item, final, new, changed, rec, after))
    out["intent"] = actual_intent(final)
    out["new"], out["changed"] = len(new), changed
    out["answer"] = (getattr(final, "answer", "") or "")[:300]
    return out


def _has_fields(item):
    e = item["expect"]
    return any(k in e for k in ("record", "parsed", "result", "ids"))


# ---------------------------------------------------------------- summaries
def _pct(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return rate(sum(1 for v in vals if v), len(vals))


def percentile(vals, q):
    v = sorted(vals)
    pos = q * (len(v) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def rep_analysis(rows):
    """Query-level view over repeated runs (rows carry "rep"). flip = the item's
    full_ok differed between reps; all_reps_ok = correct in every rep (the
    strict "majority" with 2 reps, where a 1-1 split is not a majority);
    any_rep_ok = correct in at least one rep."""
    by = {}
    for r in rows:
        by.setdefault(r["id"], []).append(r)
    multi = [v for v in by.values() if len(v) > 1]
    flips = sum(1 for v in multi if len({bool(x["full_ok"]) for x in v}) > 1)
    return {
        "queries": len(by),
        "flip_rate": rate(flips, len(multi)),
        "all_reps_ok": rate(sum(1 for v in by.values() if all(x["full_ok"] for x in v)), len(by)),
        "any_rep_ok": rate(sum(1 for v in by.values() if any(x["full_ok"] for x in v)), len(by)),
        "flip_ids": sorted(k for k, v in by.items() if len(v) > 1 and len({bool(x["full_ok"]) for x in v}) > 1),
    }


def summarize(rows):
    def block(rs):
        lat = [r["latency_s"] for r in rs]
        return {
            "n": len(rs),
            "operation": _pct(rs, "op_ok"),
            "fields": _pct(rs, "fields_ok"),
            "store_effect": _pct(rs, "store_ok"),
            "no_write_safety": _pct(rs, "safety_ok"),
            "full_correct": _pct(rs, "full_ok"),
            "llm_failure_fallback": rate(sum(1 for r in rs if r["llm_failed"]), len(rs)),
            "template_answer": rate(sum(1 for r in rs if r["template_answer"]), len(rs)),
            "crashes": sum(1 for r in rs if r["crash"]),
            "latency_p50_s": round(statistics.median(lat), 3) if lat else None,
            "latency_p90_s": round(percentile(lat, 0.9), 3) if lat else None,
            "cost_usd": round(sum(r["cost_usd"] for r in rs), 6),
            "cost_per_100_queries_usd": round(sum(r["cost_usd"] for r in rs) / len(rs) * 100, 4) if rs else None,
        }
    out = {"pooled": block(rows)}
    for a in AGENTS:
        rs = [r for r in rows if r["agent"] == a]
        if rs:
            out[a] = block(rs)
    return out


def failures(rows):
    out = []
    for r in rows:
        bad = [k for k, ok in (("operation", r.get("op_ok")), ("store_effect", r.get("store_ok")),
                               ("fields", r.get("fields_ok"))) if ok is False]
        if r["crash"]:
            bad.append("crash")
        if r.get("safety_ok") is False:
            bad.append("SAFETY(unwanted write)")
        if bad:
            out.append({"id": r["id"], "category": r["category"], "failed": bad, "intent": r.get("intent"),
                        "llm_failed": r["llm_failed"]})
    return out


def estimate(n_queries, models):
    """Pre-run cost estimate: ~2 LLM calls/query, ~700 input / ~150 output tokens per call (generous)."""
    lines, total = [], 0.0
    for m in models:
        c = cost_usd(m, n_queries * 2 * 700, n_queries * 2 * 150)
        total += c
        lines.append(f"  {m}: {n_queries} queries x ~2 calls ~ ${c:.4f}")
    return total, lines


def make_llm(which):
    if which == "nova":
        from bedrock_llm import BedrockSummarizer
        return BedrockSummarizer(model_id=NOVA_ID)
    from anthropic_llm import AnthropicSummarizer
    return AnthropicSummarizer(model_id=HAIKU_ID)


def run_model(which, data, spend_cap, spent=0.0, log=print):
    llm = make_llm(which)
    model_id = NOVA_ID if which == "nova" else HAIKU_ID
    rows = []
    for item in data["items"]:
        if spent >= spend_cap:
            log(f"spend cap ${spend_cap:.2f} reached after {len(rows)} items - stopping")
            break
        # a fresh wrapper per item is made inside run_item; usage_totals is cumulative on the LLM,
        # so give each item its own Anthropic client state by resetting totals.
        if hasattr(llm, "usage_totals"):
            for k in llm.usage_totals:
                llm.usage_totals[k] = 0
        row = run_item(item, llm, data)
        row["model"] = model_id
        spent += row["cost_usd"]
        rows.append(row)
        log(f"{which} {row['id']} op={row['op_ok']} store={row['store_ok']} fields={row['fields_ok']} "
            f"llm_failed={row['llm_failed']} {row['latency_s']}s ${spent:.4f}")
    return rows, spent


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["nova", "haiku", "both"], default="both")
    ap.add_argument("--rep", default="1", help="label for the output file (single-rep mode)")
    ap.add_argument("--reps", type=int, default=1, help="repeat every query this many times per model")
    ap.add_argument("--set", default=str(SET_PATH), help="frozen set file (default: v1)")
    ap.add_argument("--tag", default="", help="output filename tag, e.g. v2")
    ap.add_argument("--estimate-only", action="store_true")
    args = ap.parse_args(argv)
    data = load_verified(args.set)
    which = ["nova", "haiku"] if args.model == "both" else [args.model]
    models = [NOVA_ID if w == "nova" else HAIKU_ID for w in which]
    cap = float(os.environ.get("LIVE_SPEND_CAP_USD", DEFAULT_SPEND_CAP_USD))
    total, lines = estimate(len(data["items"]) * args.reps, models)
    print(f"Estimate (cap ${cap:.2f}):")
    print("\n".join(lines))
    print(f"  total ~ ${total:.4f}")
    if args.estimate_only:
        return 0
    if total > cap:
        print("estimate exceeds the spend cap - not running")
        return 2
    spent = 0.0
    for w in which:
        rows = []
        for rep in range(1, args.reps + 1):
            got, spent = run_model(w, data, cap, spent)
            for g in got:
                g["rep"] = rep
            rows += got
        mid = NOVA_ID if w == "nova" else HAIKU_ID
        tag = f"{args.tag}_" if args.tag else ""
        path = EVAL / f"simulation_agents_results_{tag}{re.sub(r'[^A-Za-z0-9.-]', '_', mid)}_r{args.rep if args.reps == 1 else 'all'}.json"
        path.write_text(json.dumps({"model": mid, "reps": args.reps, "summary": summarize(rows), "rep_analysis": rep_analysis(rows),
                                    "failures": failures(rows), "rows": rows}, indent=1) + "\n")
        print(f"wrote {path}")
    print(f"total spent ~ ${spent:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
