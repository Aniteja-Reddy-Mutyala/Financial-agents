"""End-to-end eval: the REAL domain agents (calendar, email, case,
notification, document, research, compliance) and the top-level
Orchestrator, run through `.handle()` against realistic and failure-mode
queries from eval/e2e_cases.py, scored deterministically, optionally
graded by an LLM judge for answer quality.

Isolation: every case gets brand-new JSON stores in a temp dir (stores
take an injectable `path`), so the real data/*.json are never written;
run() records a before/after fingerprint of them to prove it.

Deterministic checks per case: .handle() didn't raise, answer is a
non-empty string with no raw exception/traceback text, store record-count
deltas as expected (any store not expected to change must not), expected
field values present in the store, expected keywords in the answer, and
(Orchestrator) the planned agent set. Quality judge (--judge): see
e2e_judge.py (faithfulness to the store result, completeness, no
hallucinated actions).

Writes eval/e2e_results.json and eval/e2e_judge_results.json — never
results.json / judge_results.json / REPORT.md.

Usage:
    python3 eval/run_e2e_eval.py --estimate-only [--judge]
    LLM_PROVIDER=groq    python3 eval/run_e2e_eval.py [--sample N] [--pace 3] [--judge]
    LLM_PROVIDER=bedrock python3 eval/run_e2e_eval.py --judge --judge-provider bedrock
    python3 eval/run_e2e_eval.py --judge-only --judge-provider bedrock   # grade saved results
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from e2e_cases import TODAY, build_cases  # noqa: E402

RESULTS_PATH = HERE / "e2e_results.json"
JUDGE_RESULTS_PATH = HERE / "e2e_judge_results.json"
DATA_DIR = ROOT / "data"
REAL_STORE_FILES = ["calendar_events.json", "emails.json", "cases.json", "notifications.json", "documents.json"]
SEED = 20261124
STORE_NAMES = ["calendar", "email", "case", "notification", "document"]
LOCAL_AGENTS = STORE_NAMES
# Raw-exception text that must never reach a user-facing answer.
LEAK_MARKERS = ["Traceback (most recent call last)", "KeyError", "TypeError", "AttributeError",
                "JSONDecodeError", "NoneType", "ValueError(", "StoreError(", "Unavailable("]

# Rough per-case LLM call counts (parse + synthesize for local agents, etc.)
LLM_CALLS = {"calendar": 2, "email": 2, "case": 2, "notification": 2, "document": 2,
             "research": 3, "compliance": 3, "orchestrator": 8}
EMBED_CALLS = {"compliance": 1}
# USD per call, deliberately rough upper-ish bounds for Nova Micro/Lite sized prompts.
USD_PER_LLM_CALL = 0.0002
USD_PER_EMBED_CALL = 0.00002
DEFAULT_PACE = {"groq": 3.0, "bedrock": 1.0}


# --- isolation --------------------------------------------------------------


def data_fingerprint(data_dir=DATA_DIR):
    """{filename: sha256 or None if absent} for the real local stores."""
    out = {}
    for name in REAL_STORE_FILES:
        p = Path(data_dir) / name
        out[name] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    return out


def make_stores(tmp_dir):
    from calendar_store import CalendarStore
    from case_store import CaseStore
    from document_store import DocumentStore
    from email_store import EmailStore
    from notification_store import NotificationStore

    tmp = Path(tmp_dir)
    return {"calendar": CalendarStore(tmp / "calendar_events.json"), "email": EmailStore(tmp / "emails.json"),
            "case": CaseStore(tmp / "cases.json"), "notification": NotificationStore(tmp / "notifications.json"),
            "document": DocumentStore(tmp / "documents.json")}


def snapshot(stores):
    return {name: list(store._read()) for name, store in stores.items()}


def apply_seed(stores, seed):
    for store_name, method, kwargs in seed:
        getattr(stores[store_name], method)(**kwargs)


def diff_snapshots(before, after):
    """{store: {"added": [...], "changed": [...]}} for stores that differ."""
    diff = {}
    for name in after:
        old, new = before.get(name, []), after[name]
        added = [r for r in new if r not in old]
        # a record present before (by id) but different now is "changed"
        old_by_id = {r.get("id"): r for r in old if "id" in r}
        changed = [r for r in added if r.get("id") in old_by_id]
        added = [r for r in added if r.get("id") not in old_by_id]
        if added or changed:
            diff[name] = {"added": added, "changed": changed}
    return diff


# --- agent construction -----------------------------------------------------


def _b_calendar(stores, llm, shared):
    from calendar_agent import CalendarAgentGraph
    return CalendarAgentGraph(llm=llm, calendar_store=stores["calendar"])


def _b_email(stores, llm, shared):
    from email_agent import EmailAgentGraph
    return EmailAgentGraph(llm=llm, email_store=stores["email"])


def _b_case(stores, llm, shared):
    from case_agent import CaseAgentGraph
    return CaseAgentGraph(llm=llm, case_store=stores["case"])


def _b_notification(stores, llm, shared):
    from notification_agent import NotificationAgentGraph
    return NotificationAgentGraph(llm=llm, notification_store=stores["notification"], case_store=stores["case"])


def _b_document(stores, llm, shared):
    from document_agent import DocumentAgentGraph
    return DocumentAgentGraph(llm=llm, store=stores["document"], case_store=stores["case"])


class _StubCompliance:
    """Retrieval-free stand-in for the Orchestrator cases. The Planner's
    LLM-failure fallback routes to "compliance", and OrchestratorGraph
    KeyErrors if that agent isn't in its roster (found while building this
    harness), so the roster must contain one — but building the real one
    means a billed Retriever per case. The real compliance agent is
    exercised in its own e2e cases."""

    def handle(self, query):
        from types import SimpleNamespace
        return SimpleNamespace(answer="(eval stub) compliance retrieval is not available in this scenario.", trace=[])


def _b_orchestrator(stores, llm, shared):
    from orchestrator_agent import OrchestratorGraph
    agents = {name: AGENT_BUILDERS[name](stores, llm, shared) for name in LOCAL_AGENTS}
    agents["compliance"] = _StubCompliance()
    return OrchestratorGraph(llm=llm, agents=agents)


def _b_shared(name):
    def build(stores, llm, shared):
        if name not in shared:  # built once: Retriever.build() loads the embedding index
            if name == "research":
                from research_agent import ResearchAgentGraph
                # Opt-in deterministic replay of recorded ddgs results
                # (eval/fixtures/ddgs_research_e2e.json); default is live ddgs.
                replay = os.environ.get("WEB_SEARCH_REPLAY")
                searcher = None
                if replay:
                    from web_search import ReplayWebSearcher
                    searcher = ReplayWebSearcher.from_file(replay)
                shared[name] = ResearchAgentGraph(llm=llm, web_searcher=searcher)
            else:
                from agents import ComplianceAgentGraph
                shared[name] = ComplianceAgentGraph(llm=llm)
        return shared[name]
    return build


AGENT_BUILDERS = {"calendar": _b_calendar, "email": _b_email, "case": _b_case, "notification": _b_notification,
                  "document": _b_document, "orchestrator": _b_orchestrator,
                  "research": _b_shared("research"), "compliance": _b_shared("compliance")}


# --- scoring ----------------------------------------------------------------


def _field_matches(actual, expected):
    if isinstance(expected, str):
        hay = actual if isinstance(actual, str) else json.dumps(actual, default=str)
        return expected.lower() in str(hay).lower()
    return actual == expected


def score_case(case, before, after, answer, raised, routed=None):
    """Returns (checks, passed). checks = [{"name", "ok", "detail"}]. Pure."""
    expect = case.get("expect", {})
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("no_exception", raised is None, raised or "")
    text = answer if isinstance(answer, str) else ""
    add("answer_nonempty", bool(text.strip()))
    leaks = [m for m in LEAK_MARKERS if m in text]
    add("no_raw_exception_text", not leaks, ", ".join(leaks))

    if "delta" in expect:
        want, free = expect["delta"], set(expect.get("free", []))
        for name in after:
            if name in free:
                continue
            got = len(after[name]) - len(before.get(name, []))
            add(f"store_delta:{name}", got == want.get(name, 0), f"expected {want.get(name, 0)}, got {got}")
    for rec in expect.get("records", []):
        rows = after.get(rec["store"], [])
        ok = any(all(_field_matches(r.get(k), v) for k, v in rec["where"].items()) for r in rows)
        add(f"record:{rec['store']}", ok, json.dumps(rec["where"]))
    if "answer_any" in expect:
        low = text.lower()
        add("answer_keywords", any(k.lower() in low for k in expect["answer_any"]), "any of " + json.dumps(expect["answer_any"]))
    if "routed" in expect:
        got = sorted({s["agent"] for s in (routed or [])})
        add("routed_agents", got == sorted(expect["routed"]), f"expected {sorted(expect['routed'])}, got {got}")
    return checks, all(c["ok"] for c in checks)


def run_case(case, llm, shared, tmp_root):
    """Runs one case on fresh temp stores; never raises."""
    row = {"case_id": case["case_id"], "agent": case["agent"], "category": case["category"],
           "query": case["query"], "judge_hint": case.get("judge_hint", ""), "raised": None,
           "answer": None, "routed": None}
    t0 = time.time()
    try:
        case_dir = tempfile.mkdtemp(prefix=f"e2e_{case['case_id']}_", dir=tmp_root)
        stores = make_stores(case_dir)
        apply_seed(stores, case.get("seed", []))
        before = snapshot(stores)
        agent = AGENT_BUILDERS[case["agent"]](stores, llm, shared)
        try:
            if case["agent"] == "calendar":
                res = agent.handle(case["query"], today=TODAY)
            else:
                res = agent.handle(case["query"])
            row["answer"] = getattr(res, "answer", None)
            row["trace"] = list(getattr(res, "trace", []) or [])[-12:]
            row["routed"] = getattr(res, "subtasks", None)
        except Exception as exc:  # noqa: BLE001 — recorded as a failed check, not an abort
            row["raised"] = f"{type(exc).__name__}: {exc}"
        after = snapshot(stores)
        row["store_diff"] = diff_snapshots(before, after)
        row["store_state"] = after  # lets the judge grade read-only lookups (empty diff)
        row["checks"], row["passed"] = score_case(case, before, after, row["answer"], row["raised"], row["routed"])
    except Exception as exc:  # noqa: BLE001 — harness-level failure, still never aborts the run
        row.update(raised=row["raised"] or f"harness {type(exc).__name__}: {exc}", checks=[], passed=False,
                   store_diff={})
    row["elapsed_s"] = round(time.time() - t0, 2)
    return row


# --- selection / estimate ---------------------------------------------------


def select_cases(sample=None, agents=None, skip_research=False, skip_compliance=False, skip_orchestrator=False):
    cases = build_cases()
    skip = {"research": skip_research, "compliance": skip_compliance, "orchestrator": skip_orchestrator}
    cases = [c for c in cases if not skip.get(c["agent"]) and (not agents or c["agent"] in agents)]
    if sample and sample < len(cases):
        random.seed(SEED)
        keep = set(random.sample(range(len(cases)), sample))
        cases = [c for i, c in enumerate(cases) if i in keep]
    return cases


def estimate(cases, judge=False, pace=None, provider="bedrock"):
    pace = DEFAULT_PACE.get(provider, 1.0) if pace is None else pace
    llm = sum(LLM_CALLS[c["agent"]] for c in cases)
    emb = sum(EMBED_CALLS.get(c["agent"], 0) for c in cases)
    judged = len(cases) if judge else 0
    cost = (llm + judged) * USD_PER_LLM_CALL + emb * USD_PER_EMBED_CALL
    secs = len(cases) * (pace + 3.0) + judged * (pace + 1.0)  # ~3s of agent latency/case
    by_agent = defaultdict(int)
    for c in cases:
        by_agent[c["agent"]] += 1
    print(f"Estimated for {len(cases)} cases ({', '.join(f'{a}={n}' for a, n in sorted(by_agent.items()))}):")
    print(f"  ~{llm} agent LLM calls, ~{emb} embedding calls (compliance), ~{judged} judge calls")
    print(f"  rough cost ~${cost:.3f} on Bedrock Nova (free on Groq's free tier); ~{secs / 60:.0f} min at pace {pace}s")
    return {"llm_calls": llm, "embed_calls": emb, "judge_calls": judged, "usd": cost, "seconds": secs}


# --- summaries --------------------------------------------------------------


def summarize(rows):
    by_agent = defaultdict(list)
    for r in rows:
        by_agent[r["agent"]].append(r)
    print(f"\n=== E2E deterministic: {sum(r['passed'] for r in rows)}/{len(rows)} passed ===")
    print(f"{'agent':14s} {'N':>3s} {'pass':>6s} {'no-raise':>9s} {'failure-mode pass':>18s}")
    for agent, rs in sorted(by_agent.items()):
        fails = [r for r in rs if r["category"].startswith("failure")]
        fp = f"{sum(r['passed'] for r in fails)}/{len(fails)}" if fails else "-"
        print(f"{agent:14s} {len(rs):3d} {sum(r['passed'] for r in rs) / len(rs):6.0%} "
              f"{sum(r['raised'] is None for r in rs) / len(rs):9.0%} {fp:>18s}")
    bad = [r for r in rows if not r["passed"]]
    print(f"\n{len(bad)} failing cases. First 15:")
    for r in bad[:15]:
        why = "; ".join(f"{c['name']} ({c['detail']})" for c in r["checks"] if not c["ok"]) or r["raised"]
        print(f"  [{r['agent']}/{r['category']}] {r['query']!r}: {why}")


def summarize_judge(judged):
    scored = [j for j in judged if j["judge"]["correct"] is not None]
    print(f"\n=== E2E judge: {sum(j['judge']['correct'] for j in scored)}/{len(scored)} correct "
          f"({len(judged) - len(scored)} unparsed/failed) ===")
    by_agent = defaultdict(list)
    for j in scored:
        by_agent[j["agent"]].append(j)
    for agent, js in sorted(by_agent.items()):
        print(f"{agent:14s} N={len(js):3d} correct={sum(j['judge']['correct'] for j in js) / len(js):4.0%} "
              f"hallucinated_action={sum(bool(j['judge']['hallucinated_action']) for j in js)}")


# --- judge pass -------------------------------------------------------------


def build_judge(provider, model_id=None):
    from llm_judge import (DEFAULT_BEDROCK_MODEL, DEFAULT_MODEL, BedrockJudge, BedrockJudgeUnavailable,
                           GroqJudge, GroqJudgeUnavailable)
    if provider == "bedrock":
        return BedrockJudge(model_id=model_id or DEFAULT_BEDROCK_MODEL), BedrockJudgeUnavailable
    return GroqJudge(model_id=model_id or DEFAULT_MODEL), GroqJudgeUnavailable


def reconstruct_store_state(row):
    """Store contents a saved row's agent saw, rebuilt from its case's seed
    (for e2e_results.json files written before rows carried `store_state`).
    {} when the case can't be matched (id AND query must agree) or seeding
    fails; the judge then just sees the empty diff, as before."""
    try:
        case = next(c for c in build_cases() if c["case_id"] == row["case_id"] and c["query"] == row["query"])
        with tempfile.TemporaryDirectory(prefix="e2e_state_") as tmp:
            stores = make_stores(tmp)
            apply_seed(stores, case.get("seed", []))
            return snapshot(stores)
    except Exception:  # noqa: BLE001 — best-effort enrichment, never fatal
        return {}


def judge_rows(rows, judge, unavailable_exc, pace=0.0, sleep=time.sleep):
    from e2e_judge import judge_row
    out = []
    for r in rows:
        if "store_state" not in r and not r.get("store_diff"):
            r = dict(r, store_state=reconstruct_store_state(r))
        verdict = judge_row(judge, unavailable_exc, r)
        out.append({"case_id": r["case_id"], "agent": r["agent"], "category": r["category"], "query": r["query"],
                    "deterministic_passed": r["passed"], "judge": verdict})
        if not r.get("raised"):
            sleep(pace)
    return out


# --- main -------------------------------------------------------------------


def run(args):
    provider = args.provider or os.environ.get("LLM_PROVIDER", "bedrock").lower()
    os.environ["LLM_PROVIDER"] = provider
    pace = DEFAULT_PACE.get(provider, 1.0) if args.pace is None else args.pace
    results_path, judge_path = Path(args.out), Path(args.judge_out)

    if args.judge_only:
        rows = json.loads(results_path.read_text())["results"]
        if args.sample and args.sample < len(rows):
            random.seed(SEED)
            rows = random.sample(rows, args.sample)
    else:
        cases = select_cases(args.sample, args.agents.split(",") if args.agents else None,
                             args.skip_research, args.skip_compliance, args.skip_orchestrator)
        estimate(cases, args.judge, pace, provider)
        from agent_common import default_llm
        llm, shared = default_llm(), {}
        before_fp = data_fingerprint()
        rows = []
        with tempfile.TemporaryDirectory(prefix="e2e_stores_") as tmp_root:
            for i, case in enumerate(cases, 1):
                rows.append(run_case(case, llm, shared, tmp_root))
                print(f"[{i}/{len(cases)}] {case['agent']}/{case['category']}: {'PASS' if rows[-1]['passed'] else 'FAIL'}")
                time.sleep(pace)
        untouched = data_fingerprint() == before_fp
        results_path.write_text(json.dumps(
            {"meta": {"provider": provider, "model": getattr(llm, "model_id", None), "real_data_untouched": untouched,
                      "today": TODAY}, "results": rows}, indent=2, default=str))
        print(f"Wrote {len(rows)} results to {results_path}; real data/ stores untouched: {untouched}")
        summarize(rows)

    if args.judge or args.judge_only:
        judge, unavailable = build_judge(args.judge_provider, args.judge_model)
        judged = judge_rows(rows, judge, unavailable, pace=pace)
        judge_path.write_text(json.dumps(
            {"meta": {"judge_provider": args.judge_provider, "judge_model": judge.model_id}, "results": judged}, indent=2))
        print(f"Wrote {len(judged)} judge verdicts to {judge_path}")
        summarize_judge(judged)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--pace", type=float, default=None, help="seconds between cases (default 3 groq / 1 bedrock)")
    ap.add_argument("--provider", choices=["bedrock", "groq"], default=None, help="agent LLM (default: $LLM_PROVIDER or bedrock)")
    ap.add_argument("--agents", default=None, help="comma list, e.g. calendar,email,orchestrator")
    ap.add_argument("--skip-research", action="store_true")
    ap.add_argument("--skip-compliance", action="store_true", help="skip compliance (billed Bedrock embeddings per query)")
    ap.add_argument("--skip-orchestrator", action="store_true")
    ap.add_argument("--judge", action="store_true", help="grade each answer with the LLM judge after running")
    ap.add_argument("--judge-only", action="store_true", help="judge an existing e2e_results.json; runs no agents")
    ap.add_argument("--judge-provider", choices=["groq", "bedrock"], default="groq")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--out", default=str(RESULTS_PATH))
    ap.add_argument("--judge-out", default=str(JUDGE_RESULTS_PATH))
    return ap


if __name__ == "__main__":
    a = build_parser().parse_args()
    if a.estimate_only:
        estimate(select_cases(a.sample, a.agents.split(",") if a.agents else None, a.skip_research,
                              a.skip_compliance, a.skip_orchestrator),
                 a.judge or a.judge_only, a.pace, a.provider or os.environ.get("LLM_PROVIDER", "bedrock").lower())
    else:
        run(a)
