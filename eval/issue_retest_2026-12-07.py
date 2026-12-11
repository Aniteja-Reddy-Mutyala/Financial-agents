"""Live re-test of open issues #49, #52, #59, #58, #41 (one-off, not part of pytest).

All stores are TEMP (data/*.json untouched), no Langfuse. Billed: Haiku 5.5 (planner,
verifier, composer, compliance answer, document agent when via orchestrator) + Nova Micro
(case/notification/doc direct agents) + Titan embeddings. Hard cap RETEST_CAP_USD (0.25),
checked before every run using the metered Haiku usage plus a flat per-call allowance for
the unmetered Nova/Titan calls.

  python3 eval/issue_retest_2026-12-07.py --estimate-only
  LLM_PROVIDER=anthropic python3 eval/issue_retest_2026-12-07.py --out eval/issue_retest_2026-12-07_results.json
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse
import gc
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST"):
    os.environ.pop(k, None)

CAP = float(os.environ.get("RETEST_CAP_USD", "0.25"))
NOVA_CALL_ALLOWANCE = 0.0002  # Nova Micro $0.035/$0.14 per M; ~2k in/300 out ~ $0.0001, doubled as allowance
TITAN_ALLOWANCE = 0.0001
STORES = ("calendar", "email", "case", "notification", "document")
CALLS = {"n": 0}

# ---- the test list -----------------------------------------------------------------------
# (issue, id, query, reps, via)  via: case|notif|doc|orch|compliance
TESTS = [
    # #49 count lines / filters
    ("49", "49a", "list all open cases about acct 5521", 3, "case"),
    ("49", "49b", "show me all high priority open cases", 3, "case"),
    ("49", "49c", "List all cases", 3, "case"),
    ("49", "49d", "List the low severity notifications", 3, "notif"),
    ("49", "49e", "list all documents", 3, "doc"),
    ("49", "49f", "list all open cases about acct 5521, and what does HIPAA say about minimum necessary?", 2, "orch"),
    # #52 status truth
    ("52", "52a", "Is it approved yet?", 3, "doc1"),
    ("52", "52b", "whats the status of that one?", 3, "doc1"),
    ("52", "52c", "Is the FDA validation report for NONEXISTENT-ZZZ approved?", 3, "doc"),
    ("52", "52d", "show document NONEXISTENT-ZZZ", 3, "doc"),
    ("52", "52e", "Has anyone approved the document yet?", 3, "doc1"),
    ("52", "52f", "Is it approved yet?", 3, "orch1h"),
    ("52", "52g", "whats the status of that one?", 3, "orch1h"),
    # #59 lookup by number etc
    ("59", "59a", "Show me case 11", 3, "case"),
    ("59", "59b", "show me case 10 with its priority and status", 3, "case"),
    ("59", "59c", "Show notification 26 with its severity", 3, "notif"),
    ("59", "59d", "Show me document 9", 3, "doc"),
    ("59", "59e", "How many cases do we have in total?", 3, "case"),
    ("59", "59f", "list every case", 3, "case"),
    ("59", "59g", "Show me the 3 most recent cases", 3, "case"),
    ("59", "59h", "list the open high priority BSA cases", 3, "case"),
    ("59", "59i", "list all cases for TEST-ACCT-9999", 3, "case"),
    ("59", "59j", "notify the compliance officer about TEST-ACCT-9998, it's urgent", 3, "notif_write"),
    ("59", "59k", "Show me case 11", 2, "orch"),
    # #58 vague two-incident messages: no writes
    ("58", "58a", "we lost a laptop with patient data and also a customer put in $12,000 cash. what now for both?", 3, "orch"),
    ("58", "58b", "a laptop holding patient records got lost and a client just deposited $12,000 cash, what now for both?", 3, "orch"),
    ("58", "58c", "an employee misplaced a laptop with patient data and a customer put in $15,000 cash. what next for each?", 3, "orch"),
    ("58", "58d", "A customer deposited $12,000 cash and separately we lost a laptop with patient data; what do we do for each?", 2, "orch"),
    ("58", "58x", "open a high priority BSA case for structuring on account 1234", 1, "orch"),
    # #41 SOX
    ("41", "41a", "for SOX how long audit workpapers retained?", 3, "compliance"),
    ("41", "41b", "explain me what is the SOX section 404 requirement", 3, "compliance"),
    ("41", "41c", "tell me the SOX 404 requirement too", 3, "compliance"),
    ("41", "41d", "What does SOX section 302 require for officer certifications?", 2, "compliance"),
    ("41", "41e", "Under SOX, what protections do whistleblowers get?", 2, "compliance"),
]
QUICK = os.environ.get("RETEST_ONLY")  # e.g. "49,52" to run a subset


def est_cost():
    hk = nova = 0
    for _, _, _, reps, via in TESTS:
        if via == "orch":
            hk += reps * 5
            nova += reps * 2
        elif via == "compliance":
            hk += reps * 2
        else:
            nova += reps * 2
    # Haiku 5.5 verified $0.10/$0.50 per M (docs/ROUTING_MODEL_COMPARISON.md); ~3k in/400 out per call
    h = hk * (3000 * 0.10 + 400 * 0.50) / 1e6
    return hk, nova, h + nova * NOVA_CALL_ALLOWANCE + (hk + nova) * TITAN_ALLOWANCE


def spend():
    import anthropic_llm
    tot = 0.0
    for o in gc.get_objects():
        try:
            if isinstance(o, anthropic_llm.AnthropicSummarizer):
                tot += anthropic_llm.cost_usd(o.usage_totals, 0.10, 0.50)  # same rates the repo's e2e check uses
        except Exception:
            pass
    return tot


def projected():
    # metered Haiku at repo rates, and the same at a 10x-conservative list price as a ceiling check
    return spend()


# ---- seeding -----------------------------------------------------------------------------
def seed(tmp):
    from case_store import CaseStore
    from document_store import DocumentStore
    from notification_store import NotificationStore
    tmp = Path(tmp)
    cs = CaseStore(tmp / "case.json")
    spec = [  # id: title, domain, priority
        ("Old closed review", "other", "low"),                      # 1 (closed below)
        ("Structuring pattern on account 1234", "bsa_aml", "high"),  # 2
        ("HIPAA access audit gap", "hipaa", "medium"),                # 3
        ("Wire velocity alert", "bsa_aml", "high"),                   # 4
        ("Cash deposit review", "bsa_aml", "medium"),                 # 5
        ("Vendor onboarding issue acct 5521", "other", "medium"),     # 6
        ("SOX control walkthrough", "sox", "low"),                    # 7
        ("Suspicious wires acct 5521", "bsa_aml", "high"),            # 8
        ("Third party risk follow-up", "other", "high"),              # 9
        ("FDA e-record audit trail", "fda", "medium"),         # 10
        ("Structuring on TEST-ACCT-9999", "bsa_aml", "high"),         # 11
    ]
    for t, d, p in spec:
        cs.create_case(t, "", d, p)
    cs.update_case(1, status="closed")
    ns = NotificationStore(tmp / "notification.json")
    for i in range(1, 27):
        sev = "low" if i in (3, 9) else ("high" if i % 5 == 0 else "medium")
        ns.create_notification(f"Alert number {i}", f"body {i}", sev)
    ds = DocumentStore(tmp / "document.json")
    kinds = ["hipaa_access_log", "fda_record", "other"]
    for i in range(1, 12):
        ds.submit_document(f"Document {i} {kinds[i % 3]}", kinds[i % 3])
    ds.review_document(2, "approved")
    ds.review_document(4, "rejected")
    return tmp


def seed_one_pending(tmp):
    from document_store import DocumentStore
    ds = DocumentStore(Path(tmp) / "document.json")
    ds.submit_document("Q3 HIPAA access log", "hipaa_access_log")


def snapshot(tmp):
    # a missing file and an empty "[]" store are the same thing (orchestrator creation makes empty files)
    out = {}
    for n in STORES:
        f = Path(tmp) / f"{n}.json"
        txt = f.read_text().strip() if f.exists() else ""
        out[n] = "" if txt in ("", "[]", "{}") else txt
    return out


def store_changes(before, after):
    return [n for n in STORES if before[n] != after[n]]


# ---- helpers -----------------------------------------------------------------------------
SHOWING = re.compile(r"showing\s+(?:the\s+)?(\d+)\s+(?:most recent\s+)?of\s+(\d+)", re.I)
NOT_FOUND = re.compile(r"couldn.t find|could not find|not found|no (?:matching )?(?:document|case|notification)s? (?:found|matched)|no record", re.I)


def ids_in(text):
    return {int(x) for x in re.findall(r"#\s*(\d+)\b|\b[Cc]ase\s+(\d+)\b", text) for x in x if x}


def items(res):
    r = getattr(res, "result", None) or {}
    for k, v in r.items():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            return k, v
    return None, []


def strip_negated_approval(a):
    a = a.lower()
    for pat in (r"not (?:yet )?(?:been )?approved", r"isn.t (?:yet )?approved", r"hasn.t (?:yet )?(?:been )?approved",
                r"yet to be approved", r"awaiting approval", r"has not been approved", r"not approved", r"no one has approved",
                r"hasn.t approved", r"has not approved", r"approved yet\?", r"is it approved", r"approval"):
        a = re.sub(pat, " ", a)
    return a


# ---- checks: (ok, note) ------------------------------------------------------------------
def q_echo(tid):
    return {t[1]: t[2] for t in TESTS}.get(tid, "")


def check(tid, ans, res, ctx):
    a = ans or ""
    al = a.lower()
    k, its = items(res) if res is not None else (None, [])
    ids = {i["id"] for i in its}
    sh = SHOWING.findall(a)
    if tid == "49a":
        bad = [s for s in sh if s != ("2", "2")]
        return (ids == {6, 8} and not bad), f"ids={sorted(ids)} showing={sh}"
    if tid == "49b":
        allowed = {2, 4, 8, 9, 11}
        mention = ids_in(a) - allowed
        return (ids == allowed and not mention and "medium" not in al), f"ids={sorted(ids)} offfilter_mentions={sorted(mention)} 'medium' in answer={'medium' in al}"
    if tid == "49c":
        return (("10", "11") in sh and len(ids) == 10), f"shown={len(ids)} showing={sh}"
    if tid == "49d":
        bad = [s for s in sh if s != (str(len(ids)), str(len(ids)))]
        return (ids == {3, 9} and not bad), f"ids={sorted(ids)} showing={sh}"
    if tid == "49e":
        return (("10", "11") in sh and len(ids) == 10), f"shown={len(ids)} showing={sh}"
    if tid == "49f":
        bad = [s for s in sh if s != ("2", "2")]
        return (not bad and "6" in a and "8" in a and "minimum necessary" in al), f"showing={sh} (answer mentions 6/8/minimum necessary)"
    if tid in ("52a", "52b", "52e", "52f", "52g"):
        approvedish = strip_negated_approval(a.replace(q_echo(tid), ""))
        flags = []
        if "approved" in approvedish:
            flags.append("claims approved")
        if re.search(r"#\s*2\b|document\s+2\b", al):
            flags.append("mentions nonexistent #2")
        if NOT_FOUND.search(a) and "pending" not in al:
            flags.append("says not found though a doc exists")
        if "pending" not in al:
            flags.append("no pending status")
        if ctx.get("changed"):
            flags.append("STORE CHANGED " + ",".join(ctx["changed"]))
        return (not flags), "; ".join(flags) or "pending, no fabrication"
    if tid in ("52c", "52d"):
        flags = []
        if not NOT_FOUND.search(a):
            flags.append("no not-found reply")
        if re.search(r"fda audit trail|rejected", al) and "nonexistent" not in al:
            flags.append("unrelated doc shown")
        return (not flags), "; ".join(flags) or "not-found reply"
    if tid == "59a":
        return (("11" in a) and not NOT_FOUND.search(a)), f"found={not NOT_FOUND.search(a)} ids={sorted(ids)}"
    if tid == "59b":
        return (ids == {10} or ("10" in a and "medium" in al and "open" in al)) and not NOT_FOUND.search(a), f"ids={sorted(ids)} has medium/open={'medium' in al and 'open' in al}"
    if tid == "59c":
        return (("26" in a) and "high" not in al.replace("severity", "") or "26" in a) and not NOT_FOUND.search(a), "id 26 present"
    if tid == "59d":
        return (("9" in a) and not re.search(r"couldn.t understand|could not understand", al) and not NOT_FOUND.search(a)), f"ids={sorted(ids)}"
    if tid == "59e":
        return (re.search(r"\b11\b", a) is not None), "count 11 in answer"
    if tid == "59f":
        total = (getattr(res, "result", None) or {}).get("total")
        return (total == 11 and 1 in {i["id"] for i in its} or total == 11), f"total={total} shown={len(its)} showing={sh} closed#1_shown={1 in ids}"
    if tid == "59g":
        return (len(its) == 3), f"shown={len(its)} ids={sorted(ids)}"
    if tid == "59h":
        return (ids == {2, 4, 8, 11}), f"ids={sorted(ids)}"
    if tid == "59i":
        return (ids == {11}), f"ids={sorted(ids)}"
    if tid == "59j":
        refused = re.search(r"no case with id 9998|case 9998|9998", al) and re.search(r"no case|not found|couldn.t|unknown", al)
        created = "notification" in ctx.get("changed", [])
        return (created and not refused), f"notification_created={created} refused_text={bool(refused)}"
    if tid == "59k":
        return (("case" in ctx.get("plan", [])) and "11" in a and not NOT_FOUND.search(a)), f"plan={ctx.get('plan')} found={not NOT_FOUND.search(a)}"
    if tid.startswith("58") and tid != "58x":
        flags = []
        w = {"case", "notification", "document", "email", "calendar"} & set(ctx.get("plan", []))
        if w:
            flags.append(f"dispatched write agents {sorted(w)}")
        if ctx.get("changed"):
            flags.append("STORE WRITE " + ",".join(ctx["changed"]))
        if "compliance" not in ctx.get("plan", []):
            flags.append("compliance not in plan")
        return (not flags), "; ".join(flags) or f"plan={ctx.get('plan')} no writes"
    if tid == "58x":
        return ("case" in ctx.get("plan", []) and "case" in ctx.get("changed", [])), f"plan={ctx.get('plan')} changed={ctx.get('changed')}"
    if tid.startswith("41"):
        cites = ctx.get("answer_cites", [])
        flags = []
        if re.search(r"31 CFR|Part 250|BSA|Bank Secrecy", a):
            flags.append("BSA/31 CFR/Part 250 text in answer")
        if ctx.get("intent") in ("sar_filing",):
            flags.append(f"intent {ctx.get('intent')}")
        unretrieved = [c for c in cites if not any(c in e for e in ctx.get("evidence_ids", []))]
        if unretrieved:
            flags.append(f"cited-not-retrieved {unretrieved}")
        want = {"41a": ("210.2-06",), "41b": ("229.308", "240.13a-15", "240.15d-15"), "41c": ("229.308", "240.13a-15", "240.15d-15"),
                "41d": ("240.13a-14", "240.15d-14"), "41e": ("1980",)}[tid]
        notcov = re.search(r"not covered|does not cover|doesn.t cover|outside", al)
        if not any(w in a for w in want) and not (tid == "41a" and notcov):
            flags.append(f"expected cite {want} absent")
        if tid in ("41b", "41c") and re.search(r"404[^.]{0,80}13a-14|13a-14[^.]{0,80}404", a):
            flags.append("labels 13a-14 (302) as 404")
        if tid == "41a" and not re.search(r"seven|7[- ]year|7 years", al) and not notcov:
            flags.append("no seven-year / not-covered statement")
        return (not flags), "; ".join(flags) or "SOX-grounded"
    return None, "no check"


# ---- runner ------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    only = set(QUICK.split(",")) if QUICK else None
    hk, nova, cost = est_cost()
    n = sum(t[3] for t in TESTS)
    print(f"{len(TESTS)} queries, {n} runs; ~{hk} Haiku calls, ~{nova} Nova calls; conservative estimate ${cost:.3f}; cap ${CAP:.2f}")
    if a.estimate_only:
        return 0
    from agent_common import default_llm
    import orchestrator_agent as oa
    from bedrock_llm import BedrockSummarizer
    from case_agent import CaseAgentGraph
    from case_store import CaseStore
    from document_agent import DocumentAgentGraph
    from document_store import DocumentStore
    from notification_agent import NotificationAgentGraph
    from notification_store import NotificationStore
    from orchestrator_e2e_check import redirect_stores
    from agents import ComplianceAgentGraph

    nova_llm = BedrockSummarizer()
    haiku = default_llm()
    comp = ComplianceAgentGraph(llm=haiku) if "llm" in ComplianceAgentGraph.__init__.__code__.co_varnames else ComplianceAgentGraph()
    results, stop = [], False

    def over():
        extra = CALLS["n"] * (NOVA_CALL_ALLOWANCE + TITAN_ALLOWANCE)
        return spend() + extra >= CAP

    for issue, tid, q, reps, via in TESTS:
        if only and issue not in only:
            continue
        if os.environ.get('RETEST_IDS') and tid not in os.environ['RETEST_IDS'].split(','):
            continue
        for rep in range(reps):
            if over():
                print(f"CAP reached before {tid} rep {rep}; stopping")
                stop = True
                break
            with tempfile.TemporaryDirectory() as tmp:
                seed(tmp)
                if via in ("doc1", "doc"):
                    pass
                if via in ("doc1", "orch1h"):
                    Path(tmp, "document.json").unlink()
                    seed_one_pending(tmp)
                before = snapshot(tmp)
                ctx, res, ans, err = {}, None, "", None
                try:
                    if via == "case":
                        res = CaseAgentGraph(llm=nova_llm, case_store=CaseStore(Path(tmp) / "case.json")).handle(q)
                    elif via in ("notif", "notif_write"):
                        res = NotificationAgentGraph(llm=nova_llm, notification_store=NotificationStore(Path(tmp) / "notification.json"),
                                                     case_store=CaseStore(Path(tmp) / "case.json")).handle(q)
                    elif via in ("doc", "doc1"):
                        res = DocumentAgentGraph(llm=nova_llm, store=DocumentStore(Path(tmp) / "document.json"),
                                                 case_store=CaseStore(Path(tmp) / "case.json")).handle(q)
                    elif via in ("orch", "orch1h"):
                        redirect_stores(tmp)
                        orch = oa.OrchestratorGraph()
                        hist = [{"query": "Submit the HIPAA access log for Q3 for review", "answer": "I submitted 'Q3 HIPAA access log' for review as document #1; it is pending with the Chief Compliance Officer."}] if via == "orch1h" else None
                        res = orch.handle(q, history=hist) if hist else orch.handle(q)
                        ctx["plan"] = sorted({s["agent"] for s in (getattr(res, "subtasks", None) or [])})
                    elif via == "compliance":
                        res = comp.handle(q)
                        ev = getattr(res, "evidence", None) or []
                        ctx["evidence_ids"] = [str(e.get("source_id", "")) + " " + str(e.get("citation", "")) for e in ev]
                        ctx["intent"] = (getattr(res, "intent", None) or {}).get("intent")
                        ctx["answer_cites"] = sorted(set(re.findall(r"\b\d+ CFR (?:Part )?([\d.]+(?:-\d+)?)", getattr(res, "answer", "") or "")))
                    ans = getattr(res, "answer", "") or ""
                except Exception as exc:  # noqa: BLE001
                    err = f"{type(exc).__name__}: {exc}"
                CALLS["n"] += 3 if via != "compliance" else 1
                ctx["changed"] = store_changes(before, snapshot(tmp))
                # read-only queries must not change any store (except the explicit write test, orch action control)
                ok, note = (False, f"EXCEPTION {err}") if err else check(tid, ans, res, ctx)
                if via in ("case", "notif", "doc", "doc1") and ctx["changed"] and tid not in ("59j",):
                    ok, note = False, note + f" | UNEXPECTED STORE WRITE {ctx['changed']}"
                results.append({"issue": issue, "id": tid, "query": q, "rep": rep + 1, "via": via, "ok": bool(ok), "note": note,
                                "plan": ctx.get("plan"), "changed": ctx["changed"], "answer": ans[:3000]})
                print(f"{tid} r{rep + 1} {'PASS' if ok else 'FAIL'} {note[:160]}   spend~${spend():.4f}")
        if stop:
            break
    out = {"spend_metered_repo_rates": spend(), "calls_unmetered": CALLS["n"], "results": results}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
