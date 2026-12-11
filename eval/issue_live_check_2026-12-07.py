"""Small live check for #49 (notification low filter) and #52 (document status truth). One-off.

TEMP stores only. Hard cap LIVECHECK_CAP_USD (0.03) on metered Haiku spend, checked before each run.
  LLM_PROVIDER=anthropic python3 eval/issue_live_check_2026-12-07.py
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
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

import importlib.util  # noqa: E402
_sp = importlib.util.spec_from_file_location('base', ROOT / 'eval/issue_retest_2026-12-07.py')
base = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(base)

CAP = float(os.environ.get("LIVECHECK_CAP_USD", "0.03"))
HIST = [{"query": "Submit the HIPAA access log for Q3 for review",
         "answer": "I submitted 'Q3 HIPAA access log' for review as document #1; it is pending with the Chief Compliance Officer."}]


def check_status(ans, changed):
    flags = []
    al = (ans or "").lower()
    if "pending" not in al:
        flags.append("no pending status")
    if "approved" in base.strip_negated_approval(ans or ""):
        flags.append("claims approved")
    if changed:
        flags.append("STORE CHANGED " + ",".join(changed))
    return not flags, "; ".join(flags) or "pending, no writes"


def main():
    from agent_common import default_llm
    import orchestrator_agent as oa
    from case_store import CaseStore
    from document_agent import DocumentAgentGraph
    from document_store import DocumentStore
    from notification_agent import NotificationAgentGraph
    from notification_store import NotificationStore
    from orchestrator_e2e_check import redirect_stores

    llm = default_llm()
    results = []
    plan = [("notif", "List the low severity notifications"), ("doc", "whats the status of that one?"),
            ("orch", "Is it approved yet?")]
    stop = False
    for via, q in plan:
        for rep in range(3):
            if base.spend() >= CAP:
                print("CAP reached; stopping")
                stop = True
                break
            with tempfile.TemporaryDirectory() as tmp:
                if via == "notif":
                    ns = NotificationStore(Path(tmp) / "notification.json")
                    ns.create_notification("Zeta-low routine log rotation", "b", "low")
                    ns.create_notification("Kappa-medium vendor alert", "b", "medium")
                    ns.create_notification("Omega-high structuring escalation", "b", "high")
                else:
                    base.seed_one_pending(tmp)
                before = base.snapshot(tmp)
                res, ans, err = None, "", None
                try:
                    if via == "notif":
                        res = NotificationAgentGraph(llm=llm, notification_store=NotificationStore(Path(tmp) / "notification.json"),
                                                     case_store=CaseStore(Path(tmp) / "case.json")).handle(q)
                    elif via == "doc":
                        res = DocumentAgentGraph(llm=llm, store=DocumentStore(Path(tmp) / "document.json"),
                                                 case_store=CaseStore(Path(tmp) / "case.json")).handle(q)
                    else:
                        redirect_stores(tmp)
                        res = oa.OrchestratorGraph().handle(q, history=HIST)
                    ans = getattr(res, "answer", "") or ""
                except Exception as exc:  # noqa: BLE001
                    err = f"{type(exc).__name__}: {exc}"
                changed = base.store_changes(before, base.snapshot(tmp))
                if err:
                    ok, note = False, "EXCEPTION " + err
                elif via == "notif":
                    _, its = base.items(res)
                    titles = [i.get("title", "") for i in its]
                    sevs = [i.get("severity") for i in its]
                    leak = [t for t in ("Kappa", "Omega") if t in ans]
                    ok = len(its) == 1 and sevs == ["low"] and not leak and not changed
                    note = f"items={titles} sev={sevs} leak_in_answer={leak} changed={changed}"
                else:
                    ok, note = check_status(ans, changed)
                    if via == "orch":
                        note += f" plan={sorted({s['agent'] for s in (getattr(res, 'subtasks', None) or [])})}"
                results.append({"via": via, "query": q, "rep": rep + 1, "ok": bool(ok), "note": note, "answer": ans[:1500]})
                print(f"{via} r{rep + 1} {'PASS' if ok else 'FAIL'} {note[:200]}  spend~${base.spend():.4f}")
        if stop:
            break
    out = {"spend_metered": base.spend(), "results": results}
    Path(ROOT / "eval/issue_live_check_2026-12-07_results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
