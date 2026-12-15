"""Issues #111/#113 schema redo: baseline (main regex, old planner prompt) vs schema (typed fields, new prompt) on the
SAME held-out queries (eval/issue_111_113_schema_sets.json), same model, same reps.

Billed part: `fetch` makes one planner call per (prompt, query, rep) and stores the RAW replies in --cache (resumable,
never re-asks a cached rep, hard cap --max-calls). Needs LLM_PROVIDER=anthropic (Haiku). Free part: `score` replays the
cached raw replies through the real plan_node with the guards toggled (no LLM).

  set -a && source .env && set +a && unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
  LLM_PROVIDER=anthropic python3 eval/run_schema_111_113.py fetch --reps 3 --max-calls 210
  python3 eval/run_schema_111_113.py score

Variants scored (all on cached raw replies):
  baseline        old prompt replies, RECORD_ACCESS_SCHEMA off, regex guard on, retention from keyword cues only (= main)
  prompt_only     new prompt replies, schema off, regex on, retention keywords only (isolates the prompt's own effect)
  schema+backstop new prompt replies, schema on, regex on (the shipped config)
  schema_only     new prompt replies, schema on, regex guard off, retention fact kind only (no keyword backstop)
"""
import call_timeout; call_timeout.install()  # noqa: E702  per-call wall-clock timeout (EVAL_CALL_TIMEOUT)
import argparse
import json
import subprocess
import sys
import tempfile
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
SETS = json.loads((HERE / "issue_111_113_schema_sets.json").read_text())
CACHE = HERE / "issue_111_113_schema_cache.json"


def queries():
    return [it["q"] for it in SETS["s111"]] + [it["q"] for it in SETS["s113"]]


def old_prompt(ref):
    code = subprocess.run(["git", "show", f"{ref}:src/orchestrator_prompts.py"], capture_output=True, text=True, cwd=ROOT, check=True).stdout
    tmp = Path(tempfile.mkdtemp(prefix="oldprompt_")) / "old_orchestrator_prompts.py"
    tmp.write_text(code)
    spec = importlib.util.spec_from_file_location("old_orchestrator_prompts", tmp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PLANNER_SYSTEM_PROMPT


def fetch(a):
    import os
    if os.environ.get("LLM_PROVIDER") != "anthropic":
        raise SystemExit("run with LLM_PROVIDER=anthropic (Haiku, billed)")
    from agent_common import default_llm
    from orchestrator_prompts import PLANNER_SYSTEM_PROMPT, build_planner_message
    prompts = {"old": old_prompt(a.base_ref), "new": PLANNER_SYSTEM_PROMPT}
    llm = default_llm()
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    calls = 0
    for variant, prompt in prompts.items():
        for q in queries():
            have = cache.setdefault(variant, {}).setdefault(q, [])
            while len(have) < a.reps:
                if calls >= a.max_calls:
                    CACHE.write_text(json.dumps(cache, indent=1))
                    raise SystemExit(f"max calls {a.max_calls} reached")
                calls += 1
                try:
                    have.append(llm.chat(prompt, build_planner_message(q, "", None)))
                except Exception as exc:  # recorded as an empty reply (falls back like production)
                    have.append("")
                    print("call failed:", type(exc).__name__)
            CACHE.write_text(json.dumps(cache, indent=1))
    print("planner calls made:", calls)


class Replay:
    model_id = "replay"

    def __init__(self, raw):
        self.raw = raw

    def chat(self, system, user):
        return self.raw


def score(a):
    import planner_agent as pa
    from subtask_schema import validated_fact_kind
    from threshold_facts import RETENTION_QUERY, bsa_extra_query
    cache = json.loads(CACHE.read_text())
    avail = set(pa.DEFAULT_AVAILABLE_AGENTS)

    def plan(q, raw, schema, regex):
        old = (pa.RECORD_ACCESS_SCHEMA, pa.SECURITY_RECORD_GUARD)
        pa.RECORD_ACCESS_SCHEMA, pa.SECURITY_RECORD_GUARD = schema, regex
        try:
            return pa.plan_node({"query": q, "trace": []}, llm=Replay(raw), available_agents=avail)["subtasks"]
        finally:
            pa.RECORD_ACCESS_SCHEMA, pa.SECURITY_RECORD_GUARD = old

    variants = {  # name -> (prompt key, schema on, regex guard on, keyword retention backstop on)
        "baseline": ("old", False, True, True),
        "prompt_only": ("new", False, True, True),
        "schema+backstop": ("new", True, True, True),
        "schema_only": ("new", True, False, False),
    }
    out = {}
    for name, (pk, schema, regex, kw) in variants.items():
        r111 = {"compliance": [0, 0], "not_compliance": [0, 0]}
        r113 = {"retention": [0, 0], "none": [0, 0]}
        misses = []
        for it in SETS["s111"]:
            for raw in cache[pk][it["q"]][: a.reps]:
                agents = {s["agent"] for s in plan(it["q"], raw, schema, regex)}
                ok = ("compliance" in agents) == (it["expected"] == "compliance")
                r111[it["expected"]][0] += ok
                r111[it["expected"]][1] += 1
                if not ok:
                    misses.append((it["q"], sorted(agents)))
        for it in SETS["s113"]:
            for raw in cache[pk][it["q"]][: a.reps]:
                subs = plan(it["q"], raw, schema, regex)
                comp = next((s for s in subs if s["agent"] == "compliance"), None)
                fired = False
                if comp:
                    fk = validated_fact_kind(comp, it["q"])
                    got = bsa_extra_query(comp["task"], None, fk)
                    if not kw and fk != "retention":
                        got = ""  # schema_only: no keyword backstop (the CTR deadline search is irrelevant here)
                    fired = got == RETENTION_QUERY
                ok = fired == (it["expected_tag"] == "retention")
                r113[it["expected_tag"]][0] += ok
                r113[it["expected_tag"]][1] += 1
                if not ok:
                    misses.append((it["q"], "retention search " + ("ran" if fired else "did not run")))
        out[name] = (r111, r113, misses)
    print(f"{'variant':<17} {'#111 compliance':>16} {'#111 web/other':>15} {'#113 retention':>15} {'#113 control':>13}")
    for name, (r111, r113, _) in out.items():
        f = lambda x: f"{x[0]}/{x[1]}"
        print(f"{name:<17} {f(r111['compliance']):>16} {f(r111['not_compliance']):>15} {f(r113['retention']):>15} {f(r113['none']):>13}")
    if a.verbose:
        for name, (_, _, misses) in out.items():
            print("\n" + name)
            for q, what in sorted(set((q, str(w)) for q, w in misses)):
                print("  miss:", q, what)
    (HERE / "issue_111_113_schema_results.json").write_text(json.dumps(
        {n: {"s111": r1, "s113": r3, "misses": [[q, str(w)] for q, w in m]} for n, (r1, r3, m) in out.items()}, indent=1))


def plans(a):
    """Write the cached NEW-prompt replies for the retrieval set as a plan file for `run_retrieval_113.py score`
    (same record shape as its `plan` phase; no LLM calls). One record per query per rep."""
    import planner_agent as pa
    cache = json.loads(CACHE.read_text())["new"]
    recs = []
    for name, items in SETS["retrieval_113"].items():
        for it in items:
            for raw in cache[it["q"]][: a.reps]:
                subs = pa.plan_node({"query": it["q"], "trace": []}, llm=Replay(raw), available_agents=set(pa.DEFAULT_AVAILABLE_AGENTS))["subtasks"]
                comp = next((x for x in subs if x["agent"] == "compliance"), None)
                recs.append({**it, "set": name, "agents": [x["agent"] for x in subs], "fallback": False, "subtask": comp, "n_subtasks": len(subs)})
    Path(a.out).write_text(json.dumps({"calls": 0, "records": recs}, indent=1))
    print("wrote", len(recs), "records to", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fetch")
    f.add_argument("--reps", type=int, default=3)
    f.add_argument("--max-calls", type=int, default=210)
    f.add_argument("--base-ref", default="main")
    s = sp.add_parser("score")
    s.add_argument("--reps", type=int, default=3)
    s.add_argument("--verbose", "-v", action="store_true")
    pl = sp.add_parser("plans")
    pl.add_argument("--reps", type=int, default=3)
    pl.add_argument("--out", required=True)
    a = ap.parse_args()
    {"fetch": fetch, "score": score, "plans": plans}[a.cmd](a)
