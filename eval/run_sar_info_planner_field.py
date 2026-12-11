"""Issue #25, live planner-only measurement of the Planner's `bsa_topic` field (no compliance-agent calls).

For each query: one real Planner call (Haiku 5.5, LLM_PROVIDER=anthropic, billed, tiny), then the same code the
orchestrator and the compliance agent run: first compliance subtask -> classifier on its task -> validated_bsa_topic on
the USER's own words -> agents.bsa_topic_intent. Reports the final intent under three policies:
  classifier  the old flow (classifier on the planner's task, no field)
  swap        the field may replace only sar_filing <-> info_sharing
  wide        the field may replace any bank BSA intent (agents.BSA_TOPIC_OVERRIDABLE, the shipped policy)
Modes: --mode baseline loads the planner prompts from the commit before the change (git show of --base-ref into a temp
dir) so the old and new prompt are compared on the same queries; --mode field uses the prompts in the tree.

  LLM_PROVIDER=anthropic python3 eval/run_sar_info_planner_field.py --mode field --sets dev heldout fresh --out /tmp/x.json
Never prints the API key: ANTHROPIC_API_KEY is parsed from --dotenv inside this process only. Temp stores are not
needed (planner-only; no agent is dispatched). USE_STRUCTURED_PLAN is cleared unless --structured is given.
"""
import call_timeout; call_timeout.install()  # noqa: E702  per-call wall-clock timeout
import argparse
import importlib.util
import json
import os
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST"):
    os.environ.pop(k, None)

BOUNDARY_SETS = {
    "dev": "intent_sar_info_boundary_dev.json",
    "heldout": "intent_sar_info_boundary_heldout.json",
    "fresh": "intent_sar_info_boundary_fresh.json",
}


def load_boundary(name):
    return json.loads((HERE / BOUNDARY_SETS[name]).read_text())["cases"]


def load_controls(seed=25):
    """30 control queries from the OLD intent sets: 3 per label from intent_heldout.json (8 labels) + 3 per label from
    intent_sar_info_fresh.json (2 labels). Each case: q, label (strict gold), tier 'control', accept [label]."""
    rnd = random.Random(seed)
    cases = []
    for fname in ("intent_heldout.json", "intent_sar_info_fresh.json"):
        data = json.loads((HERE / fname).read_text())
        for label, qs in data.items():
            for q in rnd.sample(sorted(qs), 3):
                cases.append({"q": q, "label": label, "accept": [label], "tier": "control", "src": fname})
    return cases


def read_key(dotenv):
    for line in Path(dotenv).read_text().splitlines():
        line = line.strip()
        if line.startswith("ANTHROPIC_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("no ANTHROPIC_API_KEY in --dotenv")


def old_prompts(base_ref):
    """(PLANNER_SYSTEM_PROMPT, STRUCTURED_PLANNER_SYSTEM_PROMPT) as of base_ref, via `git show` into a temp dir."""
    tmp = Path(tempfile.mkdtemp(prefix="old25_"))
    mods = {}
    for name in ("orchestrator_prompts", "structured_planner_prompts"):
        src = subprocess.run(["git", "show", f"{base_ref}:src/{name}.py"], capture_output=True, text=True, cwd=ROOT, check=True).stdout
        path = tmp / f"old_{name}.py"
        path.write_text(src)
        spec = importlib.util.spec_from_file_location(f"old_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mods[name] = mod
    return mods["orchestrator_prompts"].PLANNER_SYSTEM_PROMPT, mods["structured_planner_prompts"].STRUCTURED_PLANNER_SYSTEM_PROMPT


def final_intents(clf, query, result):
    """(record dict) for one planner result: routing, classifier intent on the task, validated tag, final intents."""
    import agents
    from regime_scope import mixed_regimes, query_regime
    from subtask_schema import validated_bsa_topic

    rec = {"q": query, "fallback": bool(getattr(result, "used_fallback", False) or getattr(result, "planner_failed", False)),
           "agents": [s.get("agent") for s in result.subtasks]}
    comp = next((s for s in result.subtasks if s.get("agent") == "compliance"), None)
    if not comp:
        rec.update(task=None, clf=None, raw_clf=clf.predict(query)["intent"], tag=None, claimed=None, swap=None, wide=None)
        return rec
    task = comp["task"]
    label = clf.predict(task)["intent"]
    tag = validated_bsa_topic(comp, query)
    regime = None if mixed_regimes(task) else query_regime(task)
    saved = agents.BSA_TOPIC_OVERRIDABLE
    try:
        agents.BSA_TOPIC_OVERRIDABLE = {"sar_filing", "info_sharing"}
        swap = agents.bsa_topic_intent(label, tag, regime)
        agents.BSA_TOPIC_OVERRIDABLE = saved
        wide = agents.bsa_topic_intent(label, tag, regime)
    finally:
        agents.BSA_TOPIC_OVERRIDABLE = saved
    rec.update(task=task, clf=label, raw_clf=clf.predict(query)["intent"], tag=tag, claimed=comp.get("bsa_topic"),
               evidence=comp.get("bsa_evidence"), swap=swap, wide=wide)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("baseline", "field"), required=True)
    ap.add_argument("--sets", nargs="+", choices=list(BOUNDARY_SETS) + ["controls"], required=True)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dotenv", default=str(ROOT.parent.parent.parent / ".env"))
    ap.add_argument("--base-ref", default="f83864c")
    ap.add_argument("--structured", action="store_true")
    ap.add_argument("--max-calls", type=int, default=300)
    ap.add_argument("--rescore", help="recompute the swap/wide columns of a saved --out file offline (no LLM) and print it")
    args = ap.parse_args()

    if args.rescore:
        import agents
        from regime_scope import mixed_regimes, query_regime
        out = json.loads(Path(args.rescore).read_text())
        for runs in out["sets"].values():
            for r in runs:
                if r.get("task") is None:
                    continue
                regime = None if mixed_regimes(r["task"]) else query_regime(r["task"])
                saved = agents.BSA_TOPIC_OVERRIDABLE
                try:
                    agents.BSA_TOPIC_OVERRIDABLE = {"sar_filing", "info_sharing"}
                    r["swap"] = agents.bsa_topic_intent(r["clf"], r["tag"], regime)
                finally:
                    agents.BSA_TOPIC_OVERRIDABLE = saved
                r["wide"] = agents.bsa_topic_intent(r["clf"], r["tag"], regime)
        Path(args.out).write_text(json.dumps(out, indent=1))
        summarize(out)
        return

    if os.environ.get("LLM_PROVIDER") != "anthropic":
        raise SystemExit("run with LLM_PROVIDER=anthropic (Haiku 5.5, billed)")
    os.environ["ANTHROPIC_API_KEY"] = read_key(args.dotenv)
    if args.structured:
        os.environ["USE_STRUCTURED_PLAN"] = "1"
    else:
        os.environ.pop("USE_STRUCTURED_PLAN", None)

    import planner_agent
    from classifier import IntentClassifier

    if args.mode == "baseline":
        old_free, old_struct = old_prompts(args.base_ref)
        planner_agent.PLANNER_SYSTEM_PROMPT = old_free
        planner_agent.STRUCTURED_PLANNER_SYSTEM_PROMPT = old_struct
    planner = planner_agent.PlannerGraph()
    clf = IntentClassifier()

    out = {"mode": args.mode, "structured": args.structured, "reps": args.reps, "sets": {}}
    calls = 0
    for name in args.sets:
        cases = load_controls() if name == "controls" else load_boundary(name)
        runs = []
        for rep in range(args.reps):
            for c in cases:
                if calls >= args.max_calls:
                    raise SystemExit(f"max calls {args.max_calls} reached")
                calls += 1
                res = planner.handle(c["q"])
                rec = final_intents(clf, c["q"], res)
                rec.update(rep=rep, label=c["label"], accept=c["accept"], tier=c["tier"])
                runs.append(rec)
        out["sets"][name] = runs
        Path(args.out).write_text(json.dumps(out, indent=1))
    out["calls"] = calls
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("calls", calls)
    summarize(out)


def summarize(out):
    for name, runs in out["sets"].items():
        print(f"\n== {name} (mode={out['mode']}, structured={out['structured']}, runs={len(runs)}, "
              f"fallbacks={sum(r['fallback'] for r in runs)}, non-compliance routes={sum(r['clf'] is None for r in runs)})")
        for pol in ("clf", "swap", "wide"):
            stats = defaultdict(lambda: [0, 0, 0])
            for r in runs:
                got = r[pol]
                s = stats[r["tier"]]
                s[0] += 1
                s[1] += got == r["label"]
                s[2] += got in r["accept"]
            n = sum(v[0] for v in stats.values())
            strict = sum(v[1] for v in stats.values())
            lenient = sum(v[2] for v in stats.values())
            tiers = " ".join(f"{t}:{v[1]}/{v[0]}s,{v[2]}l" for t, v in sorted(stats.items()))
            print(f"  {pol:5s} strict {strict}/{n} lenient {lenient}/{n}  [{tiers}]")
        tagged = [r for r in runs if r["tag"]]
        print(f"  tagged (valid) {len(tagged)}/{len(runs)}; claimed-but-invalid {sum(1 for r in runs if r['claimed'] and not r['tag'])}")


if __name__ == "__main__":
    main()
