"""Issue #113: retrieval of 45 CFR 164.512(f) (law-enforcement requests) and the BSA record-retention sections.

Two phases, so the billed part is tiny and the scoring part is free and repeatable:
  plan   one real Planner call per query (LLM_PROVIDER=anthropic, Haiku 5.5, billed, planner only: no answer calls),
         stores the compliance subtask exactly as the orchestrator would hand it on (task, fact_kind + evidence quote).
  score  replays each recorded plan through the compliance agent's real classify_intent -> plan -> retrieve nodes with
         cached Titan query embeddings (--embed fills misses: a few hundred tokens each), no LLM. Per query:
           hit@3      gold section is in the first 3 evidence hits
           in-context gold section is anywhere in the evidence handed to the answer model
           phrase     ... and the gold paragraph's phrase is in that hit's text
         `--drop-kinds law_enforcement` replays the same plans as the OLD code would see them (new kind ignored).
  LLM_PROVIDER=anthropic python3 eval/run_retrieval_113.py plan --sets dev control_dev --out /tmp/p113/plan_dev.json
  python3 eval/run_retrieval_113.py score /tmp/p113/plan_dev.json --cache /tmp/p113/cache.npz --embed
Never prints the API key (parsed from --dotenv inside this process only). Langfuse keys are cleared.
"""
import call_timeout; call_timeout.install()  # noqa: E702
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST"):
    os.environ.pop(k, None)

QUERIES = HERE / "retrieval_113_queries.json"
# `--queries FILE [--key K]`: read the sets from another file (optionally nested under key K), e.g.
# eval/issue_111_113_schema_sets.json --key retrieval_113 (the schema-redo retention set).
_SRC = {"path": QUERIES, "key": None}


def load(sets):
    data = json.loads(Path(_SRC["path"]).read_text())
    if _SRC["key"]:
        data = data[_SRC["key"]]
    return [dict(it, set=s) for s in sets for it in data[s]]


def read_key(dotenv):
    for line in Path(dotenv).read_text().splitlines():
        if line.strip().startswith("ANTHROPIC_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("no ANTHROPIC_API_KEY in --dotenv")


def plan_phase(args):
    if os.environ.get("LLM_PROVIDER") != "anthropic":
        raise SystemExit("run with LLM_PROVIDER=anthropic (Haiku 5.5, billed)")
    os.environ["ANTHROPIC_API_KEY"] = read_key(args.dotenv)
    os.environ.pop("USE_STRUCTURED_PLAN", None) if not args.structured else os.environ.__setitem__("USE_STRUCTURED_PLAN", "1")
    import planner_agent

    if args.base_ref:  # the Planner prompts as of an earlier commit (the no-change baseline), via `git show`
        import importlib.util, subprocess, tempfile
        tmp, mods = Path(tempfile.mkdtemp(prefix="old113_")), {}
        for name in ("orchestrator_prompts", "structured_planner_prompts"):
            code = subprocess.run(["git", "show", f"{args.base_ref}:src/{name}.py"], capture_output=True, text=True, cwd=ROOT, check=True).stdout
            (tmp / f"old_{name}.py").write_text(code)
            spec = importlib.util.spec_from_file_location(f"old_{name}", tmp / f"old_{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mods[name])
        planner_agent.PLANNER_SYSTEM_PROMPT = mods["orchestrator_prompts"].PLANNER_SYSTEM_PROMPT
        planner_agent.STRUCTURED_PLANNER_SYSTEM_PROMPT = mods["structured_planner_prompts"].STRUCTURED_PLANNER_SYSTEM_PROMPT
    planner = planner_agent.PlannerGraph()
    cases, out, calls = load(args.sets), [], 0
    for c in cases:
        if calls >= args.max_calls:
            raise SystemExit(f"max calls {args.max_calls} reached")
        calls += 1
        res = planner.handle(c["q"])
        comp = [s for s in res.subtasks if s.get("agent") == "compliance"]
        out.append({**c, "agents": [s.get("agent") for s in res.subtasks],
                    "fallback": bool(getattr(res, "used_fallback", False) or getattr(res, "planner_failed", False)),
                    "subtask": comp[0] if comp else None, "n_subtasks": len(res.subtasks)})
        Path(args.out).write_text(json.dumps({"calls": calls, "records": out}, indent=1))
    print("planner calls", calls, "keyword-fallbacks", sum(r["fallback"] for r in out))


def score_phase(args):
    import numpy as np
    import agents
    import retrieval_harness as H
    from classifier import IntentClassifier
    from retriever import Retriever
    from subtask_schema import validated_bsa_topic, validated_fact_kind

    recs = json.loads(Path(args.plan).read_text())["records"]
    bad = H.validate_phrases({"x": recs})
    if bad:
        raise SystemExit(f"BAD GOLD {bad}")
    emb = H.CachedEmbedder(cache_path=args.cache, allow_live=args.embed)
    retr = Retriever.build(embedder=emb)
    clf = IntentClassifier()
    rows = []
    for r in recs:
        q, sub = r["q"], r["subtask"]
        state = {"query": sub["task"] if sub else q, "trace": []}
        if sub:
            fk = validated_fact_kind(sub, q)
            if fk and fk not in args.drop_kinds:
                state["fact_kind"] = fk
            bt = validated_bsa_topic(sub, q)
            if bt:
                state["bsa_topic"] = bt
            if r["n_subtasks"] == 1 and q != state["query"]:
                state["asked"] = q
        state.update(agents.classify_intent_node(state, intent_clf=clf))
        state.update(agents.planner_node(state))
        ev = agents.retriever_node(state, retriever=retr)["evidence"]
        ids = [h["source_id"] for h in ev]
        hit = next((h for h in ev if h["source_id"] == r["section"]), None)
        rows.append({"set": r["set"], "q": q[:70], "gold": r["section"], "fact_kind": state.get("fact_kind"),
                     "intent": state["intent"]["intent"], "routed_compliance": sub is not None,
                     "hit3": r["section"] in ids[:3], "inctx": hit is not None,
                     "phrase": bool(hit) and (not r["phrases"] or any(p.lower() in hit["text"].lower() for p in r["phrases"])),
                     "top": ids[:5]})
    emb.save()
    for name in dict.fromkeys(x["set"] for x in rows):
        rs = [x for x in rows if x["set"] == name]
        n = len(rs)
        print(f"== {name} n={n}: hit@3 {sum(x['hit3'] for x in rs)}/{n}  in-context {sum(x['inctx'] for x in rs)}/{n}  "
              f"phrase-in-evidence {sum(x['phrase'] for x in rs)}/{n}  routed-to-compliance {sum(x['routed_compliance'] for x in rs)}/{n}")
        if args.verbose:
            for x in rs:
                print(f"   hit3={int(x['hit3'])} ctx={int(x['inctx'])} phr={int(x['phrase'])} fk={x['fact_kind']} {x['intent']:<22} {x['q']} -> {x['top'][:3]}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan")
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dotenv", default=str(ROOT.parent.parent.parent / ".env"))
    p.add_argument("--structured", action="store_true")
    p.add_argument("--base-ref", help="use the Planner prompts from this git ref (the baseline)")
    p.add_argument("--max-calls", type=int, default=60)
    s = sp.add_parser("score")
    s.add_argument("plan")
    s.add_argument("--cache", default=str(HERE / "retrieval_query_cache.npz"))
    s.add_argument("--embed", action="store_true")
    s.add_argument("--drop-kinds", nargs="*", default=[])
    s.add_argument("--verbose", "-v", action="store_true")
    s.add_argument("--out")
    for q in (p, s):
        q.add_argument("--queries", default=str(QUERIES))
        q.add_argument("--key")
    a = ap.parse_args()
    _SRC.update(path=a.queries, key=a.key)
    plan_phase(a) if a.cmd == "plan" else score_phase(a)
