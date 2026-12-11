"""Research synthesis A/B: RESEARCH_REASONING_EFFORT default (old request) vs medium (vs optional off).
Billed Haiku 5.5 + free ddgs. Usage (after sourcing .env, LANGFUSE_* unset):
  python3 eval/run_research_reasoning.py --cond default,medium --reps 2 --out eval/research_reasoning_results.json --cap 0.30
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse, json, os, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "eval"))
import anthropic_llm  # noqa: E402
from research_agent import ResearchAgentGraph  # noqa: E402
from research_prompts import RESEARCH_SYNTHESIS_SYSTEM_PROMPT  # noqa: E402
from research_reasoning_queries import QUERIES  # noqa: E402

PRICE_IN, PRICE_OUT = 0.10, 0.50

ap = argparse.ArgumentParser()
ap.add_argument("--cond", default="default,medium"); ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--out", required=True); ap.add_argument("--cap", type=float, default=0.30)
args = ap.parse_args()
out = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else {}
spent = 0.0
for cond in args.cond.split(","):
    os.environ["RESEARCH_REASONING_EFFORT"] = cond
    llm = anthropic_llm.AnthropicSummarizer(model_id="claude-haiku-5-5")
    agent = ResearchAgentGraph(llm=llm)
    calls = []
    synth = agent.synthesis_llm
    orig = synth._create

    def create(client, system_prompt, user_message, ttl, _o=orig, _s=synth):
        t0 = time.time(); kw = _s._request_kwargs(system_prompt, user_message, ttl)
        resp = _o(client, system_prompt, user_message, ttl)
        calls.append({"synthesis": system_prompt == RESEARCH_SYNTHESIS_SYSTEM_PROMPT, "max_tokens_sent": kw["max_tokens"],
                      "stop_reason": resp.stop_reason, "output_tokens": resp.usage.output_tokens,
                      "input_tokens": resp.usage.input_tokens + (getattr(resp.usage, "cache_read_input_tokens", 0) or 0),
                      "latency_s": round(time.time() - t0, 2)})
        return resp
    llm._create = create
    if synth is not llm:
        synth._create = create
    rows = []
    for rep in range(args.reps):
        for q in QUERIES:
            if spent > args.cap:
                print("CAP HIT"); break
            calls.clear()
            b = dict(llm.usage_totals); bs = dict(synth.usage_totals)  # shared dict when copy; same object
            t0 = time.time(); res = agent.handle(q); wall = round(time.time() - t0, 2)
            trace = "\n".join(res.trace)
            fb = "template fallback" in trace or "synthesis unavailable" in res.answer.lower() or "Raw web search results" in res.answer
            trunc = "max_tokens" in trace
            delta = {k: llm.usage_totals[k] - b[k] for k in b if isinstance(b[k], (int, float))}
            cost = anthropic_llm.cost_usd(delta, PRICE_IN, PRICE_OUT); spent += cost
            sc = [c for c in calls if c["synthesis"]]
            no_results = "no web results" in trace
            rows.append({"cond": cond, "rep": rep, "query": q, "fallback": fb, "truncated": trunc, "no_web_results": no_results,
                         "answer_chars": len(res.answer), "sources_cited": len(set(re.findall(r"https?://[^\s)\]>]+", res.answer))),
                         "synthesis_calls": sc, "cost_usd": round(cost, 6), "wall_s": wall, "answer": res.answer})
            s0 = sc[0] if sc else {}
            print(f"{cond:8} r{rep} fb={fb!s:5} trunc={trunc!s:5} stop={s0.get('stop_reason')} out={s0.get('output_tokens')} max={s0.get('max_tokens_sent')} {wall}s ${cost:.4f} | {q[:50]}", flush=True)
    out[cond] = rows
    Path(args.out).write_text(json.dumps(out, indent=1))
print(f"total spend ${spent:.4f}")
