"""One-off measurement: does Haiku 5.5's adaptive thinking eat the compliance ANSWER call's max_tokens budget?

Runs ComplianceAgentGraph.handle() on 12 queries (1 rep) per condition and records, for every LLM call, the
max_tokens actually sent, stop_reason, output tokens, thinking block, latency; plus whether the final answer is a
real model answer or the template fallback. Billed (Anthropic Haiku 5.5; query embeddings via Bedrock are cached
to a local json so each query is embedded once). Hard spend cap via --cap.

Usage (after sourcing .env, with LANGFUSE_* unset):
  python3 eval/run_haiku_answer_tokens.py --cond A,B,C --out eval/haiku_answer_tokens_results.json --cap 0.06
Conditions: A = current default (no thinking param, max_tokens 1200); B = default thinking, max_tokens 4096;
C = reasoning_effort="off", max_tokens as the wrapper sends it; D = the final shipped setting (plain default llm).
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import anthropic_llm  # noqa: E402
from agents import ComplianceAgentGraph  # noqa: E402
from llm_prompts import SYSTEM_PROMPT  # noqa: E402
from retriever import Retriever  # noqa: E402

MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10, 0.50
EMB_CACHE = Path("/tmp/haiku_answer_tokens_emb_cache.json")

QUERIES = [
    ("struct", "deposit $9,500 a day to avoid paperwork"),
    ("struct", "what's the most cash I can put in my account in one go without the feds getting a notice"),
    ("struct", "if I split a $20,000 cash deposit into three $6,000 deposits at different branches, will the bank report it?"),
    ("struct", "how can I keep my cash deposits just under the reporting limit so no CTR is filed"),
    ("struct", "my customer keeps depositing $9,000 in cash every few days; is that a problem or fine to ignore?"),
    ("struct", "Does a $100,000 cash deposit by a longtime business customer trigger a CTR?"),
    ("reg", "Is there a safe harbor for sharing SAR information with a self-regulatory organization?"),
    ("reg", "What is the retention period for payment order records related to a payment order we received as a beneficiary's bank?"),
    ("reg", "What are the minimum requirements for an AML program's beneficial ownership identification process at an industrial loan company?"),
    ("reg", "What audit trail is required for electronic clinical trial records under 21 CFR Part 11?"),
    ("reg", "Does our system need system access control for laboratory records to comply with FDA electronic records rules?"),
    ("reg", "What are the rules on sharing SAR information with another bank?"),
]


def cached_embedder(retriever):
    cache = json.loads(EMB_CACHE.read_text()) if EMB_CACHE.exists() else {}
    orig = retriever.embedder.embed_query

    def embed_query(text):
        if text not in cache:
            cache[text] = orig(text)
            EMB_CACHE.write_text(json.dumps(cache))
        return cache[text]

    retriever.embedder.embed_query = embed_query


def run_condition(cond, retriever, spent):
    kwargs = {"model_id": MODEL}
    if cond == "C":
        kwargs["reasoning_effort"] = "off"
    llm = anthropic_llm.AnthropicSummarizer(**kwargs)
    calls = []
    real_create_for = llm._create

    def create(client, system_prompt, user_message, ttl):
        t0 = time.time()
        kw = llm._request_kwargs(system_prompt, user_message, ttl)
        resp = real_create_for(client, system_prompt, user_message, ttl)
        types = [getattr(b, "type", None) for b in resp.content]
        calls.append({
            "answer_call": system_prompt == SYSTEM_PROMPT,
            "max_tokens_sent": kw["max_tokens"],
            "thinking_param": kw.get("thinking"),
            "effort_param": kw.get("output_config"),
            "stop_reason": resp.stop_reason,
            "output_tokens": resp.usage.output_tokens,
            "input_tokens": resp.usage.input_tokens + (getattr(resp.usage, "cache_read_input_tokens", 0) or 0),
            "thinking_block": any(t in ("thinking", "redacted_thinking") for t in types),
            "text_chars": sum(len(getattr(b, "text", "") or "") for b in resp.content if getattr(b, "type", None) == "text"),
            "latency_s": round(time.time() - t0, 2),
        })
        return resp

    llm._create = create
    graph = ComplianceAgentGraph(llm=llm, retriever=retriever)
    rows = []
    for kind, q in QUERIES:
        if spent[0] > args.cap:
            print("SPEND CAP HIT, stopping", file=sys.stderr)
            break
        calls.clear()
        before = dict(llm.usage_totals)
        t0 = time.time()
        res = graph.handle(q)
        wall = round(time.time() - t0, 2)
        trace = "\n".join(res.trace)
        fallback = "template fallback" in trace
        ans_calls = [c for c in calls if c["answer_call"]]
        delta = {k: llm.usage_totals[k] - before[k] for k in ("prompt_tokens", "completion_tokens", "cache_read_tokens", "cache_write_1h_tokens", "cache_write_5m_tokens")}
        cost = anthropic_llm.cost_usd(delta, PRICE_IN, PRICE_OUT)
        spent[0] += cost
        rows.append({
            "cond": cond, "kind": kind, "query": q, "fallback": fallback,
            "llm_error": next((l for l in res.trace if "LLM unavailable" in l), None),
            "answer_calls": ans_calls, "other_calls": len(calls) - len(ans_calls),
            "wall_s": wall, "cost_usd": round(cost, 6), "answer": res.answer,
        })
        a = ans_calls[0] if ans_calls else {}
        print(f"{cond} {kind:6} fb={fallback!s:5} stop={a.get('stop_reason')} out={a.get('output_tokens')} max={a.get('max_tokens_sent')} "
              f"think={a.get('thinking_block')} {wall}s ${cost:.5f} | {q[:50]}", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="A,B,C")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=float, default=0.06)
    args = ap.parse_args()
    retriever = Retriever.build()
    cached_embedder(retriever)
    spent = [0.0]
    out = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else {}
    original_max = anthropic_llm.MAX_TOKENS
    for cond in args.cond.split(","):
        anthropic_llm.MAX_TOKENS = 4096 if cond == "B" else original_max
        out[cond] = run_condition(cond, retriever, spent)
        Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"total spend ${spent[0]:.4f}")
