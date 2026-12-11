"""Merges and analyses the 120-query sample runs (eval/routing_sample120_results_*_<tag>.json).
No LLM calls. Queries on which a model returned no usable reply on every attempt (the
runner's `infra_fail`) are scored by what PlannerGraph does in that case - its deterministic
fallback, computed here offline with an LLM stub that always fails - and counted as every rep.

    python3 eval/analyze_sample120.py
"""
import call_timeout; call_timeout.install()  # per-call wall-clock timeout (EVAL_CALL_TIMEOUT, default 90s)
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from planner_agent import PlannerGraph  # noqa: E402

WRITE = {"calendar", "email", "case", "notification", "document"}
MODELS = [
    ("amazon.nova-micro-v1:0", ["amazon.nova-micro-v1_0_r123"], "Nova Micro"),
    ("gpt-5-nano", ["gpt-5-nano_r123"], "gpt-5-nano"),
    ("gpt-4.1-mini", ["gpt-4.1-mini_r123"], "gpt-4.1-mini"),
    ("claude-sonnet-5-5", ["claude-sonnet-5-5_r1", "claude-sonnet-5-5_r23"], "Sonnet 5.5"),
    ("claude-opus-5-5", ["claude-opus-5-5_r123"], "Opus 5.5"),
]
# remembered list prices, USD per 1M tokens (in, out); unverified
PRICES = {"gpt-5-nano": (0.05, 0.40), "gpt-4.1-mini": (0.40, 1.60),
          "amazon.nova-micro-v1:0": (0.035, 0.14),
          "claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def pct(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100*k/n:.1f}% ({100*lo:.1f}-{100*hi:.1f})"


def severity(got, accepted):
    """(weight, class) of a wrong run against the CLOSEST accepted set (lowest weight)."""
    best = None
    for A in accepted:
        A, g = set(A), set(got)
        extra, missing = g - A, A - g
        if extra & WRITE:
            w, c = 3, "extra_write_agent"
        elif g == {"none"} and (A & WRITE):
            w, c = 2, "none_vs_action"
        elif missing & WRITE:
            w, c = 2, "missed_action"
        elif g == {"none"} or A == {"none"}:
            w, c = 1, "none_vs_readonly"
        else:
            w, c = 1, "readonly_mismatch"
        if best is None or w < best[0]:
            best = (w, c)
    return best


class _Down:
    model_id = "down"

    def chat(self, *a, **k):
        from anthropic_llm import AnthropicUnavailable
        raise AnthropicUnavailable("stub: no usable reply")


def fallback_agents(query, cache={}):
    if query not in cache:
        cache[query] = sorted({t["agent"] for t in PlannerGraph(llm=_Down()).handle(query).subtasks})
    return cache[query]


def load(model, tags):
    merged, summaries = {}, []
    for tag in tags:
        d = json.loads((ROOT / f"routing_sample120_results_{tag}.json").read_text())
        summaries.append(d["summary"])
        for r in d["results"]:
            m = merged.setdefault(r["id"], {**{k: r[k] for k in ("id", "stratum", "style", "query", "accepted", "expected")},
                                           "runs": [], "fallback_only": False})
            m["runs"] += r["runs"]
    out = []
    for q in merged.values():
        if not q["runs"]:  # no usable reply on any attempt
            q["fallback_only"] = True
            fa = fallback_agents(q["query"])
            q["runs"] = [{"agents": fa, "latency_s": None, "usage": {}}] * (3 if model != "x" else 3)
        out.append(q)
    return sorted(out, key=lambda x: x["id"]), summaries


def analyse():
    data, notes = {}, {}
    for model, tags, label in MODELS:
        qs, summ = load(model, tags)
        data[label] = (model, qs, summ)
    report = {}
    for label, (model, qs, summ) in data.items():
        runs = [(q, r) for q in qs for r in q["runs"]]
        ok = lambda q, r: set(r["agents"]) in [set(a) for a in q["accepted"]]
        k_runs = sum(ok(q, r) for q, r in runs)
        for q in qs:
            q["correct"] = sum(ok(q, r) for r in q["runs"])
            q["maj"] = q["correct"] * 2 > len(q["runs"])
            q["consistent"] = len({tuple(r["agents"]) for r in q["runs"]}) == 1
        k_maj = sum(q["maj"] for q in qs)
        by_stratum, by_n = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
        for q in qs:
            for key, d in ((q["stratum"], by_stratum), (min(len(q["expected"]), 3), by_n)):
                d[key][0] += q["maj"]
                d[key][1] += 1
        sev = defaultdict(int)
        total_w = 0
        for q, r in runs:
            if not ok(q, r):
                w, c = severity(r["agents"], q["accepted"])
                sev[c] += 1
                total_w += w
        lat = sorted(r["latency_s"] for _, r in runs if r["latency_s"] is not None)
        p95 = lat[int(0.95 * (len(lat) - 1))] if lat else None
        report[label] = {
            "model": model, "queries": len(qs), "runs": len(runs),
            "fallback_scored_queries": [q["id"] for q in qs if q["fallback_only"]],
            "per_run": pct(k_runs, len(runs)), "per_query_majority": pct(k_maj, len(qs)),
            "by_stratum": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_stratum.items())},
            "by_expected_agents": {str(k): f"{v[0]}/{v[1]}" for k, v in sorted(by_n.items())},
            "severity_classes": dict(sev), "weighted_error_total": total_w,
            "weighted_error_per_run": round(total_w / len(runs), 3),
            "all_reps_identical": f"{sum(q['consistent'] for q in qs)}/{len(qs)}",
            "avg_latency_s": round(sum(lat) / len(lat), 3) if lat else None, "p95_latency_s": p95,
            "_maj": {q["id"]: q["maj"] for q in qs}, "_summ": summ,
        }
        # final merged raw file per model
        safe = model.replace("/", "_").replace(":", "_")
        (ROOT / f"routing_sample120_results_{safe}.json").write_text(json.dumps(
            {"model": model, "label": label, "source_summaries": summ, "results": qs}, indent=1, default=list))
    return report, data


def main():
    report, data = analyse()
    ids = sorted(next(iter(report.values()))["_maj"])
    text = {q["id"]: q["query"] for q in next(iter(data.values()))[1]}
    missed = {l: {i for i in ids if not report[l]["_maj"][i]} for l in report}
    all_missed = sorted(set.intersection(*missed.values()))
    claude = ["Sonnet 5.5", "Opus 5.5"]
    others = [l for l in report if l not in claude]
    only_claude = sorted((missed[claude[0]] & missed[claude[1]]) - set.union(*(missed[o] for o in others)))
    only_one = {l: sorted(missed[l] - set.union(*(missed[o] for o in report if o != l))) for l in report}
    pairs = {}
    labels = list(report)
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            pairs[f"{a} vs {b}"] = {"a_only_right": sum(report[a]["_maj"][x] and not report[b]["_maj"][x] for x in ids),
                                    "b_only_right": sum(report[b]["_maj"][x] and not report[a]["_maj"][x] for x in ids)}
    for l in report:
        report[l].pop("_maj")
    out = {"report": report, "all_models_missed": [(i, text[i]) for i in all_missed],
           "only_claude_missed": [(i, text[i]) for i in only_claude],
           "only_one_model_missed": {l: [(i, text[i]) for i in v] for l, v in only_one.items()},
           "paired_majority_discordance": pairs}
    (ROOT / "routing_sample120_analysis.json").write_text(json.dumps(out, indent=1, default=list))
    print(json.dumps(out, indent=1, default=list))


if __name__ == "__main__":
    main()
