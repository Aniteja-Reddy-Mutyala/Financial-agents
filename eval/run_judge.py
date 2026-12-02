"""Runs the Groq-hosted open-weight LLM judge over a sample of
eval/results.json's already-generated answers, producing
eval/judge_results.json and a short comparison report: does the judge's
semantic verdict agree with run_eval.py's purely structural
citation_domain_correct check?

Does NOT call the compliance agent again — zero new Bedrock calls. Each
case here is one Groq API call.

Usage:
    python3 eval/run_judge.py --sample 120
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from llm_judge import build_evidence  # noqa: E402
RESULTS_PATH = HERE / "results.json"
DATASET_PATH = HERE / "dataset.json"
JUDGE_RESULTS_PATH = HERE / "judge_results.json"
CHUNKS_PATH = HERE.parent / "data" / "embeddings_meta.json"

SEED = 20261124


def _build_judge(provider, model_id):
    from llm_judge import (
        DEFAULT_BEDROCK_MODEL,
        DEFAULT_MODEL,
        BedrockJudge,
        BedrockJudgeUnavailable,
        GroqJudge,
        GroqJudgeUnavailable,
    )

    if provider == "bedrock":
        return BedrockJudge(model_id=model_id or DEFAULT_BEDROCK_MODEL), BedrockJudgeUnavailable
    return GroqJudge(model_id=model_id or DEFAULT_MODEL), GroqJudgeUnavailable


def _join_results_to_dataset(results, dataset):
    """Pair each result with its dataset case by QUERY TEXT (case_ids are
    reshuffled whenever generate_dataset.py is re-run, so a stale
    results.json must not be matched by id). Returns {case_id: (result,
    case)} keyed by the dataset's case_id; results whose query is no longer
    in the dataset are dropped."""
    by_query = {c["query"]: c for c in dataset}
    return {
        by_query[r["query"]]["case_id"]: (r, by_query[r["query"]])
        for r in results
        if "error" not in r and r["query"] in by_query
    }


def agreement_rate(first, second):
    """Fraction of paired verdicts (bool/None) that agree, ignoring pairs
    where either is None. Returns (rate or None, n_pairs)."""
    pairs = [(a, b) for a, b in zip(first, second) if a is not None and b is not None]
    if not pairs:
        return None, 0
    return sum(a == b for a, b in pairs) / len(pairs), len(pairs)


def run(sample_size, model_id=None, provider="groq", retry_unparsed=False, with_evidence=False, duplicates=0):
    joined = _join_results_to_dataset(
        json.loads(RESULTS_PATH.read_text()), json.loads(DATASET_PATH.read_text())
    )
    results = {cid: rc[0] for cid, rc in joined.items()}
    dataset = {cid: rc[1] for cid, rc in joined.items()}
    chunks = json.loads(CHUNKS_PATH.read_text()) if with_evidence else []

    existing_by_id = {}
    if retry_unparsed:
        # Only (re-)judge the cases a prior run left as judge_correct=None
        # (e.g. Groq's daily quota cutting a run off mid-way) — keep every
        # already-parsed verdict as-is instead of re-spending calls on it.
        existing = json.loads(JUDGE_RESULTS_PATH.read_text()) if JUDGE_RESULTS_PATH.exists() else []
        existing_by_id = {j["case_id"]: j for j in existing}
        case_ids = [cid for cid, j in existing_by_id.items() if j["judge_correct"] is None]
        print(f"Retrying {len(case_ids)} previously-unparsed cases out of {len(existing_by_id)} total.")
    else:
        random.seed(SEED)
        case_ids = random.sample(list(results.keys()), min(sample_size, len(results)))

    judge, judge_unavailable = _build_judge(provider, model_id)
    judged_by_id = dict(existing_by_id)
    t0 = time.time()
    for i, case_id in enumerate(case_ids, 1):
        r = results[case_id]
        c = dataset[case_id]
        evidence = None
        if with_evidence:
            evidence = build_evidence(r.get("retrieved_sections") or r["citations"], r["query"], chunks)

        def _judge_once():
            try:
                return judge.judge(
                    query=r["query"],
                    answer=r["answer"],
                    expected_citation_prefix=c["expected_citation_prefix"],
                    expected_keywords=c["expected_keywords"],
                    **({"evidence": evidence} if with_evidence else {}),
                )
            except judge_unavailable as exc:
                return {"correct": None, "reasoning": f"judge call failed: {exc}"}

        verdict = _judge_once()
        # Consistency probe: re-judge the first `duplicates` cases of this run
        # a second time with the identical prompt (the old judge flipped on
        # 24 of 122 duplicated queries).
        repeat = _judge_once() if i <= duplicates else None
        judged_by_id[case_id] = {
            "case_id": case_id,
            "query": r["query"],
            "expected_intent": r["expected_intent"],
            "actual_intent": r["actual_intent"],
            "citation_domain_correct": r["citation_domain_correct"],
            "judge_correct": verdict["correct"],
            "judge_reasoning": verdict["reasoning"],
            "judge_with_evidence": with_evidence,
            **({"judge_correct_repeat": repeat["correct"]} if repeat is not None else {}),
        }
        if i % 20 == 0 or i == len(case_ids):
            print(f"  {i}/{len(case_ids)} judged ({time.time() - t0:.0f}s elapsed)")

    judged = list(judged_by_id.values())
    JUDGE_RESULTS_PATH.write_text(json.dumps(judged, indent=2))
    print(f"\nWrote {len(judged)} judge verdicts to {JUDGE_RESULTS_PATH}")
    print_comparison(judged)
    repeated = [j for j in judged if "judge_correct_repeat" in j]
    if repeated:
        rate, n_pairs = agreement_rate(
            [j["judge_correct"] for j in repeated], [j["judge_correct_repeat"] for j in repeated]
        )
        print(f"\nVerdict consistency on {len(repeated)} re-judged identical prompts: "
              f"{'n/a' if rate is None else f'{rate:.1%}'} agree ({n_pairs} comparable pairs)")


def print_comparison(judged):
    scored = [j for j in judged if j["judge_correct"] is not None]
    unparseable = len(judged) - len(scored)
    n = len(scored)
    if n == 0:
        print("No parseable judge verdicts.")
        return

    judge_correct_rate = sum(j["judge_correct"] for j in scored) / n
    both_correct = sum(j["judge_correct"] and j["citation_domain_correct"] for j in scored)
    judge_says_wrong_but_domain_right = [
        j for j in scored if not j["judge_correct"] and j["citation_domain_correct"]
    ]
    judge_says_right_but_domain_wrong = [
        j for j in scored if j["judge_correct"] and not j["citation_domain_correct"]
    ]

    print(f"\n=== Judge vs. structural scorer, {n} parsed (of {len(judged)}, {unparseable} unparseable) ===")
    print(f"Judge says correct: {judge_correct_rate:.1%}")
    print(f"Agree (both say correct): {both_correct / n:.1%}")
    print(f"Judge says WRONG despite correct citation domain: {len(judge_says_wrong_but_domain_right)} "
          f"({len(judge_says_wrong_but_domain_right) / n:.1%}) — these are answers that cited the right "
          f"regulation but the judge found substantively unconvincing")
    print(f"Judge says correct despite wrong citation domain: {len(judge_says_right_but_domain_wrong)} "
          f"({len(judge_says_right_but_domain_wrong) / n:.1%})")

    if judge_says_wrong_but_domain_right:
        print("\nExamples the judge flagged as substantively wrong (first 5):")
        for j in judge_says_wrong_but_domain_right[:5]:
            print(f"  [{j['expected_intent']}] {j['query']!r}")
            print(f"    judge reasoning: {j['judge_reasoning']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=120)
    parser.add_argument(
        "--model",
        default=None,
        help="Model id to use as judge (default depends on --provider). For "
        "Groq, switching models works around that model's own daily token "
        "quota; for Bedrock, pick any text model this account has access to.",
    )
    parser.add_argument(
        "--provider",
        choices=["groq", "bedrock"],
        default="groq",
        help="Which judge to use. 'bedrock' avoids Groq's daily quota "
        "entirely (a separate, billed resource) — see llm_judge.py's "
        "module docstring for why its default model differs from the "
        "Bedrock model that generates the answers being judged.",
    )
    parser.add_argument(
        "--retry-unparsed",
        action="store_true",
        help="Only (re-)judge cases eval/judge_results.json left as "
        "judge_correct=None (e.g. a prior Groq run cut off by its daily "
        "quota), keeping every already-parsed verdict unchanged. Ignores "
        "--sample.",
    )
    parser.add_argument(
        "--with-evidence",
        action="store_true",
        help="Give the judge the cited sections' text (offline, from "
        "data/embeddings_meta.json) so it can check answers against the "
        "regulation instead of its own memory.",
    )
    parser.add_argument(
        "--duplicates",
        type=int,
        default=0,
        help="Re-judge the first N sampled cases a second time (same "
        "prompt) to measure verdict consistency.",
    )
    args = parser.parse_args()
    run(
        args.sample,
        model_id=args.model,
        provider=args.provider,
        retry_unparsed=args.retry_unparsed,
        with_evidence=args.with_evidence,
        duplicates=args.duplicates,
    )
