#!/usr/bin/env python3
"""CLI demo for the top-level Verifier (src/verifier_agent.py) — runs
the Planner first to get a plan, then reviews it, standalone (no
dispatch/compose, that's OrchestratorGraph's job).

Usage:
    python3 verifier_demo.py "do we need to file a SAR for a wire transfer, and look up Kubernetes security best practices"
    python3 verifier_demo.py            # runs a sample query
    LLM_PROVIDER=groq python3 verifier_demo.py "..."   # Groq instead of Bedrock
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agent_common import flush_langfuse  # noqa: E402
from planner_agent import PlannerGraph  # noqa: E402
from verifier_agent import VerifierGraph  # noqa: E402

SAMPLE_QUERY = (
    "do we need to file a SAR for a structured cash deposit pattern, "
    "and also look up recent guidance on Kubernetes security"
)


def run(planner, verifier, query):
    print("=" * 70)
    print(f"QUERY: {query}")
    print("-" * 70)
    plan_result = planner.handle(query)
    print("\n".join(plan_result.trace))
    print()
    print(f"PLAN:\n{plan_result.answer}")
    print()
    verdict = verifier.handle(query, plan_result.subtasks)
    print("\n".join(verdict.trace))
    print()
    print(f"VERDICT: {verdict.answer}")
    print()


def main():
    query = " ".join(sys.argv[1:]) or SAMPLE_QUERY
    planner = PlannerGraph()
    verifier = VerifierGraph()
    run(planner, verifier, query)
    flush_langfuse()  # short-lived script — send any buffered Langfuse events before exit


if __name__ == "__main__":
    main()
