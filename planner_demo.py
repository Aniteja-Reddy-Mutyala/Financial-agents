#!/usr/bin/env python3
"""CLI demo for the top-level Planner (src/planner_agent.py) — splits a
query into agent_name: subtask lines, standalone (no dispatch/compose,
that's OrchestratorGraph's job).

Usage:
    python3 planner_demo.py "do we need to file a SAR for a wire transfer, and look up Kubernetes security best practices"
    python3 planner_demo.py            # runs a sample query
    LLM_PROVIDER=groq python3 planner_demo.py "..."   # Groq instead of Bedrock
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agent_common import flush_langfuse  # noqa: E402
from planner_agent import PlannerGraph  # noqa: E402

SAMPLE_QUERY = (
    "do we need to file a SAR for a structured cash deposit pattern, "
    "and also look up recent guidance on Kubernetes security"
)


def run(planner, query):
    print("=" * 70)
    print(f"QUERY: {query}")
    print("-" * 70)
    result = planner.handle(query)
    print("\n".join(result.trace))
    print()
    print(result.answer)
    print()


def main():
    query = " ".join(sys.argv[1:]) or SAMPLE_QUERY
    planner = PlannerGraph()
    run(planner, query)
    flush_langfuse()  # short-lived script — send any buffered Langfuse events before exit


if __name__ == "__main__":
    main()
