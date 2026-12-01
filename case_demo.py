#!/usr/bin/env python3
"""CLI demo for the Case agent.

Usage:
    python3 case_demo.py "open a high priority BSA case for structuring on account 1234"
    python3 case_demo.py "escalate case 1 and note it was referred to the compliance officer"
    python3 case_demo.py "list open cases"
    python3 case_demo.py            # runs a sample query
    LLM_PROVIDER=groq python3 case_demo.py "..."   # Groq instead of Bedrock
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agent_common import flush_langfuse  # noqa: E402
from case_agent import CaseAgentGraph  # noqa: E402

SAMPLE_QUERY = "open a high priority BSA case for structuring on account 1234"


def main():
    query = " ".join(sys.argv[1:]) or SAMPLE_QUERY
    agent = CaseAgentGraph()
    result = agent.handle(query)
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
    flush_langfuse()


if __name__ == "__main__":
    main()
