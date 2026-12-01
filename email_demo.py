#!/usr/bin/env python3
"""CLI demo for the Email agent.

Usage:
    python3 email_demo.py "send Jane an email about the Q3 numbers"
    python3 email_demo.py "search my inbox for the Q3 report"
    python3 email_demo.py "what's in my sent folder"
    python3 email_demo.py            # runs a sample query
    LLM_PROVIDER=groq python3 email_demo.py "..."   # Groq instead of Bedrock
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agent_common import flush_langfuse  # noqa: E402
from email_agent import EmailAgentGraph  # noqa: E402

SAMPLE_QUERY = "send Jane an email about the Q3 numbers"


def main():
    query = " ".join(sys.argv[1:]) or SAMPLE_QUERY
    agent = EmailAgentGraph()
    result = agent.handle(query)
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
    flush_langfuse()


if __name__ == "__main__":
    main()
