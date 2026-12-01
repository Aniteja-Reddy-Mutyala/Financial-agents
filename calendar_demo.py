#!/usr/bin/env python3
"""CLI demo for the Calendar agent.

Usage:
    python3 calendar_demo.py "book a 30 minute meeting with Jane next Tuesday at 2pm"
    python3 calendar_demo.py "am I free next Tuesday afternoon"
    python3 calendar_demo.py "what's on my calendar next week"
    python3 calendar_demo.py            # runs a sample query
    LLM_PROVIDER=groq python3 calendar_demo.py "..."   # Groq instead of Bedrock
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agent_common import flush_langfuse  # noqa: E402
from calendar_agent import CalendarAgentGraph  # noqa: E402

SAMPLE_QUERY = "book a 30 minute meeting with Jane next Tuesday at 2pm"


def main():
    query = " ".join(sys.argv[1:]) or SAMPLE_QUERY
    agent = CalendarAgentGraph()
    result = agent.handle(query)
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
    flush_langfuse()


if __name__ == "__main__":
    main()
