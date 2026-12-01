#!/usr/bin/env python3
"""CLI demo for the Notification/Escalation agent.

Usage:
    python3 notification_demo.py "notify the compliance officer about the structuring pattern on case 1, it's urgent"
    python3 notification_demo.py "acknowledge notification 1"
    python3 notification_demo.py "list unacknowledged notifications"
    python3 notification_demo.py            # runs a sample query
    LLM_PROVIDER=groq python3 notification_demo.py "..."   # Groq instead of Bedrock
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agent_common import flush_langfuse  # noqa: E402
from notification_agent import NotificationAgentGraph  # noqa: E402

SAMPLE_QUERY = "notify the compliance officer about the structuring pattern on case 1, it's urgent"


def main():
    query = " ".join(sys.argv[1:]) or SAMPLE_QUERY
    agent = NotificationAgentGraph()
    result = agent.handle(query)
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
    flush_langfuse()


if __name__ == "__main__":
    main()
