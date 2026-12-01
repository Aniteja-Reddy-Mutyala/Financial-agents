#!/usr/bin/env python3
"""CLI demo for the Document Review agent.

Usage:
    python3 document_demo.py "submit the Q3 HIPAA access log for review"
    python3 document_demo.py "approve document 1, looks complete"
    python3 document_demo.py "list pending documents"
    python3 document_demo.py            # runs a sample query
    LLM_PROVIDER=groq python3 document_demo.py "..."   # Groq instead of Bedrock
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agent_common import flush_langfuse  # noqa: E402
from document_agent import DocumentAgentGraph  # noqa: E402

SAMPLE_QUERY = "submit the Q3 HIPAA access log for review"


def main():
    query = " ".join(sys.argv[1:]) or SAMPLE_QUERY
    agent = DocumentAgentGraph()
    result = agent.handle(query)
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
    flush_langfuse()


if __name__ == "__main__":
    main()
