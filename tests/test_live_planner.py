"""Opt-in live routing-quality test for the top-level PlannerGraph: real
LLM calls (provider per LLM_PROVIDER, default groq-friendly — Groq is
free), ~15 labeled queries, each run N=3 times, asserting a per-query
MAJORITY (>=2/3) lands on the expected agent set. Routing is LLM-based
and non-deterministic (README "Honest limitations"), so this asserts on
the majority, never on every run.

Gated behind its OWN env var, never RUN_LIVE_BEDROCK_TESTS:

    set -a && source .env && set +a
    RUN_LIVE_PLANNER_TESTS=1 LLM_PROVIDER=groq python3 -m pytest tests/test_live_planner.py -v -s

With LLM_PROVIDER=bedrock it is also skipped unless RUN_LIVE_BEDROCK_TESTS=1
is set too (real, billed AWS calls: 15 queries x 3 runs = 45 calls).
"""
import os
import time

_REAL_SLEEP = time.sleep  # conftest's autouse fixture globally no-ops time.sleep

import pytest

from agent_common import default_llm
from planner_agent import PlannerGraph

_PROVIDER = os.environ.get("LLM_PROVIDER", "groq").lower()

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("RUN_LIVE_PLANNER_TESTS") != "1",
        reason="live planner routing test disabled by default (real LLM calls); set RUN_LIVE_PLANNER_TESTS=1",
    ),
    pytest.mark.skipif(
        _PROVIDER == "bedrock" and os.environ.get("RUN_LIVE_BEDROCK_TESTS") != "1",
        reason="LLM_PROVIDER=bedrock bills AWS; also set RUN_LIVE_BEDROCK_TESTS=1 to opt in",
    ),
]

RUNS = 3
MAJORITY = 2

CASES = [
    ("notify the compliance officer about the structuring pattern on case 1", {"notification"}),
    ("alert the CCO that the wire transfer review is overdue", {"notification"}),
    ("send an urgent escalation page to the compliance manager about a HIPAA access log gap", {"notification"}),
    ("open a high priority BSA case for structuring on account 1234", {"case"}),
    ("close case 3, the investigation is finished", {"case"}),
    ("escalate case 2 to high priority", {"case"}),
    ("send an email to Jane about the Q3 numbers", {"email"}),
    ("check my inbox for messages from legal", {"email"}),
    ("what does 31 CFR 1010.311 say about currency transaction reports?", {"compliance"}),
    ("what are HIPAA's minimum necessary requirements for disclosures?", {"compliance"}),
    ("book a 30 minute meeting with Jane next Tuesday at 2pm", {"calendar"}),
    ("escalate case 4 to high priority and notify the CCO about it", {"case", "notification"}),
    ("email Jane the audit summary and also open a case for the missing SOX control evidence", {"email", "case"}),
    ("send Bob an email thanking him for the report", {"email"}),  # email, not notification
    ("page the compliance analyst about the missing access log", {"notification"}),  # notification, not email
]


class _FailureRecordingLLM:
    """Delegates to the real LLM but records whether the last call raised.
    PlannerGraph swallows LLM failures into a silent "compliance" fallback,
    so without this a rate limit (Groq 429) would look like a routing miss."""

    def __init__(self, llm):
        self._llm = llm
        self.model_id = llm.model_id
        self.failed = False

    def chat(self, *args, **kwargs):
        self.failed = False
        try:
            return self._llm.chat(*args, **kwargs)
        except Exception:
            self.failed = True
            raise


PACE_SECONDS = float(os.environ.get("LIVE_PLANNER_PACE_SECONDS", "3"))  # stay under Groq's per-minute token limit
INFRA_RETRIES = 3


@pytest.fixture(autouse=True)
def _real_sleep(monkeypatch):
    """Undo conftest's no-op sleep: this file needs real pacing and real
    retry backoff against a rate-limited live API."""
    monkeypatch.setattr("retry_utils.time.sleep", _REAL_SLEEP)


@pytest.fixture(scope="module")
def llm():
    return _FailureRecordingLLM(default_llm())


@pytest.fixture(scope="module")
def planner(llm):
    return PlannerGraph(llm=llm)


def _plan_once(planner, llm, query):
    """One planner run's agent set; waits and retries if the LLM call itself
    failed (rate limit/outage), skips the test if it keeps failing."""
    for attempt in range(INFRA_RETRIES):
        _REAL_SLEEP(PACE_SECONDS)
        agents = {t["agent"] for t in planner.handle(query).subtasks}
        if not llm.failed:
            return agents
        _REAL_SLEEP(15 * (attempt + 1))
    pytest.skip("LLM kept failing (rate limit/outage) — not a routing result")


@pytest.mark.parametrize("query,expected", CASES, ids=[c[0][:50] for c in CASES])
def test_live_planner_routes_majority_to_expected_agents(planner, llm, query, expected):
    hits = 0
    observed = []
    for _ in range(RUNS):
        agents = _plan_once(planner, llm, query)
        observed.append(sorted(agents))
        hits += agents == expected
    print(f"\n{hits}/{RUNS} correct for {query!r} (expected {sorted(expected)}): {observed}")
    assert hits >= MAJORITY, f"only {hits}/{RUNS} runs routed to {sorted(expected)}: {observed}"
