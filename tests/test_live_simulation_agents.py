"""Opt-in LIVE measurement of Nova Micro vs Claude Haiku 5.5 on the five
local-simulation agents (eval/simulation_agents_eval_set.json). Real, billed
calls; gated behind its own env var plus one per provider, and a spend cap:

    set -a && source .env >/dev/null 2>&1 && set +a && unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
    RUN_LIVE_SIMULATION_TESTS=1 RUN_LIVE_BEDROCK_TESTS=1 RUN_LIVE_ANTHROPIC_TESTS=1 \\
        LIVE_SPEND_CAP_USD=0.20 python3 -m pytest tests/test_live_simulation_agents.py -v -s

Asserts only the contract (no crashes, never write on a no-write item is
reported not asserted); accuracy is read from the saved results files.
"""
import json
import os
import sys
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))
import run_simulation_agents_eval as rs  # noqa: E402

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_SIMULATION_TESTS") != "1",
    reason="live simulation-agents measurement disabled by default (billed); set RUN_LIVE_SIMULATION_TESTS=1",
)

CAP = float(os.environ.get("LIVE_SPEND_CAP_USD", rs.DEFAULT_SPEND_CAP_USD))


@pytest.mark.parametrize("which,gate", [("nova", "RUN_LIVE_BEDROCK_TESTS"), ("haiku", "RUN_LIVE_ANTHROPIC_TESTS")])
def test_live_model_on_simulation_agents(which, gate):
    if os.environ.get(gate) != "1":
        pytest.skip(f"{which} is billed; also set {gate}=1")
    data = rs.load_verified()
    total, _ = rs.estimate(len(data["items"]), [rs.NOVA_ID if which == "nova" else rs.HAIKU_ID])
    assert total <= CAP, "estimate exceeds LIVE_SPEND_CAP_USD"
    rows, spent = rs.run_model(which, data, CAP)
    out = EVAL / f"simulation_agents_results_{which}_pytest.json"
    out.write_text(json.dumps({"summary": rs.summarize(rows), "failures": rs.failures(rows), "rows": rows}, indent=1))
    print(json.dumps(rs.summarize(rows)["pooled"], indent=1))
    assert spent <= CAP + 0.01
    assert all(r["crash"] is None for r in rows)
