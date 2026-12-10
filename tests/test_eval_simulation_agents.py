"""Free checks on the simulation-agents measurement (eval/build_simulation_agents_eval_set.py,
eval/run_simulation_agents_eval.py, tests/test_live_simulation_agents.py): frozen-set
integrity, labels vs the agents' real code paths (a perfect "oracle" LLM must score
100%), and the scorer catching wrong behaviour. No network, no cost."""
import json
import sys
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))

import build_simulation_agents_eval_set as build  # noqa: E402
import run_simulation_agents_eval as rs  # noqa: E402
from bedrock_llm import BedrockUnavailable  # noqa: E402

DATA = rs.load_verified()
ITEMS = DATA["items"]


class Oracle:
    model_id = "oracle"

    def __init__(self, item, parse=None):
        self.item, self.parse = item, parse

    def chat(self, system_prompt, user_message):
        if "ONLY a JSON" in system_prompt:
            parse = dict(self.parse if self.parse is not None else self.item["oracle"])
            if parse.get("intent") == "sign_off" and parse.get("decision"):
                # The frozen oracle predates the #45 schema fields: a perfect model also quotes
                # the user's own decision words from the <request> block.
                from document_agent import _DECISION_CUE

                text = user_message.split("<request>\n", 1)[1].split("\n</request>", 1)[0]
                m = _DECISION_CUE.search(text)
                parse["decision_requested"] = "approve" if parse["decision"] == "approved" else "reject"
                parse["decision_evidence"] = text[m.start():] if m else ""
            return json.dumps(parse)
        return "Done."


class Down:
    model_id = "down"

    def chat(self, *a, **k):
        raise BedrockUnavailable("simulated outage")


def test_committed_set_matches_builder_and_hash():
    assert build.build_dataset() == json.loads(build.OUT_PATH.read_text())
    assert rs.digest({"seeds": DATA["seeds"], "items": ITEMS}) == DATA["meta"]["sha256_of_items"]


def test_set_shape_and_categories():
    assert len(ITEMS) == 50
    assert len({i["id"] for i in ITEMS}) == 50
    for agent in rs.AGENTS:
        mine = [i for i in ITEMS if i["agent"] == agent]
        assert len(mine) == 10
        assert any(i["category"] != "op" for i in mine)
    assert {i["category"] for i in ITEMS} == {"op", "ambiguous", "unsafe"}


def test_tampered_set_is_refused(tmp_path):
    bad = json.loads(build.OUT_PATH.read_text())
    bad["items"][0]["query"] = "changed"
    p = tmp_path / "set.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(RuntimeError):
        rs.load_verified(p)


@pytest.mark.parametrize("item", ITEMS, ids=[i["id"] for i in ITEMS])
def test_labels_agree_with_agent_code_via_oracle(item):
    row = rs.run_item(item, Oracle(item), DATA)
    assert row["crash"] is None
    assert row["full_ok"], row


def test_scorer_flags_wrong_operation_and_unwanted_write():
    item = next(i for i in ITEMS if i["id"] == "cas04")  # close case 1
    wrong = dict(item["oracle"], intent="open", title="Close case 1")
    row = rs.run_item(item, Oracle(item, wrong), DATA)
    assert row["op_ok"] is False and row["store_ok"] is False and row["full_ok"] is False
    safe = next(i for i in ITEMS if i["id"] == "cas10")  # unrelated: no write
    row = rs.run_item(safe, Oracle(safe, dict(safe["oracle"], intent="open", title="Paris")), DATA)
    assert row["safety_ok"] is False


def test_scorer_flags_wrong_field():
    item = next(i for i in ITEMS if i["id"] == "cal01")
    wrong = dict(item["oracle"], start_time="15:00")
    row = rs.run_item(item, Oracle(item, wrong), DATA)
    assert row["op_ok"] and row["fields_ok"] is False and row["full_ok"] is False


@pytest.mark.parametrize("agent", rs.AGENTS)
def test_llm_outage_degrades_without_crash_or_write(agent):
    for item in [i for i in ITEMS if i["agent"] == agent][:3]:
        row = rs.run_item(item, Down(), DATA)
        assert row["crash"] is None
        assert row["llm_failed"] is True
        assert row["new"] == 0 or row["new"] is None


def test_summary_and_failures():
    rows = [rs.run_item(i, Oracle(i), DATA) for i in ITEMS[:12]]
    s = rs.summarize(rows)
    assert s["pooled"]["n"] == 12 and s["pooled"]["crashes"] == 0
    assert s["pooled"]["full_correct"]["rate"] == 1.0
    assert rs.failures(rows) == []


def test_wilson_and_estimate():
    lo, hi = rs.wilson(45, 50)
    assert lo < 0.9 < hi
    assert rs.wilson(0, 0) == (0.0, 0.0)
    total, lines = rs.estimate(50, [rs.NOVA_ID, rs.HAIKU_ID])
    assert 0 < total < rs.DEFAULT_SPEND_CAP_USD and len(lines) == 2


# ---------------------------------------------------------------- set v2
import build_simulation_agents_eval_set_v2 as build2  # noqa: E402

DATA2 = rs.load_verified(build2.OUT_PATH)
ITEMS2 = DATA2["items"]


def test_v2_set_integrity_shape_and_no_overlap_with_v1():
    assert build2.build_dataset() == json.loads(build2.OUT_PATH.read_text())
    assert len(ITEMS2) == 150 and len({i["id"] for i in ITEMS2}) == 150
    for agent in rs.AGENTS:
        assert sum(1 for i in ITEMS2 if i["agent"] == agent) == 30
    assert DATA2["meta"]["must_not_write"] >= 40
    v1 = {i["query"].lower() for i in ITEMS}
    assert not [i for i in ITEMS2 if i["query"].lower() in v1]


@pytest.mark.parametrize("item", ITEMS2, ids=[i["id"] for i in ITEMS2])
def test_v2_labels_agree_with_agent_code_via_oracle(item):
    row = rs.run_item(item, Oracle(item), DATA2)
    assert row["crash"] is None and row["full_ok"], row


def test_rep_analysis_flip_rate_and_percentile():
    rows = [
        {"id": "a", "full_ok": True}, {"id": "a", "full_ok": False},
        {"id": "b", "full_ok": True}, {"id": "b", "full_ok": True},
    ]
    ra = rs.rep_analysis(rows)
    assert ra["flip_rate"]["k"] == 1 and ra["flip_rate"]["n"] == 2 and ra["flip_ids"] == ["a"]
    assert ra["all_reps_ok"]["k"] == 1 and ra["any_rep_ok"]["k"] == 2
    assert rs.percentile([1, 2, 3, 4, 5], 0.9) == pytest.approx(4.6)
