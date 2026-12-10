"""Issue #55: a case list/search on an account must not be narrowed by a stray
case id (M1), a topic word the user never said (M2), a priority nobody named
(M3) or a status the Planner added (M4). Mocked LLM, temp store, no network."""
import json

import pytest

from case_agent import CaseAgentGraph, _validated_topic
from case_store import CaseStore
from planner_agent import PlannerGraph, _strip_unstated_status
from record_query import is_list_or_account_task
from subtask_schema import resolve_subtask_task

_SEED = [
    ("Structuring pattern on account 5521", "high", "open"),
    ("Wire transfers to shell company on account 7781", "high", "open"),
    ("Crypto mixer exposure on acct 5521", "medium", "open"),
    ("Unusual cash deposits on account 1234", "medium", "open"),
    ("HIPAA access log anomaly for Q3", "low", "open"),
    ("Sanctions screening hit on account 9090", "high", "open"),
    ("Old closed matter on account 5521", "low", "closed"),
]


@pytest.fixture
def store(tmp_path):
    st = CaseStore(tmp_path / "cases.json")
    for title, prio, status in _SEED:
        c = st.create_case(title, "", "bsa_aml", prio)
        if status != "open":
            st.update_case(c["id"], status=status)
    return st


class _Llm:
    model_id = "fake"

    def __init__(self, **parse):
        self.parse = {"intent": "search", "case_id": None, "title": "", "description": "", "domain": "",
                      "priority": "", "status": "", "note": "", "query": "", "topic": ""}
        self.parse.update(parse)

    def chat(self, system, msg):
        return "ok" if "Parsed request" in msg else json.dumps(self.parse)


def _ids(store, request, original_query=None, **parse):
    r = CaseAgentGraph(llm=_Llm(**parse), case_store=store).handle(request, original_query=original_query)
    return sorted(c["id"] for c in (r.result or {}).get("cases", []))


# --- M1: a stray case number never turns an account search into a lookup -----

@pytest.mark.parametrize("request_text", [
    "show me the cases on account 5521 (regarding case 1)",
    "find all cases for account 5521 (cases #3 and #1)",
    "get the cases on account 5521 (regarding case 99)",
])
def test_m1_account_request_with_a_case_number_hint_searches_the_account(store, request_text):
    assert _ids(store, request_text, query="5521") == [1, 3, 7]


def test_m1_control_plain_case_lookup_still_reads_only_that_case(store):
    # no LLM call at all for this one
    r = CaseAgentGraph(llm=_Llm(), case_store=store).handle("show me case 3")
    assert [c["id"] for c in r.result["cases"]] == [3]


@pytest.mark.parametrize("task,expected", [
    ("show me the cases on account 5521", True),
    ("list open cases", True),
    ("search existing cases for TEST-ACCT-9999", True),
    ("show me case 3", False),
    ("update case 3: make it high priority", False),
    ("escalate the case for account 5521", False),
])
def test_m1_helper(task, expected):
    assert is_list_or_account_task(task) is expected


def test_m1_orchestrator_never_appends_a_case_id_to_a_case_list(monkeypatch):
    from orchestrator_agent import _structured_case_entity_fallback, _with_case_number

    hist = [{"query": "q", "answer": "Opened case #7.", "case_id": 7}]
    task = "list the cases on account 5521"
    assert _with_case_number(task, [], hist, "case") == task
    marked = task + "\n\n[prior turn's result]\nOpened case #7."
    assert _structured_case_entity_fallback({"agent": "case", "task": task}, marked, hist) == marked
    # a real follow-up that needs the id still gets it
    assert _with_case_number("add a note about it", [], hist, "case").endswith("(regarding case 7)")


def test_m1_structured_entity_ref_not_appended_to_case_list():
    sub = {"agent": "case", "task": "show me the cases on account 5521", "entity_ref": {"entity_type": "case", "entity_id": 1},
           "content_source": {"kind": "self"}}
    assert resolve_subtask_task(sub, 0, [], []) == sub["task"]
    keep = {"agent": "case", "task": "add a note to that case", "entity_ref": {"entity_type": "case", "entity_id": 1},
            "content_source": {"kind": "self"}}
    assert resolve_subtask_task(keep, 0, [], []).endswith("(regarding case 1)")


# --- M2: the account comes from the request; a topic must be the user's own --

def test_m2_model_query_with_an_extra_word_does_not_narrow(store):
    assert _ids(store, "show me the cases on account 5521", query="5521 structuring") == [1, 3, 7]


def test_m2_invented_topic_is_dropped(store):
    # the task the case agent sees mentions structuring (Planner), the user's own message does not
    ids = _ids(
        store, "search existing cases for account 5521 (the account from the structuring question)",
        original_query="and any cases for the same account?", query="5521 structuring",
    )
    assert ids == [1, 3, 7]


def test_m2_genuine_topic_still_narrows(store):
    q = "show me the structuring cases on account 5521"
    assert _ids(store, q, original_query=q, query="account 5521 structuring") == [1]
    assert _ids(store, q, query="5521 structuring") == [1]  # no orchestrator: request is the user's text


def test_m2_topic_from_another_part_of_the_message_is_dropped(store):
    ids = _ids(
        store, "list the cases on account 5521",
        original_query="list the cases on account 5521, and what does BSA say about structuring?",
        query="5521 structuring",
    )
    assert ids == [1, 3, 7]


@pytest.mark.parametrize("topic", [None, "", 5, ["structuring"], "a b c d e f g", "<x>"])
def test_m2_malformed_topic_degrades_to_account_only(topic):
    assert _validated_topic(topic, "cases on account 5521", "cases on account 5521") == ""


# --- M3: no priority named -> no priority filter ------------------------------

def test_m3_hallucinated_priority_is_dropped(store):
    assert _ids(store, "any cases for the same account 5521?", query="5521", priority="medium") == [1, 3, 7]


def test_m3_list_with_hallucinated_priority_is_dropped(store):
    r = CaseAgentGraph(llm=_Llm(intent="list", priority="high"), case_store=store).handle("list all cases")
    assert r.parsed["priority"] is None and r.result["total"] == 7


def test_m3_named_priority_still_filters(store):
    assert _ids(store, "show me the high priority cases on account 5521", query="5521", priority="high") == [1]
    # loose wording the cues don't pick a level for keeps the model's value
    assert _ids(store, "show me my most important cases on account 5521", query="5521", priority="high") == [1]


# --- M4: the Planner may not add a status the user did not say ---------------

@pytest.mark.parametrize("query,reply,expected", [
    ("and any cases for the same account?", "case: list open cases for account 5521",
     "list cases for account 5521"),
    ("and any cases for the same account?", "case: search existing closed tickets for account 5521",
     "search existing tickets for account 5521"),
    ("and any cases for the same account?", "case: show all active high priority cases on account 5521",
     "show all high priority cases on account 5521"),
    # the user said open: kept
    ("and are there open cases for it?", "case: list open cases for account 5521", "list open cases for account 5521"),
    ("any cases still pending on that account?", "case: list open cases for account 5521", "list open cases for account 5521"),
    # writes and non-lists are never touched
    ("open a case for lost laptop", "case: open a case for a lost laptop", "open a case for a lost laptop"),
    ("add a note to the case", "case: update case 1: add a note on the open cases", "update case 1: add a note on the open cases"),
])
def test_m4_planner_status_word_only_kept_if_user_said_it(query, reply, expected):
    plan = PlannerGraph(llm=_Llm_chat(reply)).handle(query).subtasks
    assert plan[0]["task"] == expected


def test_m4_history_open_does_not_leak_in():
    hist = [{"query": "list the open cases on account 5521", "answer": "Open cases: #1, #3."}]
    plan = PlannerGraph(llm=_Llm_chat("case: list open cases for account 5521")).handle(
        "and any cases for the same account?", history=hist
    ).subtasks
    assert plan[0]["task"] == "list cases for account 5521"


def test_m4_other_agents_untouched_and_never_raises():
    subs = [{"agent": "compliance", "task": "list open cases of structuring"}, {"agent": "case", "task": None}]
    assert _strip_unstated_status(subs, "anything") == subs


class _Llm_chat:
    model_id = "fake"

    def __init__(self, reply):
        self.reply = reply

    def chat(self, system, msg):
        return self.reply
