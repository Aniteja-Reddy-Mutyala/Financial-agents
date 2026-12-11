"""GitHub #25: the Planner may say a bank compliance question is about the bank's own SAR filing (`bsa_topic` =
"sar_filing") or about who may be told about / given a SAR or exchanging suspect information ("info_sharing"), after
quoting the user's own words as `bsa_evidence`, on both the structured path and the default free-text path
(' | sar_filing | <quote>'). Code trusts it only when the quote is in the user's message, and only lets it replace the
small classifier's label when that label is another bank BSA intent (the classifier swaps these two topics on
filing-mechanics questions that never say "SAR"). Without a valid tag nothing changes. Free: fake LLMs, no network."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents import ComplianceAgentGraph, bsa_topic_intent, classify_intent_node
from orchestrator_agent import OrchestratorGraph
from orchestrator_prompts import INFO_SHARING_DESC, PLANNER_SYSTEM_PROMPT, SAR_FILING_DESC
from planner_agent import _parse_plan_ex, split_planner_suffix
from structured_planner_prompts import STRUCTURED_PLANNER_SYSTEM_PROMPT
from subtask_schema import parse_structured_plan, validated_bsa_topic

Q = "No suspect has been identified yet. Can we postpone submitting and for how long?"  # no SAR word in it


def _label(name, **kw):
    return {"intent": name, "has_signal": True, "description": "d", "confidence": 0.5, **kw}


class _Clf:
    def __init__(self, name="info_sharing"):
        self.name = name

    def predict(self, q):
        return _label(self.name)


def _parse(**kw):
    subs, err = parse_structured_plan(json.dumps([{"agent": "compliance", "task": "t", **kw}]), ["compliance"])
    assert err is None
    return subs[0]


# ---- schema field (structured path) ----

def test_parse_keeps_the_topic_and_validation_checks_the_quote():
    s = _parse(bsa_evidence="postpone submitting", bsa_topic="SAR_Filing")
    assert (s["bsa_topic"], s["bsa_evidence"]) == ("sar_filing", "postpone submitting")
    assert validated_bsa_topic(s, Q) == "sar_filing"


@pytest.mark.parametrize("sub", [
    {"bsa_topic": "sar_filing", "bsa_evidence": "delay the SAR by a month"},  # quote not in the user's words
    {"bsa_topic": "sar_filing", "bsa_evidence": "  "},
    {"bsa_topic": "sar_filing", "bsa_evidence": 5},
    {"bsa_topic": "sar_filing", "bsa_evidence": "yet"},                       # too short to mean anything
    {"bsa_topic": "sar_filing"},
    {"bsa_topic": ["sar_filing"], "bsa_evidence": "postpone submitting"},
    {"bsa_topic": "other", "bsa_evidence": "postpone submitting"},            # "other" = no opinion
    {"bsa_topic": "ctr_filing", "bsa_evidence": "postpone submitting"},       # unknown value
    {"bsa_topic": None, "bsa_evidence": "postpone submitting"},
    None,
    "sar_filing",
])
def test_untrusted_or_malformed_field_gives_no_topic(sub):
    assert validated_bsa_topic(sub, Q) is None
    assert validated_bsa_topic(sub, None) is None


def test_malformed_field_in_a_plan_does_not_break_parsing():
    s = _parse(bsa_evidence=["x"], bsa_topic={"a": 1})
    assert "bsa_topic" not in s and "bsa_evidence" not in s


def test_field_is_only_read_on_compliance_elements():
    subs, err = parse_structured_plan(json.dumps([{"agent": "research", "task": "t", "bsa_topic": "sar_filing",
                                                   "bsa_evidence": "postpone submitting"}]), ["research"])
    assert "bsa_topic" not in subs[0]


def test_both_prompts_describe_the_field():
    for prompt in (PLANNER_SYSTEM_PROMPT, STRUCTURED_PLANNER_SYSTEM_PROMPT):
        assert SAR_FILING_DESC in prompt and INFO_SHARING_DESC in prompt
        assert "sar_filing" in prompt and "info_sharing" in prompt
    assert "bsa_evidence" in STRUCTURED_PLANNER_SYSTEM_PROMPT and "bsa_topic" in STRUCTURED_PLANNER_SYSTEM_PROMPT


# ---- default free-text path ----

def test_free_text_tag_is_split_off_the_task_and_kept_as_typed_fields():
    subs, _ = _parse_plan_ex("compliance: can a bank postpone submitting | sar_filing | postpone submitting",
                             ["compliance"], Q)
    assert subs == [{"agent": "compliance", "task": "can a bank postpone submitting",
                     "bsa_topic": "sar_filing", "bsa_evidence": "postpone submitting"}]


def test_free_text_tag_combines_with_the_other_suffixes_in_any_order():
    t, f = split_planner_suffix("task | sar_filing | postpone submitting | context_quote | none | needs_context | no")
    assert t == "task"
    assert f == {"bsa_topic": "sar_filing", "bsa_evidence": "postpone submitting",
                 "needs_context": "no", "context_evidence": "none"}
    t, f = split_planner_suffix("task | needs_context | no | sar_filing | postpone submitting")
    assert f["bsa_topic"] == "sar_filing" and "fact_kind" not in f


def test_free_text_bsa_and_fact_tags_are_separate_families():
    t, f = split_planner_suffix("task | security_rule | keep patient data safe | info_sharing | share with a peer bank")
    assert f["fact_kind"] == "security_rule" and f["bsa_topic"] == "info_sharing"


@pytest.mark.parametrize("task", ["task | sar_filing", "task | sar_filing |", "x | info_sharing |   ",
                                  "task | sar_filing | a | sar_filing | b"])  # missing quote / duplicate label
def test_free_text_partial_or_duplicate_tag_is_left_alone(task):
    assert split_planner_suffix(task) == (task, {})


def test_free_text_none_value_means_no_tag():
    assert split_planner_suffix("task | sar_filing | none") == ("task", {})


def test_free_text_later_real_quote_wins():
    _, f = split_planner_suffix("task | sar_filing | a long first quote | info_sharing | the second quote")
    assert (f["bsa_topic"], f["bsa_evidence"]) == ("info_sharing", "the second quote")


def test_free_text_tag_is_only_read_on_compliance_lines():
    subs, _ = _parse_plan_ex("research: look up filing | sar_filing | filing", ["compliance", "research"], "x")
    assert subs == [{"agent": "research", "task": "look up filing | sar_filing | filing"}]


# ---- the override itself ----

@pytest.mark.parametrize("label", ["sar_filing", "info_sharing", "ctr_filing", "recordkeeping", "aml_program"])
@pytest.mark.parametrize("topic", ["sar_filing", "info_sharing"])
def test_topic_replaces_any_bank_bsa_label(label, topic):
    assert bsa_topic_intent(label, topic, None) == topic
    assert bsa_topic_intent(label, topic, "bsa") == topic  # naming BSA/AML/SAR is the topic's own regime


@pytest.mark.parametrize("label", ["hipaa_privacy_security", "fda_e_records", "sox_internal_controls"])
def test_other_domain_labels_are_never_replaced(label):
    assert bsa_topic_intent(label, "sar_filing", None) == label


@pytest.mark.parametrize("regime", ["sox", "hipaa", "fda"])
def test_another_named_regime_blocks_the_override(regime):
    assert bsa_topic_intent("info_sharing", "sar_filing", regime) == "info_sharing"


@pytest.mark.parametrize("topic", [None, "", "other", "ctr_filing", 3, ["sar_filing"]])
def test_no_or_unknown_topic_keeps_the_label(topic):
    assert bsa_topic_intent("info_sharing", topic, None) == "info_sharing"


def test_override_never_raises():
    assert bsa_topic_intent(None, "sar_filing", None) is None
    assert bsa_topic_intent({}, "sar_filing", None) == {}


def test_classify_node_applies_the_validated_topic_and_traces_it():
    out = classify_intent_node({"query": Q, "trace": [], "bsa_topic": "sar_filing"}, intent_clf=_Clf("info_sharing"))
    assert out["intent"]["intent"] == "sar_filing"
    assert any("bsa_topic=sar_filing" in line for line in out["trace"])


def test_classify_node_without_a_topic_is_unchanged():
    out = classify_intent_node({"query": Q, "trace": []}, intent_clf=_Clf("info_sharing"))
    assert out["intent"]["intent"] == "info_sharing"
    assert not any("bsa_topic" in line for line in out["trace"])


def test_classify_node_does_not_override_a_non_bsa_label():
    q = "Can a hospital hold the report until the patient consents?"
    out = classify_intent_node({"query": q, "trace": [], "bsa_topic": "sar_filing"}, intent_clf=_Clf("hipaa_privacy_security"))
    assert out["intent"]["intent"] == "hipaa_privacy_security"


def test_classify_node_other_regime_named_keeps_the_regime_anchor():
    q = "Under SOX, how long do we keep the report we filed?"
    out = classify_intent_node({"query": q, "trace": [], "bsa_topic": "sar_filing"}, intent_clf=_Clf("recordkeeping"))
    assert out["intent"]["intent"] == "sox_internal_controls"


def test_handle_passes_only_a_known_topic_to_the_graph():
    seen = {}

    class _App:
        def invoke(self, init, config=None):
            seen.update(init)
            return {"answer": "ok", "trace": []}

    g = ComplianceAgentGraph.__new__(ComplianceAgentGraph)
    g.app, g.langfuse_handler = _App(), None
    g.handle(Q, bsa_topic="info_sharing")
    assert seen["bsa_topic"] == "info_sharing"
    for bad in ("made_up", "other", None, 3):
        seen.clear()
        g.handle(Q, bsa_topic=bad)
        assert "bsa_topic" not in seen


# ---- orchestrator hand-off ----

class _Chat:
    model_id = "fake"

    def __init__(self, plan):
        self.plan, self.n = plan, 0

    def chat(self, system_prompt, user_message):
        self.n += 1
        return self.plan if self.n == 1 else "VALID"


class _Rec:
    def __init__(self):
        self.topics = []
        self.trace = []

    def handle(self, query, bsa_topic=None):
        self.topics.append(bsa_topic)
        return SimpleNamespace(answer="ok", trace=[])


def _dispatch(plan, user):
    rec = _Rec()
    res = OrchestratorGraph(llm=_Chat(plan), agents={"compliance": rec}).handle(user)
    return rec.topics, res


def test_orchestrator_passes_a_topic_whose_quote_is_in_the_users_words():
    topics, res = _dispatch("compliance: postponing a bank filing | sar_filing | postpone submitting", Q)
    assert topics == ["sar_filing"]
    assert any("planner bsa_topic=sar_filing" in line for line in res.trace)


def test_orchestrator_drops_a_topic_with_an_invented_quote():
    topics, res = _dispatch("compliance: postponing a bank filing | sar_filing | delay the SAR by a month", Q)
    assert topics == [None]
    assert any("ignored planner bsa_topic" in line for line in res.trace)


def test_orchestrator_without_a_tag_passes_nothing():
    topics, _ = _dispatch("compliance: postponing a bank filing", Q)
    assert topics == [None]


def test_agent_that_does_not_take_the_kwarg_is_not_given_it():
    class _Old:
        def handle(self, query):
            return SimpleNamespace(answer="ok", trace=[])

    res = OrchestratorGraph(llm=_Chat("compliance: postponing | sar_filing | postpone submitting"),
                            agents={"compliance": _Old()}).handle(Q)
    assert "ok" in res.answer


# ---- eval runner pieces (offline) ----

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))


def test_planner_field_runner_final_intents_uses_the_validated_tag():
    import run_sar_info_planner_field as runner

    class _Res:
        used_fallback = False
        planner_failed = False
        subtasks = [{"agent": "compliance", "task": "can a bank postpone filing",
                     "bsa_topic": "sar_filing", "bsa_evidence": "postpone submitting"}]

    rec = runner.final_intents(_Clf("info_sharing"), Q, _Res)
    assert (rec["clf"], rec["tag"], rec["wide"]) == ("info_sharing", "sar_filing", "sar_filing")
    _Res.subtasks = [{"agent": "compliance", "task": "t", "bsa_topic": "sar_filing", "bsa_evidence": "invented quote here"}]
    rec = runner.final_intents(_Clf("info_sharing"), Q, _Res)
    assert rec["tag"] is None and rec["wide"] == "info_sharing" and rec["claimed"] == "sar_filing"
    _Res.subtasks = [{"agent": "research", "task": "t"}]
    assert runner.final_intents(_Clf("info_sharing"), Q, _Res)["clf"] is None


def test_planner_field_runner_controls_are_deterministic_and_disjoint_from_the_boundary_sets():
    import run_sar_info_planner_field as runner

    a, b = runner.load_controls(), runner.load_controls()
    assert a == b and len(a) == 30
    boundary = {c["q"].strip().lower() for n in runner.BOUNDARY_SETS for c in runner.load_boundary(n)}
    assert not boundary & {c["q"].strip().lower() for c in a}
