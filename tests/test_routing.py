"""Unit tests for the compliance gate (verifier_node + route_after_verify +
escalate_node) and retriever_node's raw/augmented-query merge. These operate
on hand-built state dicts and fake retrievers, so they run with no
network/AWS calls and exercise the logic directly rather than relying on
retrieval happening to produce (or not produce) particular scores.
"""
import pytest

from agents import (
    MIN_SCORE,
    NO_PAD_INTENTS,
    _unique_evidence,
    escalate_node,
    planner_node,
    retriever_node,
    route_after_verify,
    verifier_node,
)
from bedrock_embeddings import BedrockEmbeddingUnavailable


def _evidence(source_id, score, title="Some section", text="Some regulatory text."):
    return {"chunk_id": f"{source_id}#0", "source_id": source_id, "title": title, "text": text, "score": score}


def _base_state(evidence):
    return {
        "query": "do we need to file a SAR",
        "intent": {"intent": "sar_filing", "description": "SAR filing obligations", "confidence": 0.9},
        "plan": {"retrieval_query": "do we need to file a SAR", "top_k": 3},
        "evidence": evidence,
        "trace": [],
    }


# --- verifier_node: grounding decision --------------------------------------


def test_grounded_when_evidence_clears_threshold():
    state = _base_state([_evidence("31 CFR 1020.320", MIN_SCORE + 0.1)])
    update = verifier_node(state)
    assert update["verification"]["grounded"] is True
    assert update["verification"]["citations"] == ["31 CFR 1020.320"]
    assert any("grounded=True" in line for line in update["trace"])


def test_not_grounded_with_no_evidence():
    state = _base_state([])
    update = verifier_node(state)
    assert update["verification"]["grounded"] is False
    assert update["verification"]["citations"] == []
    assert "escalate" in update["verification"]["reason"]


def test_not_grounded_when_all_scores_below_threshold():
    state = _base_state(
        [_evidence("31 CFR 1020.320", MIN_SCORE - 0.01), _evidence("31 CFR 1010.311", 0.0)]
    )
    update = verifier_node(state)
    assert update["verification"]["grounded"] is False
    assert update["verification"]["citations"] == []


def test_grounded_exactly_at_threshold_boundary():
    # MIN_SCORE itself should count as clearing the bar (>=, not >).
    state = _base_state([_evidence("31 CFR 1020.320", MIN_SCORE)])
    update = verifier_node(state)
    assert update["verification"]["grounded"] is True


def test_mixed_scores_keep_only_strong_evidence_as_citations():
    state = _base_state(
        [
            _evidence("31 CFR 1020.320", MIN_SCORE + 0.2),
            _evidence("31 CFR 1010.311", MIN_SCORE - 0.05),  # below bar, excluded
        ]
    )
    update = verifier_node(state)
    assert update["verification"]["grounded"] is True
    assert update["verification"]["citations"] == ["31 CFR 1020.320"]


def test_duplicate_source_ids_are_deduplicated_in_order():
    state = _base_state(
        [
            _evidence("31 CFR 1020.320", 0.5),
            _evidence("31 CFR 1020.320", 0.4),  # same section, different chunk
            _evidence("31 CFR 1010.311", 0.3),
        ]
    )
    update = verifier_node(state)
    assert update["verification"]["citations"] == ["31 CFR 1020.320", "31 CFR 1010.311"]


# --- route_after_verify: the conditional edge --------------------------------


def test_route_to_summarize_when_grounded():
    state = {"verification": {"grounded": True, "citations": ["31 CFR 1020.320"]}}
    assert route_after_verify(state) == "summarize"


def test_route_to_escalate_when_not_grounded():
    state = {"verification": {"grounded": False, "citations": []}}
    assert route_after_verify(state) == "escalate"


# --- escalate_node: the ungrounded branch (LLM, never given evidence) ------


class _FakeEscalateSummarizer:
    model_id = "fake-test-model"

    def __init__(self, reply="Hi! Ask me about BSA/AML, FDA, HIPAA, or SOX."):
        self.reply = reply
        self.calls = []

    def respond_ungrounded(self, query):
        self.calls.append(query)
        return self.reply


class _FailingEscalateSummarizer:
    model_id = "fake-test-model"

    def respond_ungrounded(self, query):
        from bedrock_llm import BedrockUnavailable

        raise BedrockUnavailable("simulated provider outage")


def test_escalate_node_returns_llm_reply():
    state = _base_state([])
    state["verification"] = {"grounded": False, "citations": [], "reason": "no evidence"}
    fake = _FakeEscalateSummarizer(reply="Hello! Ask me about BSA/AML, FDA, HIPAA, or SOX.")
    update = escalate_node(state, llm=fake)
    assert update["answer"] == "Hello! Ask me about BSA/AML, FDA, HIPAA, or SOX."
    assert fake.calls == ["do we need to file a SAR"]  # the query, nothing else
    assert any("generated ungrounded reply" in line for line in update["trace"])


def test_escalate_node_falls_back_to_static_warning_when_llm_unavailable():
    state = _base_state([])
    state["verification"] = {"grounded": False, "citations": [], "reason": "no evidence"}
    update = escalate_node(state, llm=_FailingEscalateSummarizer())
    assert "⚠️" in update["answer"]
    assert "human compliance officer" in update["answer"]
    assert "Citations:" not in update["answer"]
    assert any("LLM unavailable" in line for line in update["trace"])


# --- _unique_evidence: feeds the Summarizer ---------------------------------


def test_unique_evidence_filters_to_citations_only():
    state = _base_state(
        [
            _evidence("31 CFR 1020.320", 0.5),
            _evidence("31 CFR 1020.320", 0.4),  # dup, should collapse to one
            _evidence("31 CFR 1010.311", MIN_SCORE - 0.05),  # below bar
        ]
    )
    state["verification"] = {"grounded": True, "citations": ["31 CFR 1020.320"], "reason": "ok"}
    evidence = _unique_evidence(state)
    assert [e["source_id"] for e in evidence] == ["31 CFR 1020.320"]


def test_unique_evidence_empty_when_no_citations():
    state = _base_state([_evidence("31 CFR 1020.320", 0.5)])
    state["verification"] = {"grounded": False, "citations": [], "reason": "none"}
    assert _unique_evidence(state) == []


# --- retriever_node: merging raw-query + intent-augmented-query hits -------


class _ScriptedRetriever:
    """Returns different canned hits depending on which query string it's
    asked to search, so we can test the merge logic deterministically
    without depending on the real TF-IDF corpus or the intent classifier."""

    def __init__(self, by_query):
        self.by_query = by_query

    def search(self, query, top_k=3, **_bias):
        return self.by_query.get(query, [])[:top_k]


def test_retriever_node_merges_raw_and_augmented_hits():
    # A wrong/low-confidence intent can make the augmented query surface a
    # section the raw query never would (and vice versa). Both should be
    # considered, deduplicated by source_id, best score kept.
    raw_only = _evidence("31 CFR 1020.320", 0.40)
    augmented_only = _evidence("17 CFR 229.308", 0.17)
    shared_raw_score = _evidence("31 CFR 1010.540", 0.39)
    shared_augmented_score = _evidence("31 CFR 1010.540", 0.25)  # same section, lower score

    retriever = _ScriptedRetriever(
        {
            "raw query": [raw_only, shared_raw_score],
            "raw query SOX description": [shared_augmented_score, augmented_only],
        }
    )
    state = {
        "query": "raw query",
        "plan": {"retrieval_query": "raw query SOX description", "top_k": 3},
        "trace": [],
    }
    result = retriever_node(state, retriever=retriever)
    hits = result["evidence"]

    source_ids = [h["source_id"] for h in hits]
    assert len(source_ids) == len(set(source_ids)), "no section should appear twice"
    assert "31 CFR 1020.320" in source_ids  # raw-only hit must survive
    assert "17 CFR 229.308" in source_ids  # augmented-only hit also kept (not discarded)

    # The duplicated section keeps its higher (raw-query) score, not the
    # lower augmented-query one.
    merged_1010_540 = next(h for h in hits if h["source_id"] == "31 CFR 1010.540")
    assert merged_1010_540["score"] == 0.39


def test_retriever_node_respects_top_k_after_merging():
    hits_by_query = {
        "q": [_evidence(f"31 CFR {i}", 1.0 - i / 10) for i in range(5)],
        "q aug": [_evidence(f"45 CFR {i}", 0.9 - i / 10) for i in range(5)],
    }
    retriever = _ScriptedRetriever(hits_by_query)
    state = {"query": "q", "plan": {"retrieval_query": "q aug", "top_k": 3}, "trace": []}
    result = retriever_node(state, retriever=retriever)
    assert len(result["evidence"]) == 3


def test_retriever_node_skips_redundant_search_when_planner_did_not_pad():
    # Regression guard for the has_signal fix: when planner_node decides
    # NOT to pad (because the classifier had zero real vocabulary
    # overlap), plan["retrieval_query"] equals state["query"] exactly.
    # retriever_node must not spend a second (identical, wasted) Bedrock
    # embedding call searching the same string twice.
    search_calls = []

    class _CountingRetriever:
        def search(self, query, top_k=3, **_bias):
            search_calls.append(query)
            return [_evidence("31 CFR 1010.100", 0.15)]

    state = {"query": "same query", "plan": {"retrieval_query": "same query", "top_k": 3}, "trace": []}
    result = retriever_node(state, retriever=_CountingRetriever())

    assert search_calls == ["same query"]  # searched exactly once, not twice
    assert len(result["evidence"]) == 1


def test_retriever_node_degrades_to_no_evidence_when_embedding_unavailable():
    # embed_query (bedrock_embeddings.py) already retries internally before
    # raising BedrockEmbeddingUnavailable — once that's exhausted, this must
    # not crash the graph. Zero evidence flows into verifier_node exactly
    # like a real "nothing matched" result, which routes to escalate_node's
    # existing LLM-or-static fallback instead of a traceback reaching the UI.
    class _FailingRetriever:
        def search(self, query, top_k=3, **_bias):
            raise BedrockEmbeddingUnavailable("simulated: retries exhausted")

    state = {"query": "do we need to file a SAR?", "plan": {"retrieval_query": "do we need to file a SAR?", "top_k": 3}, "trace": []}
    result = retriever_node(state, retriever=_FailingRetriever())

    assert result["evidence"] == []
    assert any("embedding unavailable" in line for line in result["trace"])

    grounded = verifier_node({**state, "evidence": result["evidence"]})
    assert grounded["verification"]["grounded"] is False


# --- planner_node: has_signal gates whether the query gets padded ----------


def test_planner_pads_query_when_classifier_has_signal():
    state = {
        "query": "do we need to file a SAR",
        "intent": {"intent": "sar_filing", "description": "SAR filing obligations", "has_signal": True},
        "trace": [],
    }
    result = planner_node(state)
    assert result["plan"]["retrieval_query"] == "do we need to file a SAR SAR filing obligations"


def test_planner_does_not_pad_query_when_classifier_has_no_signal():
    # The real-world case this closes: a genuinely off-topic query (e.g.
    # "what's the best pizza topping in Chicago") shares zero vocabulary
    # with the classifier's tiny training set, so its top "intent" is
    # statistical noise — padding the retrieval query with that noise's
    # description was artificially inflating the retrieval score for
    # whatever domain the model happened to guess, regardless of the
    # query's actual topic. See README's "Honest limitations" for the
    # measured before/after scores.
    state = {
        "query": "what's the best pizza topping in Chicago",
        "intent": {"intent": "sox_internal_controls", "description": "Sarbanes-Oxley...", "has_signal": False},
        "trace": [],
    }
    result = planner_node(state)
    assert result["plan"]["retrieval_query"] == state["query"]


# --- planner_node: NO_PAD_INTENTS override has_signal for broad intents ---


@pytest.mark.parametrize("intent", sorted(NO_PAD_INTENTS))
def test_planner_does_not_pad_broad_multi_topic_intents_even_with_signal(intent):
    # GitHub issue #1: fda_e_records's and hipaa_privacy_security's single
    # fixed description can't represent all of their sub-topics, so padding
    # with it skewed retrieval toward whichever sub-topic the description's
    # wording favors (e.g. signatures) even for a real, on-topic, clearly
    # classified question about a different sub-topic (e.g. audit trails).
    # has_signal=True here proves the override applies regardless of
    # classifier confidence/signal, not just as a special case of it.
    state = {
        "query": "does our electronic record system need an audit trail",
        "intent": {"intent": intent, "description": "some broad description", "has_signal": True},
        "trace": [],
    }
    result = planner_node(state)
    assert result["plan"]["retrieval_query"] == state["query"]


def test_planner_still_pads_non_broad_intents_with_signal():
    # Regression guard: the NO_PAD_INTENTS override must not swallow the
    # normal padding path for every other intent.
    state = {
        "query": "do we need to file a SAR",
        "intent": {"intent": "sar_filing", "description": "SAR filing obligations", "has_signal": True},
        "trace": [],
    }
    result = planner_node(state)
    assert result["plan"]["retrieval_query"] == "do we need to file a SAR SAR filing obligations"


# --- soft retrieval bias (domain boost / non-bank demotion) ----------------


def _bias_state(intent, query, has_signal=True):
    return {
        "query": query,
        "intent": {"intent": intent, "description": "d", "has_signal": has_signal},
        "trace": [],
    }


def test_planner_prefers_fda_part_11_sections_for_fda_intent():
    plan = planner_node(_bias_state("fda_e_records", "audit trail requirements"))["plan"]
    assert plan["prefer"] == ("21 CFR 11.",)


def test_planner_prefers_matching_cfr_title_for_each_intent():
    from agents import INTENT_DOMAIN_PREFIXES
    from classifier import LABEL_DESCRIPTIONS

    assert set(INTENT_DOMAIN_PREFIXES) == set(LABEL_DESCRIPTIONS)
    assert planner_node(_bias_state("hipaa_privacy_security", "q"))["plan"]["prefer"] == ("45 CFR",)
    assert planner_node(_bias_state("sox_internal_controls", "q"))["plan"]["prefer"] == ("17 CFR", "29 CFR 1980")


def test_planner_applies_no_bias_without_signal():
    plan = planner_node(_bias_state("fda_e_records", "pizza", has_signal=False))["plan"]
    assert plan["prefer"] == () and plan["demote"] == ()


def test_planner_demotes_nonbank_sections_for_bank_ctr_question():
    plan = planner_node(_bias_state("ctr_filing", "what is the CTR threshold for a deposit"))["plan"]
    assert "31 CFR 1010.330" in plan["demote"] and "31 CFR 1010.331" in plan["demote"]


def test_planner_keeps_nonbank_sections_when_query_is_about_trade_or_business():
    plan = planner_node(_bias_state("ctr_filing", "Form 8300 for cash received in a trade or business"))["plan"]
    assert plan["demote"] == ()


def test_planner_never_demotes_for_non_bsa_intent():
    assert planner_node(_bias_state("fda_e_records", "q"))["plan"]["demote"] == ()


def test_retriever_node_passes_bias_to_both_searches():
    seen = []

    class _R:
        def search(self, query, top_k=3, prefer=(), demote=()):
            seen.append((query, prefer, demote))
            return [_evidence("21 CFR 11.10", 0.5)]

    plan = {"retrieval_query": "q padded", "top_k": 3, "prefer": ("21 CFR 11.",), "demote": ("x",)}
    retriever_node({"query": "q", "plan": plan, "trace": []}, retriever=_R())
    assert seen == [("q", ("21 CFR 11.",), ("x",)), ("q padded", ("21 CFR 11.",), ("x",))]


# --- citation footer: only sections the answer actually references ---------


def test_cited_in_answer_matches_section_numbers_with_boundaries():
    from agents import _cited_in_answer

    ids = ["31 CFR 1010.311", "31 CFR 1010.330", "21 CFR 11.10", "21 CFR 11.100", "17 CFR 240.13a-14", "17 CFR 240.13a-1"]
    ans = "Under 31 CFR 1010.311 and § 11.100, plus 240.13a-14(a) applies."
    assert _cited_in_answer(ans, ids) == ["31 CFR 1010.311", "21 CFR 11.100", "17 CFR 240.13a-14"]


def test_summarizer_footer_lists_only_referenced_citations_and_updates_verification():
    from agents import summarizer_node

    class _LLM:
        model_id = "fake"

        def summarize(self, **_):
            return "A CTR is required under 31 CFR 1010.311."

    ev = [_evidence("31 CFR 1010.311", 0.6), _evidence("31 CFR 1010.330", 0.5)]
    state = {
        "query": "q",
        "intent": {"intent": "ctr_filing", "description": "d", "confidence": 0.5},
        "evidence": ev,
        "verification": {"grounded": True, "citations": ["31 CFR 1010.311", "31 CFR 1010.330"], "reason": ""},
        "trace": [],
    }
    out = summarizer_node(state, llm=_LLM())
    assert out["answer"].endswith("Citations: 31 CFR 1010.311")
    assert out["verification"]["citations"] == ["31 CFR 1010.311"]
    assert out["verification"]["retrieved_citations"] == ["31 CFR 1010.311", "31 CFR 1010.330"]
    assert out["verification"]["grounded"] is True


def test_summarizer_footer_falls_back_to_all_retrieved_when_none_referenced():
    from agents import summarizer_node

    class _LLM:
        model_id = "fake"

        def summarize(self, **_):
            return "No section numbers mentioned here."

    state = {
        "query": "q",
        "intent": {"intent": "ctr_filing", "description": "d", "confidence": 0.5},
        "evidence": [_evidence("31 CFR 1010.311", 0.6), _evidence("31 CFR 1010.330", 0.5)],
        "verification": {"grounded": True, "citations": ["31 CFR 1010.311", "31 CFR 1010.330"], "reason": ""},
        "trace": [],
    }
    out = summarizer_node(state, llm=_LLM())
    assert out["answer"].endswith("Citations: 31 CFR 1010.311, 31 CFR 1010.330")


def test_template_fallback_still_lists_every_retrieved_citation():
    from agents import SummarizerUnavailable, summarizer_node

    class _Down:
        model_id = "fake"

        def summarize(self, **_):
            raise SummarizerUnavailable[0]("down")

    state = {
        "query": "q",
        "intent": {"intent": "ctr_filing", "description": "d", "confidence": 0.5},
        "evidence": [_evidence("31 CFR 1010.311", 0.6), _evidence("31 CFR 1010.330", 0.5)],
        "verification": {"grounded": True, "citations": ["31 CFR 1010.311", "31 CFR 1010.330"], "reason": ""},
        "trace": [],
    }
    out = summarizer_node(state, llm=_Down())
    assert "Citations: 31 CFR 1010.311, 31 CFR 1010.330" in out["answer"]
    assert "verification" not in out


# --- answer prompt: applicability + numeric comparison ---------------------


def test_system_prompt_has_applicability_and_numeric_comparison_rules():
    from llm_prompts import SYSTEM_PROMPT

    assert "non-bank" in SYSTEM_PROMPT
    assert "strictly greater" in SYSTEM_PROMPT


def test_system_prompt_has_worked_amount_example_and_verified_hint_rule():
    from llm_prompts import SYSTEM_PROMPT

    assert "$10,500 and $15,000 ARE" in SYSTEM_PROMPT
    assert "Computed amount check" in SYSTEM_PROMPT and "Clarification" in SYSTEM_PROMPT


# --- GitHub #30 / #35 -------------------------------------------------------
import pytest  # noqa: E402

from agents import (  # noqa: E402
    ComplianceAgentGraph as _CAG,
    escalate_node as _escalate_node,
    is_context_free_followup,
    route_after_classify as _route,
    strip_invented_context,
)


@pytest.mark.parametrize("answer,expected_absent", [
    ("SARs are kept five years, and the other records you mentioned, like payment orders, too.", "you mentioned"),
    ("Based on the passages you provided, keep them five years.", "you provided"),
    ("As you said, retention is five years.", "As you said"),
    ("Retention applies to the documents that you shared with me.", "you shared"),
])
def test_strip_invented_context_removes_unsupported_claims(answer, expected_absent):
    out = strip_invented_context("how long do we need to keep them", answer)
    assert expected_absent not in out and out


def test_strip_invented_context_keeps_text_when_user_did_say_it():
    ans = "As you mentioned, the records you provided are kept five years."
    assert strip_invented_context("about the records I mentioned earlier", ans) == ans


def test_strip_invented_context_never_raises():
    assert strip_invented_context(None, None) is None


@pytest.mark.parametrize("q,expected", [
    ("how long do we need to keep them", True),
    ("what about those?", True),
    ("how long do we need to keep SAR records", False),
    ("does HIPAA require us to keep them", False),
    ("is it over 10,000", False),
])
def test_context_free_followup_detection(q, expected):
    assert is_context_free_followup(q) is expected
    assert (_route({"query": q}) == "clarify") is expected


def test_followup_gets_clarification_without_llm_or_retrieval():
    class _Boom:
        def search(self, *a, **k):
            raise AssertionError("retrieval must not run")

    class _LLM:
        model_id = "x"

        def summarize(self, **k):
            raise AssertionError

        def respond_ungrounded(self, q):
            raise AssertionError

    res = _CAG(llm=_LLM(), retriever=_Boom()).handle("how long do we need to keep them")
    assert "which" in res.answer.lower() and "BSA" in res.answer


class _ScriptedLLM:
    model_id = "fake"

    def __init__(self):
        self.ungrounded_calls = 0

    def summarize(self, query, intent_description, evidence):
        return "As you mentioned, GDPR requires 72 hours. Based on the passages you provided, retention is 5 years."

    def respond_ungrounded(self, q):
        self.ungrounded_calls += 1
        return "GDPR requires notification within 72 hours."


def _state_for(q):
    return {"query": q, "intent": {"description": "d", "confidence": 0.1, "intent": "x", "has_signal": False}, "trace": []}


def test_mixed_gdpr_recipe_query_ungrounded_is_static_with_scope_note():
    llm = _ScriptedLLM()
    out = _escalate_node(_state_for("what does GDPR say about retention and also give me a recipe for lasagna"), llm=llm)
    assert llm.ungrounded_calls == 0  # no LLM answer from memory
    assert "GDPR" in out["answer"] and "non-compliance" in out["answer"]
    assert "72 hours" not in out["answer"]


@pytest.mark.parametrize("q", ["what are SOC 2 requirements and a poem", "PCI DSS and CCPA breach rules"])
def test_other_out_of_scope_regimes_get_note_ungrounded(q):
    out = _escalate_node(_state_for(q), llm=_ScriptedLLM())
    assert out["answer"].startswith("Note: not covered")


def test_summarizer_strips_invented_context_and_keeps_scope_note():
    from agents import summarizer_node

    st = _state_for("what does GDPR say about retention and also give me a recipe for lasagna")
    st["evidence"] = [{"source_id": "31 CFR 1010.430", "title": "t", "text": "x", "score": 0.6}]
    st["verification"] = {"grounded": True, "citations": ["31 CFR 1010.430"]}
    ans = summarizer_node(st, llm=_ScriptedLLM())["answer"]
    assert ans.startswith("Note: not covered") and "you mentioned" not in ans and "you provided" not in ans


@pytest.mark.parametrize("q,fires", [
    ("does HIPAA require us to keep a log of who accessed patient records?", True),
    ("do we need an audit trail for access to PHI", True),
    ("what must a HIPAA privacy notice contain", False),
    ("can a patient get a copy of their records", False),
])
def test_access_log_cue_adds_audit_controls_extra_query(q, fires):
    from agents import ACCESS_LOG_QUERY, planner_node

    st = {"query": q, "intent": {"intent": "hipaa_privacy_security", "description": "d", "confidence": 0.5, "has_signal": True}, "trace": []}
    plan = planner_node(st)["plan"]
    assert (plan["extra_query"] == ACCESS_LOG_QUERY) is fires
    assert plan["top_k"] == (5 if fires else 3)
