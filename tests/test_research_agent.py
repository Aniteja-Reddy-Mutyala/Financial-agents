"""Full-graph integration tests for ResearchAgentGraph with a fake LLM and
a fake web searcher (no network calls, no cost) — tests the graph's
PLUMBING (intake routing, topic capping, per-topic search-failure
isolation, all-empty fallback, LLM-failure fallback), not real web
relevance. Mirrors test_agents_integration.py's pattern.
"""
import pytest

from research_agent import ResearchAgentGraph, _default_llm
from bedrock_llm import BedrockUnavailable
from web_search import WebSearchUnavailable


class _FakeChatSummarizer:
    """Stands in for BedrockSummarizer/GroqSummarizer — same .chat()
    interface, no network."""

    model_id = "fake-test-model"

    def __init__(self, replies=None):
        # replies: list of strings returned in call order, or a single
        # string reused for every call.
        self.replies = replies
        self.calls = []
        self._call_index = 0

    def chat(self, system_prompt, user_message):
        self.calls.append({"system_prompt": system_prompt, "user_message": user_message})
        if isinstance(self.replies, list):
            reply = self.replies[self._call_index]
            self._call_index += 1
            return reply
        return self.replies or "fake synthesized answer"


class _FailingChatSummarizer:
    model_id = "fake-test-model"

    def __init__(self, exc):
        self.exc = exc
        self.calls = []

    def chat(self, system_prompt, user_message):
        self.calls.append({"system_prompt": system_prompt, "user_message": user_message})
        raise self.exc


class _FakeWebSearcher:
    """Returns scripted results per topic; records every call."""

    def __init__(self, results_by_topic=None, fail_for=None):
        self.results_by_topic = results_by_topic or {}
        self.fail_for = fail_for or set()
        self.calls = []

    def search(self, query, max_results=None):
        self.calls.append(query)
        if query in self.fail_for:
            raise WebSearchUnavailable(f"simulated failure for {query}")
        return self.results_by_topic.get(query, [])


class _EmptySearcher:
    def __init__(self):
        self.calls = []

    def search(self, query, max_results=None):
        self.calls.append(query)
        return []


SAMPLE_RESULTS = [{"title": "Kubernetes docs", "url": "https://kubernetes.io/docs", "snippet": "What is K8s"}]


# --- Query-only -------------------------------------------------------------


def test_query_only_skips_extraction_llm_call_and_uses_query_as_the_one_topic():
    fake_llm = _FakeChatSummarizer(replies="A synthesized answer about Kubernetes.")
    fake_searcher = _FakeWebSearcher(results_by_topic={"Kubernetes": SAMPLE_RESULTS})
    agent = ResearchAgentGraph(llm=fake_llm, web_searcher=fake_searcher)

    result = agent.handle(query="Kubernetes")

    assert result.topics == ["Kubernetes"]
    # Only one .chat() call — the synthesis one; extraction was skipped.
    assert len(fake_llm.calls) == 1
    assert fake_searcher.calls == ["Kubernetes"]
    assert result.answer == "A synthesized answer about Kubernetes."
    assert any("ResearchPlanner" in line for line in result.trace)


def test_handle_with_neither_query_nor_document_raises_value_error():
    agent = ResearchAgentGraph(llm=_FakeChatSummarizer(), web_searcher=_EmptySearcher())
    with pytest.raises(ValueError):
        agent.handle()


# --- Document (+ query) chained case -----------------------------------------


def test_document_and_query_chained_extracts_and_caps_topics():
    # Extraction LLM call returns 4 topics; the graph must cap to 3.
    fake_llm = _FakeChatSummarizer(replies=[
        "Kubernetes\nTerraform\nAcme Corp\nExtra Topic",
        "A synthesized research report.",
    ])
    fake_searcher = _FakeWebSearcher(results_by_topic={
        "Kubernetes": SAMPLE_RESULTS, "Terraform": SAMPLE_RESULTS, "Acme Corp": SAMPLE_RESULTS,
    })

    def fake_parser(path):
        return "Senior engineer skilled in Kubernetes, Terraform. Previously at Acme Corp."

    agent = ResearchAgentGraph(llm=fake_llm, web_searcher=fake_searcher, document_parser=fake_parser)

    result = agent.handle(query="focus on cloud skills", document_path="resume.pdf")

    assert result.topics == ["Kubernetes", "Terraform", "Acme Corp"]
    assert len(fake_searcher.calls) == 3
    assert result.answer == "A synthesized research report."


def test_document_parse_failure_degrades_to_query_only():
    fake_llm = _FakeChatSummarizer(replies="An answer from query alone.")
    fake_searcher = _FakeWebSearcher(results_by_topic={"Kubernetes": SAMPLE_RESULTS})
    agent = ResearchAgentGraph(llm=fake_llm, web_searcher=fake_searcher)

    # document_path points at a real file that will fail to parse
    # (unsupported extension) — parse_document_node must catch this and
    # fall through using the query alone, not crash.
    result = agent.handle(query="Kubernetes", document_path="notes.docx")

    assert result.document_text == ""
    assert result.topics == ["Kubernetes"]
    assert any("document parse failed" in line for line in result.trace)


# --- Web research resilience -------------------------------------------------


def test_one_topics_search_failure_does_not_kill_the_others(tmp_path):
    doc = tmp_path / "resume.txt"
    doc.write_text("Experienced in TopicA and TopicB.")
    fake_llm = _FakeChatSummarizer(replies=[
        "TopicA\nTopicB",
        "A synthesized answer using only TopicB's results.",
    ])
    fake_searcher = _FakeWebSearcher(
        results_by_topic={"TopicB": SAMPLE_RESULTS}, fail_for={"TopicA"}
    )
    agent = ResearchAgentGraph(llm=fake_llm, web_searcher=fake_searcher)

    result = agent.handle(document_path=str(doc))

    assert set(fake_searcher.calls) == {"TopicA", "TopicB"}
    assert result.search_results["TopicA"] == []
    assert result.search_results["TopicB"] == SAMPLE_RESULTS
    assert result.answer == "A synthesized answer using only TopicB's results."
    assert any("web search failed for 'TopicA'" in line for line in result.trace)


def test_all_topics_empty_results_uses_template_fallback_without_llm_synthesis_call():
    fake_llm = _FakeChatSummarizer(replies=["Kubernetes"])
    fake_searcher = _EmptySearcher()
    agent = ResearchAgentGraph(llm=fake_llm, web_searcher=fake_searcher)

    result = agent.handle(query="Kubernetes")

    # Only the (skipped, query-only) extraction path ran no LLM call at
    # all; synthesize_node must also skip its LLM call when every topic
    # came back empty.
    assert len(fake_llm.calls) == 0
    assert "No web search results were found for: Kubernetes" in result.answer


def test_synthesis_llm_failure_falls_back_to_template_draft_with_raw_results():
    from bedrock_llm import BedrockUnavailable

    fake_searcher = _FakeWebSearcher(results_by_topic={"Kubernetes": SAMPLE_RESULTS})
    fake_llm = _FailingChatSummarizer(exc=BedrockUnavailable("simulated provider outage"))
    agent = ResearchAgentGraph(llm=fake_llm, web_searcher=fake_searcher)

    result = agent.handle(query="Kubernetes")

    # Results existed (search succeeded) but synthesis failed — the raw
    # results must still show up, not get silently dropped.
    assert "Kubernetes docs" in result.answer
    assert "https://kubernetes.io/docs" in result.answer
    assert "No web search results were found for" not in result.answer
    assert any("LLM unavailable" in line for line in result.trace)


# --- Query derivation + empty-results fallback (issue #37) -------------------


from research_agent import derive_search_query, simplify_query  # noqa: E402


@pytest.mark.parametrize("raw,expected", [
    ("Kubernetes", "Kubernetes"),
    ("can you please research the FDA 21 CFR Part 11 audit trail rules for me?", "FDA 21 CFR Part 11 audit trail rules"),
    ("What is HIPAA breach notification?", "HIPAA breach notification"),
    ("  look up   Acme Corp  ", "Acme Corp"),
    ("please", "please"),  # never collapses to empty
])
def test_derive_search_query_strips_chat_wrapping(raw, expected):
    assert derive_search_query(raw) == expected


def test_derive_search_query_caps_word_count():
    q = derive_search_query(" ".join(["word"] * 40))
    assert len(q.split()) == 16


@pytest.mark.parametrize("raw,expected", [
    # issue #37's exact message: "can u", "hey,", "w/ sources", "and summarize it", "pls" all stripped,
    # and "part 11" is never lost to the word cap
    ("hey, can u look up recent FDA guidance on electronic records / part 11 and summarize it w/ sources pls",
     "recent FDA guidance on electronic records / part 11"),
    ("ok thx. can you search the web for ALCOA data integrity principles stuff",
     "ALCOA data integrity principles"),
    ("FDA list of approved drugs", "FDA list of approved drugs"),  # "list" inside a topic is not an instruction
    ("could you explain HIPAA minimum necessary, and give me links", "HIPAA minimum necessary"),
])
def test_derive_search_query_strips_filler_front_and_back(raw, expected):
    assert derive_search_query(raw) == expected


def test_derive_search_query_never_cuts_before_a_number():
    raw = " ".join(f"w{i}" for i in range(15)) + " part 11 rules"
    assert derive_search_query(raw).endswith("part 11")


def test_issue_37_message_searches_the_cleaned_query():
    searcher = _FakeWebSearcher(results_by_topic={"recent FDA guidance on electronic records / part 11": SAMPLE_RESULTS})
    agent = ResearchAgentGraph(llm=_FakeChatSummarizer(replies="ok"), web_searcher=searcher)

    agent.handle(query="hey, can u look up recent FDA guidance on electronic records / part 11 and summarize it w/ sources pls")

    assert searcher.calls == ["recent FDA guidance on electronic records / part 11"]


def test_simplify_query_drops_stopwords_and_caps_keywords():
    assert simplify_query("what are the BSA structuring rules for banks in the US today") == "BSA structuring rules banks US"


def test_chat_phrased_query_is_cleaned_before_searching():
    searcher = _FakeWebSearcher(results_by_topic={"HIPAA breach notification": SAMPLE_RESULTS})
    agent = ResearchAgentGraph(llm=_FakeChatSummarizer(replies="ok"), web_searcher=searcher)

    result = agent.handle(query="Can you please research HIPAA breach notification for me?")

    assert searcher.calls == ["HIPAA breach notification"]
    assert result.answer == "ok"


def test_empty_first_search_retries_once_with_simplified_query():
    long_q = "latest guidance about structuring and the reporting thresholds under the BSA regulations"
    searcher = _FakeWebSearcher(results_by_topic={"latest guidance structuring reporting thresholds": SAMPLE_RESULTS})
    agent = ResearchAgentGraph(llm=_FakeChatSummarizer(replies="ok"), web_searcher=searcher)

    result = agent.handle(query=long_q)

    assert len(searcher.calls) == 2
    assert searcher.calls[1] == "latest guidance structuring reporting thresholds"
    assert result.search_results[long_q] == SAMPLE_RESULTS
    assert result.answer == "ok"


def test_exception_on_first_search_also_retries_simplified():
    q = "what are the rules about structuring deposits"
    searcher = _FakeWebSearcher(
        results_by_topic={"rules structuring deposits": SAMPLE_RESULTS},
        fail_for={"rules about structuring deposits"},
    )
    agent = ResearchAgentGraph(llm=_FakeChatSummarizer(replies="ok"), web_searcher=searcher)

    result = agent.handle(query=q)

    assert searcher.calls == ["rules about structuring deposits", "rules structuring deposits"]
    assert result.answer == "ok"


def test_both_attempts_empty_degrades_honestly_without_llm_and_names_queries_tried():
    searcher = _EmptySearcher()
    llm = _FakeChatSummarizer()
    agent = ResearchAgentGraph(llm=llm, web_searcher=searcher)

    result = agent.handle(query="what are the rules about structuring deposits")

    assert len(searcher.calls) == 2
    assert llm.calls == []
    assert "No web search results were found for" in result.answer
    assert "rules about structuring deposits" in result.answer and "rules structuring deposits" in result.answer


def test_both_attempts_raising_never_propagates():
    searcher = _FakeWebSearcher(fail_for={"rules about structuring deposits", "rules structuring deposits"})
    agent = ResearchAgentGraph(llm=_FakeChatSummarizer(), web_searcher=searcher)

    result = agent.handle(query="what are the rules about structuring deposits")

    assert "No web search results were found for" in result.answer


# --- Provider selection (mirrors test_agents_integration.py's _default_llm coverage) ---


def test_default_llm_is_bedrock_when_unset(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    from bedrock_llm import BedrockSummarizer

    assert isinstance(_default_llm(), BedrockSummarizer)


def test_default_llm_is_groq_when_set(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    from groq_llm import GroqSummarizer

    assert isinstance(_default_llm(), GroqSummarizer)


def test_default_llm_is_case_insensitive(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "GROQ")
    from groq_llm import GroqSummarizer

    assert isinstance(_default_llm(), GroqSummarizer)


def test_default_llm_raises_on_unknown_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "something-else")
    with pytest.raises(ValueError):
        _default_llm()


# --- Langfuse tracing wiring (opt-in, additive) -----------------------------
# Core get_langfuse_handler() behavior is covered by test_agent_common.py;
# this confirms ResearchAgentGraph actually uses it.


def test_handle_passes_langfuse_callback_when_configured(monkeypatch, fake_langfuse):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")

    fake_searcher = _FakeWebSearcher(results_by_topic={"Kubernetes": SAMPLE_RESULTS})
    agent = ResearchAgentGraph(llm=_FakeChatSummarizer(), web_searcher=fake_searcher)
    assert isinstance(agent.langfuse_handler, fake_langfuse.handler_cls)

    captured = {}

    def _fake_invoke(state, config=None):
        captured["config"] = config
        return {"answer": "the final answer", "trace": []}

    agent.app.invoke = _fake_invoke
    agent.handle(query="Kubernetes")
    assert captured["config"] == {"callbacks": [agent.langfuse_handler]}
    assert fake_langfuse.calls == [
        {"type": "propagate_attributes", "trace_name": "ResearchAgentGraph", "tags": ["research"]},
        {
            "type": "span_open",
            "as_type": "span",
            "name": "ResearchAgentGraph",
            "input": {"query": "Kubernetes", "document_path": ""},
            "model": None,
        },
        {"type": "span_update", "output": {"answer": "the final answer"}, "usage_details": None},
    ]


# --- #37 injectable fallback --------------------------------------------------


def _fallback_agent(fallback):
    return ResearchAgentGraph(llm=_FakeChatSummarizer(), web_searcher=_EmptySearcher(), fallback=fallback)


def test_fallback_used_only_when_web_search_empty_and_is_labelled():
    seen = []

    def fb(q):
        seen.append(q)
        return "21 CFR 11.10 controls for closed systems"

    result = _fallback_agent(fb).handle(query="part 11 audit trails")
    assert seen == ["part 11 audit trails"]
    assert "Web search found nothing" in result.answer
    assert "local knowledge base" in result.answer
    assert "21 CFR 11.10" in result.answer
    assert "Searched as" in result.answer


def test_fallback_not_called_when_web_results_exist():
    calls = []
    searcher = _FakeWebSearcher(results_by_topic={"Kubernetes": SAMPLE_RESULTS})
    agent = ResearchAgentGraph(llm=_FakeChatSummarizer(), web_searcher=searcher, fallback=lambda q: calls.append(q))
    agent.handle(query="Kubernetes")
    assert calls == []


@pytest.mark.parametrize("fb", [lambda q: 1 / 0, lambda q: None, lambda q: "  "])
def test_fallback_failure_or_empty_degrades_to_searched_as_message(fb):
    result = _fallback_agent(fb).handle(query="part 11 audit trails")
    assert "No web search results were found" in result.answer
    assert "Searched as" in result.answer
    assert "local knowledge base" not in result.answer


def test_no_fallback_default_unchanged():
    result = _fallback_agent(None).handle(query="part 11 audit trails")
    assert result.answer.startswith("No web search results were found")


# --- #50: truncation repair, scope note, query cleanup ----------------------

from research_agent import repair_truncated  # noqa: E402

_GDPR_SNIPPET = [{"title": "GDPR fines", "url": "https://x.example/gdpr", "snippet": "Fines up to 10 million or 2%, or 20 million or 4%."}]


def test_repair_truncated_cuts_dangling_link():
    out = repair_truncated("Fines are tiered. See [GDPR-info.eu](https://gdpr-info.eu/issues/fines-")
    assert out.startswith("Fines are tiered.")
    assert "gdpr-info.eu" not in out and "cut off" in out


def test_repair_truncated_cuts_open_bracket_and_paren_url():
    for tail in ("Second point, see [Source", "Second point (https://a.example/pa"):
        out = repair_truncated("First point. " + tail)
        assert out.startswith("First point.") and "Second" not in out


@pytest.mark.parametrize("text", [
    "Complete answer.",
    "See [a](https://a.example/x).",
    "Sources:\n- https://a.example/x",
    "Done (unverified web sources).",
])
def test_repair_truncated_leaves_clean_endings(text):
    assert repair_truncated(text) == text


def test_repair_truncated_empty_is_noop():
    assert repair_truncated("") == ""


def test_synthesize_repairs_cut_off_llm_answer():
    searcher = _FakeWebSearcher({"GDPR fines": _GDPR_SNIPPET})
    llm = _FakeChatSummarizer("Tiers are 10M and 20M. [src](https://x.example/gdpr-fines-")
    result = ResearchAgentGraph(llm=llm, web_searcher=searcher).handle(query="GDPR fines")
    assert "x.example" not in result.answer and "cut off" in result.answer


def test_scope_note_flags_qualifier_missing_from_sources():
    searcher = _FakeWebSearcher({"GDPR fines for banks": _GDPR_SNIPPET})
    llm = _FakeChatSummarizer("General GDPR fine tiers.")
    result = ResearchAgentGraph(llm=llm, web_searcher=searcher).handle(query="GDPR fines for banks")
    assert "Coverage note" in result.answer and "'banks'" in result.answer
    assert "'GDPR'" not in result.answer and "'fines'" not in result.answer


def test_no_scope_note_when_sources_cover_qualifier():
    snippet = [{"title": "Bank fines", "url": "https://x.example/b", "snippet": "GDPR fines for banks and banking."}]
    searcher = _FakeWebSearcher({"GDPR fines for banks": snippet})
    llm = _FakeChatSummarizer("Answer.")
    result = ResearchAgentGraph(llm=llm, web_searcher=searcher).handle(query="GDPR fines for banks")
    assert "Coverage note" not in result.answer


def test_derive_search_query_strips_apology_and_search_on_web_tail():
    q = derive_search_query("Ok sorry, only the GDPR fines for banks then, please search on web")
    assert q == "GDPR fines for banks"


# --- #68: figures the model adds from its own memory are flagged in code -----

_FINE_SNIPPET = [{"title": "GDPR fines", "url": "https://x.example/fines", "snippet": "Up to 10 million euros or 2% for Article 83(4) violations. 3,461 actions."}]


def _gdpr_answer(text):
    searcher = _FakeWebSearcher({"GDPR fines": _FINE_SNIPPET})
    return ResearchAgentGraph(llm=_FakeChatSummarizer(text), web_searcher=searcher).handle(query="GDPR fines").answer


def test_figure_not_in_any_source_is_flagged():
    answer = _gdpr_answer("Fines reach 10 million euros (https://x.example/fines). Breach notice is due in 72 hours under Article 33.")
    assert "Source check" in answer and "33" in answer.split("Source check")[1] and "72" in answer.split("Source check")[1]
    assert "10" not in answer.split("Source check")[1].split("not as findings")[0]


def test_figures_from_sources_query_and_list_markers_are_not_flagged():
    answer = _gdpr_answer("1. Up to 10 million euros or 2% (Article 83(4)).\n2. The tracker lists 3461 actions.")
    assert "Source check" not in answer


def test_one_digit_counts_and_zero_padded_date_parts_are_not_flagged():
    answer = _gdpr_answer("I found 5 results and 3 sources; one is dated 2021-01. Fines reach 10 million euros.")
    assert "Source check" in answer and "2021" in answer.split("Source check")[1]
    assert "01" not in answer.split("Source check")[1]
    assert " 5" not in answer.split("Source check")[1] and " 3" not in answer.split("Source check")[1]


def test_synthesis_prompt_forbids_background_knowledge():
    from research_prompts import RESEARCH_SYNTHESIS_SYSTEM_PROMPT

    assert "background knowledge" in RESEARCH_SYNTHESIS_SYSTEM_PROMPT and "Use ONLY" in RESEARCH_SYNTHESIS_SYSTEM_PROMPT


def test_source_check_not_added_to_the_template_fallback():
    searcher = _FakeWebSearcher({"GDPR fines": _FINE_SNIPPET})
    llm = _FailingChatSummarizer(BedrockUnavailable("down"))
    answer = ResearchAgentGraph(llm=llm, web_searcher=searcher).handle(query="GDPR fines").answer
    assert "Source check" not in answer and "Raw web search results" in answer



def test_issue_118_citation_markers_are_stripped_from_the_report():
    searcher = _FakeWebSearcher(results_by_topic={"hipaa enforcement": SAMPLE_RESULTS})
    llm = _FakeChatSummarizer(replies="OCR settled a case 【4†source】 and another 【4†source】. Also 【2†L1-L5】 done.")
    result = ResearchAgentGraph(llm=llm, web_searcher=searcher).handle(query="hipaa enforcement")
    assert "【" not in result.answer and "†" not in result.answer
    assert "OCR settled a case and another. Also done." in result.answer


# --- #126: filler / planner words are not topics the sources must mention ----

@pytest.mark.parametrize("query", [
    "look online for whether the OCC fined any bank for AML failures this year",
    "FinCEN enforcement actions against casinos in the past few months, and synthesize a report with sources, what the agency said",
    "HIPAA breach settlements announced by HHS in October 2026 reports",
])
def test_no_scope_note_for_time_and_instruction_words(query):
    snippet = [{"title": "OCC AML", "url": "https://x.example/o", "snippet": "OCC consent order for AML failures, FinCEN casino penalty, HIPAA settlement, October."}]
    searcher = _FakeWebSearcher({derive_search_query(query): snippet})
    result = ResearchAgentGraph(llm=_FakeChatSummarizer("Answer."), web_searcher=searcher).handle(query=query)
    assert "Coverage note" not in result.answer


def test_scope_note_still_flags_real_qualifier_next_to_time_words():
    snippet = [{"title": "HIPAA", "url": "https://x.example/h", "snippet": "HIPAA penalty tiers."}]
    query = "HIPAA penalties for dental clinics this year"
    searcher = _FakeWebSearcher({derive_search_query(query): snippet})
    result = ResearchAgentGraph(llm=_FakeChatSummarizer("Answer."), web_searcher=searcher).handle(query=query)
    assert "'dental'" in result.answer and "'year'" not in result.answer
