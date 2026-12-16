"""Full-graph integration tests for CaseAgentGraph with a fake LLM and a
real CaseStore on a tmp_path file (no network calls, no AWS cost, never
the real data/cases.json) — tests the graph's PLUMBING (intent routing,
parse-failure/synthesize-failure fallbacks, store-failure fallbacks),
not real NL understanding. Mirrors test_email_agent.py's pattern.
"""
import json

import pytest

from case_agent import CaseAgentGraph, _default_llm
from case_store import CaseStore


class _FakeChatSummarizer:
    """Stands in for BedrockSummarizer/GroqSummarizer — same .chat()
    interface, no network."""

    model_id = "fake-test-model"

    def __init__(self, replies=None):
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


def _parse_reply(intent, **fields):
    base = {
        "intent": intent,
        "case_id": None,
        "title": "",
        "description": "",
        "domain": "other",
        "priority": "",
        "status": "",
        "note": "",
        "query": "",
    }
    base.update(fields)
    return json.dumps(base)


@pytest.fixture
def store(tmp_path):
    return CaseStore(tmp_path / "cases.json")


# --- Open --------------------------------------------------------------


def test_open_creates_case(store):
    reply = _parse_reply("open", title="Structuring on acct 1234", domain="bsa_aml", priority="high")
    fake_llm = _FakeChatSummarizer(replies=[reply, "Opened it."])
    agent = CaseAgentGraph(llm=fake_llm, case_store=store)

    result = agent.handle("open a high priority BSA case for structuring on account 1234")

    assert result.result["opened_case"]["domain"] == "bsa_aml"
    assert store.list_cases()[0]["priority"] == "high"
    assert result.answer == "Opened it."


def test_open_defaults_priority_to_medium_and_unknown_domain_to_other(store):
    reply = _parse_reply("open", title="Something", domain="not-a-domain", priority="")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), case_store=store)

    result = agent.handle("open a case")

    assert result.result["opened_case"]["priority"] == "medium"
    assert result.result["opened_case"]["domain"] == "other"


def test_open_without_title_gives_guidance_not_generic_error(store):
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[_parse_reply("open", title="  ")]), case_store=store)

    result = agent.handle("how can i add a case")

    assert result.answer.startswith("To add a case, tell me a title")
    assert "couldn't understand" not in result.answer
    assert "{" not in result.answer and "intent" not in result.answer
    assert any("parse error (" in line and "no title" in line for line in result.trace)
    assert result.status == "failed"
    assert store.list_cases() == []


# --- Update --------------------------------------------------------------


def test_update_changes_status_and_adds_note(store):
    case = store.create_case("Case A")
    reply = _parse_reply("update", case_id=case["id"], status="escalated", note="Referred to officer")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Escalated."]), case_store=store)

    result = agent.handle("escalate case 1, note it was referred to the officer")

    assert result.result["updated_case"]["status"] == "escalated"
    assert store.get_case(case["id"])["notes"][0]["text"] == "Referred to officer"


def test_update_accepts_string_case_id(store):
    case = store.create_case("Case A")
    reply = _parse_reply("update", case_id=str(case["id"]), status="closed")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Closed."]), case_store=store)

    agent.handle("close case 1")

    assert store.get_case(case["id"])["status"] == "closed"


def test_update_unknown_case_id_is_explained_not_a_store_error(store):
    reply = _parse_reply("update", case_id=42, status="closed")
    fake_llm = _FakeChatSummarizer(replies=[reply, "No such case."])
    agent = CaseAgentGraph(llm=fake_llm, case_store=store)

    result = agent.handle("close case 42")

    assert "rejected" in result.result
    assert len(fake_llm.calls) == 2  # reached synthesize
    assert "couldn't reach" not in result.answer


def test_update_rejected_template_fallback_names_the_problem(store):
    from groq_llm import GroqUnavailable

    class _FirstOkThenFailing:
        model_id = "fake-test-model"

        def __init__(self):
            self.calls = 0

        def chat(self, system_prompt, user_message):
            self.calls += 1
            if self.calls == 1:
                return _parse_reply("update", case_id=42, status="closed")
            raise GroqUnavailable("simulated outage")

    result = CaseAgentGraph(llm=_FirstOkThenFailing(), case_store=store).handle("close case 42")

    assert "Couldn't update that case" in result.answer
    assert "42" in result.answer


@pytest.mark.parametrize(
    "reply",
    [
        _parse_reply("update", status="closed"),  # no case id
        _parse_reply("update", case_id=1),  # nothing to change
        _parse_reply("update", case_id=1, status="archived"),  # invalid status only -> nothing valid to change
    ],
)
def test_update_unactionable_parse_uses_static_fallback(store, reply):
    store.create_case("Case A")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply]), case_store=store)

    result = agent.handle("update something")

    assert "couldn't understand" in result.answer
    assert store.get_case(1)["status"] == "open"


# --- Search --------------------------------------------------------------


def test_search_returns_matching_cases(store):
    store.create_case("Structuring pattern")
    reply = _parse_reply("search", query="structuring")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Found it."]), case_store=store)

    result = agent.handle("search cases for structuring")

    assert result.result["cases"][0]["title"] == "Structuring pattern"


def test_search_no_match_returns_empty_list(store):
    reply = _parse_reply("search", query="nonexistent")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Nothing."]), case_store=store)

    assert agent.handle("search cases for nonexistent").result["cases"] == []


# --- List -----------------------------------------------------------------


def test_list_filters_by_status(store):
    a = store.create_case("A")
    store.create_case("B")
    store.update_case(a["id"], status="closed")
    reply = _parse_reply("list", status="open")
    fake_llm = _FakeChatSummarizer(replies=[reply, "Here."])
    agent = CaseAgentGraph(llm=fake_llm, case_store=store)

    result = agent.handle("list open cases")

    assert [c["title"] for c in result.result["cases"]] == ["B"]
    assert len(fake_llm.calls) == 2


def test_list_invalid_status_is_ignored_not_an_error(store):
    store.create_case("A")
    reply = _parse_reply("list", status="bogus")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Here."]), case_store=store)

    result = agent.handle("list cases")

    assert len(result.result["cases"]) == 1


# --- Parse failure ----------------------------------------------------------


def test_parse_failure_on_llm_unavailable_uses_static_fallback(store):
    from bedrock_llm import BedrockUnavailable

    fake_llm = _FailingChatSummarizer(exc=BedrockUnavailable("simulated provider outage"))
    agent = CaseAgentGraph(llm=fake_llm, case_store=store)

    result = agent.handle("open a case")

    assert "couldn't understand" in result.answer
    assert len(fake_llm.calls) == 1
    assert any("parse failed" in line for line in result.trace)


@pytest.mark.parametrize("reply", ["not json at all", json.dumps({"intent": "delete_everything"}), "[1, 2]", "null"])
def test_parse_failure_on_bad_reply_uses_static_fallback(store, reply):
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply]), case_store=store)

    assert "couldn't understand" in agent.handle("do something").answer


def test_none_intent_and_hidden_raw_error_case(store):
    # Regression: the parse prompt offers "none" for non-requests (a
    # mis-parsed "!!!" used to be guessed into a real intent), it must land
    # on the friendly static reply, and the raw parse error (which embeds
    # the parsed dict) must be in the trace only, never the answer.
    fake_llm = _FakeChatSummarizer(replies=[json.dumps({"intent": "none"})])
    agent = CaseAgentGraph(llm=fake_llm, case_store=store)

    result = agent.handle("!!!")

    assert "couldn't understand" in result.answer
    assert "reason" not in result.answer and "{" not in result.answer
    assert any("parse error (" in line and "none" in line for line in result.trace)
    assert len(fake_llm.calls) == 1  # never reached synthesize
    assert '"none"' in fake_llm.calls[0]["system_prompt"]


# --- Help intent -------------------------------------------------------------


@pytest.mark.parametrize("query", ["How can i add a case", "what can you do with cases"])
def test_help_intent_returns_usage_message_without_llm_or_store(store, query):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("help")])
    agent = CaseAgentGraph(llm=fake_llm, case_store=store)

    result = agent.handle(query)

    assert result.status == "ok"
    for word in ("Open a case", "Update a case", "Search cases", "List cases"):
        assert word in result.answer
    assert "open a high priority BSA case for structuring on account 1234" in result.answer
    assert "couldn't understand" not in result.answer
    assert len(fake_llm.calls) == 1  # parse only, no synthesize call
    assert store.list_cases() == []
    assert result.case_id is None


def test_help_never_touches_the_store(tmp_path):
    class _ExplodingStore:
        def __getattr__(self, name):
            raise AssertionError(f"store.{name} touched on help")

    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[_parse_reply("help")]), case_store=_ExplodingStore())
    assert agent.handle("how do I open a case").status == "ok"


def test_parse_prompt_names_help_and_every_valid_intent():
    from case_agent import VALID_INTENTS
    from case_prompts import PARSE_REQUEST_SYSTEM_PROMPT

    assert '"help"' in PARSE_REQUEST_SYSTEM_PROMPT
    for intent in VALID_INTENTS:
        assert f'"{intent}"' in PARSE_REQUEST_SYSTEM_PROMPT


@pytest.mark.parametrize("text", ["asdf", "hello", "???"])
def test_none_intent_still_gets_generic_reply_not_help(store, text):
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[json.dumps({"intent": "none"})]), case_store=store)
    result = agent.handle(text)
    assert "couldn't understand" in result.answer
    assert result.status == "failed"


# --- Synthesize failure ------------------------------------------------------


def test_synthesize_llm_failure_falls_back_to_template_for_open_and_list(store):
    from groq_llm import GroqUnavailable

    class _ParseThenFail:
        model_id = "fake-test-model"

        def __init__(self, parse_reply):
            self.parse_reply = parse_reply
            self.calls = 0

        def chat(self, system_prompt, user_message):
            self.calls += 1
            if self.calls == 1:
                return self.parse_reply
            raise GroqUnavailable("simulated outage")

    opened = CaseAgentGraph(
        llm=_ParseThenFail(_parse_reply("open", title="Structuring", domain="bsa_aml", priority="high")),
        case_store=store,
    ).handle("open a case")
    assert "Opened case #1: 'Structuring'" in opened.answer
    assert "Local demo case tracker" in opened.answer
    assert any("LLM unavailable" in line for line in opened.trace)

    listed = CaseAgentGraph(llm=_ParseThenFail(_parse_reply("list")), case_store=store).handle("list cases")
    assert "#1 [open, high, bsa_aml] Structuring" in listed.answer


# --- Store failure -----------------------------------------------------------


@pytest.mark.parametrize(
    "reply, method",
    [
        (_parse_reply("open", title="A"), "create_case"),
        (_parse_reply("update", case_id=1, status="closed"), "update_case"),
        (_parse_reply("search", query="a"), "search_cases"),
        (_parse_reply("list"), "list_cases"),
    ],
)
def test_store_oserror_falls_back_to_static_answer(store, monkeypatch, reply, method):
    def _broken(*args, **kwargs):
        raise OSError("simulated disk error")

    monkeypatch.setattr(store, method, _broken)
    fake_llm = _FakeChatSummarizer(replies=[reply])
    agent = CaseAgentGraph(llm=fake_llm, case_store=store)

    result = agent.handle("close case 1, open a case, search cases")  # wording backs each parse (#72)

    assert "couldn't reach the local case tracker" in result.answer
    assert len(fake_llm.calls) == 1  # never reached synthesize


@pytest.mark.parametrize(
    "reply",
    [
        _parse_reply("open", title="A"),
        _parse_reply("update", case_id=1, status="closed"),
        _parse_reply("search", query="a"),
        _parse_reply("list"),
    ],
)
def test_corrupted_store_file_falls_back_to_static_answer(tmp_path, reply):
    store_path = tmp_path / "cases.json"
    store_path.write_text("{not valid json!!!")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply]), case_store=CaseStore(store_path))

    result = agent.handle("close case 1, open a case, search cases")

    assert "couldn't reach the local case tracker" in result.answer
    assert any("case store unavailable" in line for line in result.trace)


# --- Provider selection (mirrors test_email_agent.py's _default_llm coverage) ---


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


def test_handle_passes_langfuse_callback_when_configured(monkeypatch, fake_langfuse, store):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")

    agent = CaseAgentGraph(llm=_FakeChatSummarizer(), case_store=store)
    assert isinstance(agent.langfuse_handler, fake_langfuse.handler_cls)

    captured = {}

    def _fake_invoke(state, config=None):
        captured["config"] = config
        return {"answer": "the final answer", "trace": []}

    agent.app.invoke = _fake_invoke
    agent.handle("open something")
    assert captured["config"] == {"callbacks": [agent.langfuse_handler]}
    assert fake_langfuse.calls == [
        {"type": "propagate_attributes", "trace_name": "CaseAgentGraph", "tags": ["case"]},
        {
            "type": "span_open",
            "as_type": "span",
            "name": "CaseAgentGraph",
            "input": {"request": "open something"},
            "model": None,
        },
        {"type": "span_update", "output": {"answer": "the final answer"}, "usage_details": None},
    ]


# --- Synthesis input hygiene (regression from live Bedrock testing) ----------


@pytest.mark.parametrize(
    "intent, fields",
    [
        ("list", {"status": "open"}),
        ("search", {"query": "structuring"}),
        ("update", {"case_id": 1, "status": "closed"}),
    ],
)
def test_domain_is_not_defaulted_for_non_open_intents(store, intent, fields):
    # Defaulting domain to "other" for every intent leaked a meaningless
    # value into the synthesis message and Nova narrated "the 'other'
    # domain" in a plain "list open cases" reply.
    store.create_case("Case A")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply(intent, **fields), "ok"])

    result = CaseAgentGraph(llm=fake_llm, case_store=store).handle("close case 1, do it")

    assert result.parsed["domain"] is None
    assert "domain" not in json.loads(fake_llm.calls[1]["user_message"].split("\n")[0].split(": ", 1)[1])


def test_synthesis_message_omits_unspecified_fields(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list", status="open"), "ok"])

    CaseAgentGraph(llm=fake_llm, case_store=store).handle("list open cases")

    sent = json.loads(fake_llm.calls[1]["user_message"].split("\n")[0].split(": ", 1)[1])
    assert sent == {"intent": "list", "status": "open"}


def test_synthesis_prompt_asks_for_ids_and_complete_lists(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list"), "ok"])

    CaseAgentGraph(llm=fake_llm, case_store=store).handle("list cases")

    prompt = fake_llm.calls[1]["system_prompt"]
    assert "state the case id" in prompt
    assert "EVERY case" in prompt



# --- Domain derived in code (issue #34) -------------------------------------


@pytest.mark.parametrize(
    "request_text, title, model_domain, expected",
    [
        ("open a case for structuring on account 1234", "Structuring on acct 1234", "other", "bsa_aml"),
        ("open a case for a suspicious activity report", "SAR filing", "", "bsa_aml"),
        ("open a case: PHI exposed in a HIPAA access log", "PHI exposure", "other", "hipaa"),
        ("open a case about 21 CFR Part 11 audit trails", "Audit trail gap", "other", "fda"),
        ("open a case on SOX internal controls testing", "Controls test", "other", "sox"),
        ("open a case about the office move", "Office move", "other", "other"),
        ("open a case: HIPAA and SOX overlap", "Overlap", "other", "other"),  # ambiguous: not guessed
        ("open a case for structuring", "Structuring", "hipaa", "hipaa"),  # a specific model domain is kept
    ],
)
def test_open_derives_domain_from_keywords_when_model_says_other(store, request_text, title, model_domain, expected):
    reply = _parse_reply("open", title=title, domain=model_domain)
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), case_store=store)

    result = agent.handle(request_text)

    assert result.result["opened_case"]["domain"] == expected


# --- Truncated lists say so (issue #34) ---------------------------------------


def _fill(store, n):
    for i in range(n):
        store.create_case(f"Structuring case {i}")


def test_list_over_cap_reports_total_and_template_notice(store):
    from groq_llm import GroqUnavailable

    class _ParseThenFail(_FakeChatSummarizer):
        def chat(self, system_prompt, user_message):
            if not self.calls:
                self.calls.append(1)
                return _parse_reply("list")
            raise GroqUnavailable("down")

    _fill(store, 14)
    result = CaseAgentGraph(llm=_ParseThenFail(), case_store=store).handle("list cases")

    assert len(result.result["cases"]) == 10
    assert result.result["total"] == 14
    assert "Showing 10 of 14" in result.answer


def test_llm_answer_gets_notice_appended_when_it_omits_the_total(store):
    _fill(store, 12)
    llm = _FakeChatSummarizer(replies=[_parse_reply("search", query="structuring"), "Here they are."])
    result = CaseAgentGraph(llm=llm, case_store=store).handle("search structuring")

    assert result.result["total"] == 12
    assert "Showing 10 of 12" in result.answer


def test_llm_answer_not_duplicated_when_it_states_the_total(store):
    _fill(store, 12)
    llm = _FakeChatSummarizer(replies=[_parse_reply("list"), "Showing 10 of 12 cases."])
    result = CaseAgentGraph(llm=llm, case_store=store).handle("list cases")

    assert result.answer.count("Showing 10 of 12") == 1


def test_list_under_cap_has_no_notice(store):
    _fill(store, 3)
    llm = _FakeChatSummarizer(replies=[_parse_reply("list"), "Three."])
    result = CaseAgentGraph(llm=llm, case_store=store).handle("list cases")

    assert result.result["total"] == 3
    assert result.answer == "Three."


# --- Wider BSA/AML cues (issue #34 round 2) ---------------------------------


@pytest.mark.parametrize(
    "request_text",
    [
        "open a high priority case for the wire transfers to the shell company on account 7781",
        "open a case: suspected structuring on account 48213, deposits just under $10,000",
        "open a case for layering through a correspondent banking relationship",
        "open a case on a cash-intensive business with high-risk jurisdiction exposure",
        "open a case for smurfing across several branches",
    ],
)
def test_open_derives_bsa_aml_from_wider_cues(store, request_text):
    reply = _parse_reply("open", title="Case from request", domain="other", priority="high")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), case_store=store)

    assert agent.handle(request_text).result["opened_case"]["domain"] == "bsa_aml"


@pytest.mark.parametrize(
    "request_text, title",
    [
        ("open a case to renew the office lease", "Office lease renewal"),
        ("open a case about the cafeteria menu, high priority", "Cafeteria menu"),
    ],
)
def test_non_compliance_case_stays_other(store, request_text, title):
    reply = _parse_reply("open", title=title, domain="other")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), case_store=store)

    assert agent.handle(request_text).result["opened_case"]["domain"] == "other"


def test_wider_cues_never_override_a_specific_model_domain(store):
    reply = _parse_reply("open", title="Wire transfers of PHI", domain="hipaa")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), case_store=store)

    assert agent.handle("open a case about wire transfers").result["opened_case"]["domain"] == "hipaa"


def test_handle_exposes_case_id_for_open_update_and_none_otherwise(store):
    r = CaseAgentGraph(llm=_FakeChatSummarizer([_parse_reply("open", title="T"), "ok"]), case_store=store).handle("x")
    assert r.case_id == 1
    r = CaseAgentGraph(
        llm=_FakeChatSummarizer([_parse_reply("update", case_id=1, status="escalated"), "ok"]), case_store=store
    ).handle("escalate case 1")
    assert r.case_id == 1
    r = CaseAgentGraph(llm=_FakeChatSummarizer([_parse_reply("list"), "ok"]), case_store=store).handle("x")
    assert r.case_id is None
    r = CaseAgentGraph(llm=_FakeChatSummarizer(["not json"]), case_store=store).handle("x")
    assert r.case_id is None


def test_search_finds_in_review_case_despite_status_filter_and_says_all_statuses(store):
    c = store.create_case("Suspected Structuring for account 48213")
    store.update_case(c["id"], status="in_review")
    llm = _FakeChatSummarizer([_parse_reply("search", query="structuring case acct 48213", status="open"), "found"])
    r = CaseAgentGraph(llm=llm, case_store=store).handle("find the structuring case for acct 48213 again")
    assert [x["id"] for x in r.result["cases"]] == [c["id"]]
    assert r.result["status"] is None


# --- Count/filter computed in code (issue #49) --------------------------------


def test_model_invented_showing_line_is_replaced_by_code_count(store):
    for i in range(2):
        store.create_case(f"acct 5521 case {i}")
    for i in range(4):
        store.create_case(f"other {i}")
    llm = _FakeChatSummarizer(
        replies=[_parse_reply("search", query="5521"), "#2 and #1.\n\nShowing 5 of 6 cases."]
    )
    result = CaseAgentGraph(llm=llm, case_store=store).handle("list cases about acct 5521")

    assert "5 of 6" not in result.answer
    assert "Showing" not in result.answer
    assert result.result["total"] == 2


def test_priority_filter_applied_in_code_for_list(store):
    store.create_case("hi one", priority="high")
    store.create_case("med one", priority="medium")
    store.create_case("hi two", priority="high")
    llm = _FakeChatSummarizer(replies=[_parse_reply("list", priority="high"), "ok"])
    result = CaseAgentGraph(llm=llm, case_store=store).handle("show all high priority cases")

    assert {c["title"] for c in result.result["cases"]} == {"hi one", "hi two"}
    assert result.result["total"] == 2


def test_priority_filter_applied_in_code_for_search(store):
    store.create_case("structuring hi", priority="high")
    store.create_case("structuring med", priority="medium")
    llm = _FakeChatSummarizer(replies=[_parse_reply("search", query="structuring", priority="high"), "ok"])
    result = CaseAgentGraph(llm=llm, case_store=store).handle("high priority structuring")

    assert [c["title"] for c in result.result["cases"]] == ["structuring hi"]


# --- Follow-up to #49: wording-derived filters, count claims on every path ----


@pytest.mark.parametrize("intent", ["list", "search"])
@pytest.mark.parametrize(
    "text", ["show me all high priority open cases", "list all high-priority open cases", "any urgent open cases?"]
)
def test_priority_and_status_derived_from_wording_when_model_returns_none(store, intent, text):
    store.create_case("hi open case", priority="high")
    store.create_case("med open case", priority="medium")
    c = store.create_case("hi closed case", priority="high")
    store.update_case(c["id"], status="closed")
    llm = _FakeChatSummarizer(replies=[_parse_reply(intent, query="case" if intent == "search" else ""), "ok"])
    result = CaseAgentGraph(llm=llm, case_store=store).handle(text)

    assert [c["title"] for c in result.result["cases"]] == ["hi open case"]
    assert any("priority filter set to 'high'" in t for t in result.trace)


def test_ambiguous_wording_keeps_model_parse_and_absent_wording_drops_it(store):
    store.create_case("hi", priority="high")
    store.create_case("lo", priority="low")
    llm = _FakeChatSummarizer(replies=[_parse_reply("list", priority="low"), "ok"])
    result = CaseAgentGraph(llm=llm, case_store=store).handle("show cases")
    assert result.result["total"] == 2  # no priority named: the model's guess is not a filter (#55)
    llm = _FakeChatSummarizer(replies=[_parse_reply("list", priority="low"), "ok"])
    result = CaseAgentGraph(llm=llm, case_store=store).handle("show the lowest ones")
    assert [c["title"] for c in result.result["cases"]] == ["lo"]
    llm = _FakeChatSummarizer(replies=[_parse_reply("list"), "ok"])
    result = CaseAgentGraph(llm=llm, case_store=store).handle("show high priority or low priority cases")
    assert result.result["total"] == 2


@pytest.mark.parametrize("claim", ["(Note: Showing 1 of 1)", "(showing 1 of 1 case)", "Showing 1 of 1 case."])
def test_invented_showing_claim_stripped_from_update_answer(store, claim):
    c = store.create_case("a case")
    llm = _FakeChatSummarizer(replies=[_parse_reply("update", case_id=c["id"], status="closed"), f"Case #1 closed. {claim}"])
    result = CaseAgentGraph(llm=llm, case_store=store).handle("close case 1")
    assert "howing" not in result.answer
    assert "closed" in result.answer


def test_invented_showing_claim_stripped_from_open_answer(store):
    llm = _FakeChatSummarizer(replies=[_parse_reply("open", title="t"), "Opened #1.\n(Showing 1 of 1)"])
    result = CaseAgentGraph(llm=llm, case_store=store).handle("open a case t")
    assert "howing" not in result.answer


# --- Note grounding: a note that is just the instruction gets the findings ---

_FINDINGS = (
    "FinCEN's October 2023 proposed rulemaking would treat convertible virtual "
    "currency mixing as a class of transactions of primary money laundering "
    "concern under Section 311, with recordkeeping and reporting requirements."
)
_INSTRUCTION = "add a note to that case summarizing the research findings (regarding case 1)"


def _note_after(store, request, note):
    store.create_case("Case A")
    reply = _parse_reply("update", case_id=1, note=note)
    CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), case_store=store).handle(request)
    return store.get_case(1)["notes"][0]["text"]


@pytest.mark.parametrize(
    "block",
    [
        "[earlier result]\n" + _FINDINGS,
        "[prior turn's result]\n" + _FINDINGS,
        "[result of step 0, research]\n" + _FINDINGS,
        "[research result]\n" + _FINDINGS,
    ],
)
def test_note_that_only_echoes_the_instruction_gets_the_findings(store, block):
    note = _note_after(store, f"{_INSTRUCTION}\n\n{block}", "Summarizing the research findings on this case")
    assert "convertible virtual currency" in note
    assert "Summarizing" not in note


def test_note_with_real_findings_is_left_alone(store):
    own = "Rulemaking treats currency mixing as primary money laundering concern; recordkeeping requirements"
    note = _note_after(store, f"{_INSTRUCTION}\n\n[earlier result]\n{_FINDINGS}", own)
    assert note == own


def test_note_without_earlier_block_is_unchanged(store):
    note = _note_after(store, "add a note to case 1 saying referred to officer", "Referred to officer")
    assert note == "Referred to officer"


def test_composed_prior_answer_drops_the_case_segment(store):
    prior = "[case] Opened case #1 in the BSA/AML domain, currently open. [research] # Report\n" + _FINDINGS
    note = _note_after(store, f"{_INSTRUCTION}\n\n[prior turn's result]\n{prior}", "Summarizing the research findings")
    assert "convertible virtual currency" in note and "Opened case" not in note


def test_long_findings_are_truncated(store):
    note = _note_after(store, f"{_INSTRUCTION}\n\n[earlier result]\n" + (_FINDINGS + " ") * 20, "Summarizing the research findings")
    assert len(note) < 700 and note.endswith("...")


# --- Prior-result cuts never land inside a URL or word ---

_URL = "https://www.fincen.gov/news/news-releases/fincen-assesses-civil-money-penalty-against-money-services-business-1234"


def test_excerpt_never_cuts_inside_a_url(store):
    lead = "Regulators emphasised monitoring controls. " * 12  # ~500 chars, URL straddles 600
    report = f"{lead}See {_URL} for details.\n"
    note = _note_after(store, f"{_INSTRUCTION}\n\n[earlier result]\n{report}", "Summarizing the research findings")
    assert note.endswith("...")
    assert "http" not in note or _URL in note  # whole URL or none, never a fragment


def test_cut_at_boundary_never_splits_a_url_or_word():
    from agent_common import cut_at_boundary

    url = "https://example.com/a/very/long/path/segment"
    text = f"Alpha beta gamma. See {url} for more details here."
    for limit in range(1, len(text)):
        cut = cut_at_boundary(text, limit)
        assert len(cut) <= limit and text.startswith(cut)
        assert "https://" not in cut or url in cut  # whole URL or none
        if cut and len(cut) < len(text):
            assert text[len(cut)].isspace()  # the next char starts a new token


def test_orchestrator_result_block_is_cut_at_a_boundary_not_inside_a_url():
    from orchestrator_agent import _RESULT_CHARS, _with_results

    url = "https://example.com/" + "p" * 80
    answer = "word " * ((_RESULT_CHARS - 40) // 5) + url + " tail words"
    out = _with_results("add the summary to the case", [{"agent": "research", "status": "ok", "answer": answer}], agent="case")
    assert "https://example.com/" not in out or url in out


def test_cut_at_boundary_prefers_sentence_and_keeps_short_text():
    from agent_common import cut_at_boundary

    assert cut_at_boundary("short text", 50) == "short text"
    assert cut_at_boundary("One two three. Four five six seven", 25) == "One two three."
    assert cut_at_boundary("a" * 30, 10) == ""  # one unbroken token: dropped, not split


# --- Issue #72: an update only changes the fields the request asked for ------


def _update_case(store, request, **fields):
    case = store.create_case("Crypto mixing review", "", "bsa_aml", "medium")
    reply = _parse_reply("update", case_id=case["id"], **fields)
    result = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), case_store=store).handle(request)
    return result, store.list_cases(limit=10)[0]


_BLOCK = "\n\n[earlier result]\nFinCEN guidance says mixers must escalate suspicious activity; the case should be closed after review."


def test_note_only_update_ignores_status_and_priority_the_model_invented(store):
    request = "add a note to case 1 summarizing the research findings" + _BLOCK
    result, case = _update_case(store, request, note="Findings: FinCEN guidance on mixers", status="escalated", priority="high")
    assert case["status"] == "open"
    assert case["priority"] == "medium"
    assert len(case["notes"]) == 1
    assert result.parsed["status"] is None and result.parsed["priority"] is None
    assert any("ignored unstated" in line for line in result.trace)


def test_update_with_only_invented_status_and_no_note_is_a_parse_error_not_a_write(store):
    result, case = _update_case(store, "update case 1 with the research" + _BLOCK, status="escalated")
    assert case["status"] == "open"
    assert result.parsed["intent"] == "unavailable"


@pytest.mark.parametrize(
    "request_text, status, expected",
    [
        ("escalate case 1", "escalated", "escalated"),
        ("please close case 1", "closed", "closed"),
        ("mark case 1 as resolved", "closed", "closed"),
        ("move case 1 to in review", "in_review", "in_review"),
        ("reopen case 1", "open", "open"),
    ],
)
def test_requested_status_change_still_applies(store, request_text, status, expected):
    _, case = _update_case(store, request_text, status=status)
    assert case["status"] == expected


def test_requested_priority_change_still_applies_and_block_text_is_not_the_request(store):
    _, case = _update_case(store, "raise case 1 to high priority" + _BLOCK, priority="high")
    assert case["priority"] == "high"


@pytest.mark.parametrize("fields", [
    {"query": ["audit", "sar"]}, {"query": None}, {"query": 5},
])
def test_non_string_search_query_never_raises(store, fields):
    reply = _parse_reply("search", **fields)
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), case_store=store)
    assert agent.handle("find audit cases").answer


def test_list_valued_title_and_note_never_raise(store):
    reply = _parse_reply("open", title=["SAR", "late filing"])
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), case_store=store)
    assert agent.handle("open a case for the late SAR filing").answer


# --- #119: note on open, "case 34" by id --------------------------------


def _seed_1234(store):
    store.create_case("UI-C structuring on account 1234", "", "bsa_aml", "high")


def test_open_with_note_saves_it_and_answer_states_it(store):
    reply = _parse_reply("open", title="QA-TEST hipaa breach timeline", domain="hipaa", priority="medium", note="60 day deadline")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Opened case #1."]), case_store=store)
    result = agent.handle("open a case for it QA-TEST hipaa breach timeline, medium, and put the 60 day deadline in the case notes")
    assert [n["text"] for n in store.get_case(1)["notes"]] == ["60 day deadline"]
    assert "60 day deadline" in result.answer


def test_open_note_not_asked_for_is_dropped(store):
    reply = _parse_reply("open", title="Structuring on acct 5", note="escalate to CCO immediately")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Opened."]), case_store=store)
    result = agent.handle("open a case for structuring on acct 5")
    assert store.get_case(1)["notes"] == []
    assert "Note saved" not in result.answer


def test_open_note_save_failure_is_reported(store, monkeypatch):
    reply = _parse_reply("open", title="Breach timeline", note="60 day deadline")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Opened case #1."]), case_store=store)

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(store, "update_case", boom)
    result = agent.handle("open a case for breach timeline and put 60 day deadline in the notes")
    assert "NOT saved" in result.answer


@pytest.mark.parametrize(
    "request_text",
    [
        "did the notes get saved? show me case 34 with notes",
        "show me case 34",
        "can I see case 34 with its notes",
    ],
)
def test_case_number_resolves_by_id_not_substring(store, request_text):
    _seed_1234(store)
    for i in range(2, 34):
        store.create_case(f"filler {i}", "", "other", "low")
    case = store.create_case("HIPAA breach timeline", "", "hipaa", "medium")
    assert case["id"] == 34
    store.update_case(34, note="60 day deadline")
    # the model parse would be a text search for "case 34"; code must override it
    fake = _FakeChatSummarizer(replies=[_parse_reply("search", query="case 34"), "Here is it."])
    result = CaseAgentGraph(llm=fake, case_store=store).handle(request_text)
    assert [c["id"] for c in result.result["cases"]] == [34]
    assert "60 day deadline" in result.answer


def test_model_search_query_that_is_only_a_case_number_becomes_id_lookup(store):
    _seed_1234(store)
    fake = _FakeChatSummarizer(replies=[_parse_reply("search", query="case 34"), "ok"])
    result = CaseAgentGraph(llm=fake, case_store=store).handle("hey, whats up with case 34 notes")
    assert result.result.get("not_found") == "case #34"
    assert result.result["cases"] == []


def test_missing_case_number_says_so(store):
    _seed_1234(store)
    fake = _FakeChatSummarizer(replies="unused")
    result = CaseAgentGraph(llm=fake, case_store=store).handle("did the notes get saved? show me case 34 with notes")
    assert "34" in result.answer and "1234" not in result.answer
    assert fake.calls == []


def test_lookup_of_case_without_notes_says_none(store):
    store.create_case("A case", "", "other", "low")
    fake = _FakeChatSummarizer(replies="Case #1 is open.")
    result = CaseAgentGraph(llm=fake, case_store=store).handle("did the notes get saved? show me case 1")
    assert "no notes" in result.answer.lower()


def test_lookup_template_fallback_lists_notes(store):
    store.create_case("A case", "", "other", "low")
    store.update_case(1, note="call the CCO")
    from bedrock_llm import BedrockUnavailable
    result = CaseAgentGraph(llm=_FailingChatSummarizer(BedrockUnavailable("down")), case_store=store).handle("show me case 1")
    assert "call the CCO" in result.answer


def test_write_with_case_number_is_not_a_lookup(store):
    store.create_case("A case", "", "other", "low")
    reply = _parse_reply("update", case_id=1, note="saw it")
    result = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "done"]), case_store=store).handle(
        "can you show me, then add note to case 1: saw it"
    )
    assert store.get_case(1)["notes"][0]["text"] == "saw it"


# --- #119 follow-up: Haiku returns note "" with the text in description ------

_HAIKU_DESC = "Track the HIPAA breach timeline, including the 60-day deadline for notification."


def _haiku_open(store, request_text, description=_HAIKU_DESC, reply_text="Opened case #1 including the 60-day deadline."):
    reply = _parse_reply("open", title="QA-RETEST2 hipaa breach timeline", domain="hipaa", priority="medium",
                         description=description, note="")
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, reply_text]), case_store=store)
    return agent.handle(request_text)


def test_empty_note_parse_is_derived_and_saved(store):
    result = _haiku_open(store, "open a case QA-RETEST2 hipaa breach timeline, medium, and put the 60 day deadline in the case notes")
    assert [n["text"] for n in store.get_case(1)["notes"]] == ["60 day deadline"]
    assert "Note saved: 60 day deadline" in result.answer


@pytest.mark.parametrize(
    "request_text, expected",
    [
        ("open a case for breach timeline and put 60 day deadline in the notes", "60 day deadline"),
        ("open a case for breach timeline. add a note: call the privacy officer", "call the privacy officer"),
        ("open a case for breach timeline and note that vendor was notified", "vendor was notified"),
        ("open a case for breach timeline with the note 60 day deadline", "60 day deadline"),
        ("open a case for breach timeline, add a note that legal reviews Friday", "legal reviews Friday"),
    ],
)
def test_note_phrasing_variants(store, request_text, expected):
    _haiku_open(store, request_text, description="")
    assert [n["text"] for n in store.get_case(1)["notes"]] == [expected]


def test_description_cleared_when_it_only_repeats_the_note(store):
    _haiku_open(store, "open a case QA-RETEST2 hipaa breach timeline and put the 60 day deadline in the case notes",
                description="the 60-day deadline")
    assert store.get_case(1)["description"] == ""


def test_no_note_asked_for_none_saved_even_if_description_has_text(store):
    result = _haiku_open(store, "open a case for the hipaa breach timeline, medium priority")
    assert store.get_case(1)["notes"] == []
    assert "Note saved" not in result.answer and "No note was saved" not in result.answer


def test_note_asked_but_unreadable_is_stated_not_implied(store):
    result = _haiku_open(store, "open a case QA-RETEST2 hipaa breach timeline and add it to the notes")
    assert store.get_case(1)["notes"] == []
    assert "No note was saved" in result.answer


def test_derived_note_save_failure_is_reported(store, monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(store, "update_case", boom)
    result = _haiku_open(store, "open a case QA-RETEST2 hipaa breach timeline and put the 60 day deadline in the case notes")
    assert "NOT saved" in result.answer


# --- #119 typed note schema: note = {evidence (verbatim quote), text}, validated in code ---


def _schema_open(store, request_text, note, description="", reply_text="Opened case #1."):
    reply = _parse_reply("open", title="Breach timeline", domain="hipaa", priority="medium",
                         description=description, note=note)
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, reply_text]), case_store=store)
    return agent.handle(request_text)


def _notes(store):
    return [n["text"] for n in store.get_case(1)["notes"]]


@pytest.mark.parametrize(
    "request_text, evidence, text",
    [
        # the gaps on main: note on a later line, and "add it to the notes"
        ("Open a case for the breach timeline.\nNote: call the privacy officer first.",
         "Note: call the privacy officer first.", "call the privacy officer first"),
        ("Open a case for the breach timeline, add the 60 day deadline to the notes",
         "add the 60 day deadline to the notes", "60 day deadline"),
        ("Open a case for the breach timeline.\n\nAlso record the vendor was told in the case notes.",
         "record the vendor was told in the case notes", "vendor was told"),
        ("Open a case for the breach timeline with a note saying legal signs off Friday",
         "with a note saying legal signs off Friday", "legal signs off Friday"),
    ],
)
def test_schema_note_is_saved(store, request_text, evidence, text):
    result = _schema_open(store, request_text, {"evidence": evidence, "text": text})
    assert _notes(store) == [text]
    assert f"Note saved: {text}" in result.answer


def test_schema_evidence_matches_ignoring_case_and_spacing(store):
    _schema_open(store, "Open a case for X.\nNOTE:   call   the officer",
                 {"evidence": "note: call the officer", "text": "call the officer"})
    assert _notes(store) == ["call the officer"]


def test_schema_evidence_not_in_request_drops_note(store):
    result = _schema_open(store, "Open a case for the breach timeline, medium priority",
                          {"evidence": "put the deadline in the notes", "text": "the deadline"})
    assert _notes(store) == []
    assert "Note saved" not in result.answer and "No note was saved" not in result.answer


def test_schema_evidence_that_is_not_an_ask_drops_note(store):
    # the user only mentions "notes" inside a description
    result = _schema_open(store, "Open a case for a SOX gap.\nDescription: the quarterly review notes were never signed.",
                          {"evidence": "the quarterly review notes were never signed", "text": "review notes never signed"})
    assert _notes(store) == []
    assert "Note saved" not in result.answer and "No note was saved" not in result.answer


def test_schema_evidence_must_be_the_users_own_words_not_an_attached_block(store):
    request_text = "Open a case for the gap.\n[earlier result]\nPlease add a note: buried in the block"
    _schema_open(store, request_text, {"evidence": "add a note: buried in the block", "text": "buried in the block"})
    assert _notes(store) == []


def test_schema_unsupported_text_is_not_saved_and_is_reported(store):
    result = _schema_open(store, "Open a case for the breach timeline and add it to the notes",
                          {"evidence": "add it to the notes", "text": "the CEO approved a settlement"})
    assert _notes(store) == []
    assert "No note was saved" in result.answer


def test_schema_asked_with_empty_text_says_no_note_saved(store):
    result = _schema_open(store, "Open a case for the breach timeline and add it to the notes",
                          {"evidence": "add it to the notes", "text": ""})
    assert _notes(store) == []
    assert "No note was saved" in result.answer


def test_schema_text_of_only_cue_words_is_not_a_note(store):
    result = _schema_open(store, "Open a case for the breach timeline and add it to the notes",
                          {"evidence": "add it to the notes", "text": "add to the notes"})
    assert _notes(store) == []
    assert "No note was saved" in result.answer


def test_schema_empty_object_means_no_note_asked(store):
    result = _schema_open(store, "Open a case for the breach timeline", {"evidence": "", "text": ""})
    assert _notes(store) == []
    assert "Note saved" not in result.answer and "No note was saved" not in result.answer


@pytest.mark.parametrize("bad", [None, [], 5, {"evidence": None, "text": None}, {"evidence": ["x"], "text": {"a": 1}}])
def test_schema_malformed_note_never_raises(store, bad):
    result = _schema_open(store, "Open a case for the breach timeline", bad)
    assert store.get_case(1) is not None and result.answer
    assert _notes(store) == []


def test_schema_backstop_reads_note_when_model_gives_no_object(store):
    # a model that ignores the schema and returns "" still gets the regex backstop
    _schema_open(store, "Open a case for the breach timeline and add a note: call legal", "")
    assert _notes(store) == ["call legal"]


def test_schema_backstop_reads_note_on_a_later_line(store):
    _schema_open(store, "Open a case for the breach timeline.\nAdd a note: call legal", "")
    assert _notes(store) == ["call legal"]


def test_schema_text_wins_over_backstop_and_clears_repeating_description(store):
    _schema_open(store, "Open a case for the breach timeline and put the 60 day deadline in the case notes",
                 {"evidence": "put the 60 day deadline in the case notes", "text": "60 day deadline"},
                 description="the 60-day deadline")
    assert _notes(store) == ["60 day deadline"]
    assert store.get_case(1)["description"] == ""


def test_schema_note_save_failure_is_reported(store, monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(store, "update_case", boom)
    result = _schema_open(store, "Open a case for X.\nNote: call legal", {"evidence": "Note: call legal", "text": "call legal"})
    assert "NOT saved" in result.answer


def test_schema_update_note_object_appends_text(store):
    store.create_case("Seed")
    reply = _parse_reply("update", case_id=1, note={"evidence": "add note to case 1: saw it", "text": "saw it"})
    agent = CaseAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Updated."]), case_store=store)
    agent.handle("add note to case 1: saw it")
    assert _notes(store) == ["saw it"]


def test_schema_prompt_puts_evidence_before_text():
    from case_prompts import PARSE_REQUEST_SYSTEM_PROMPT as p
    assert p.index('"evidence"') < p.index('"text"')


# --- Issue #122: positional words must not pick a case ------------------------


def _seed(store, n=5):
    for i in range(1, n + 1):
        store.create_case(f"Case {i}", priority="high")


def _snapshot(store):
    return [(c["id"], c["status"], c["priority"], len(c["notes"])) for c in store.list_cases(limit=100)]


def _update(store, request, case_id, ref=None, **fields):
    fake = _FakeChatSummarizer(replies=[_parse_reply("update", case_id=case_id, case_ref=ref, **fields), "Done."])
    return CaseAgentGraph(llm=fake, case_store=store).handle(request), fake


@pytest.mark.parametrize("request_text", [
    "close the last one on that list and add note: duplicate of 24",
    "escalate the first one from that list",
    "mark the third one on the list as in review",
    "close the one at the end of that list",
    "close the last one on that list (regarding case 4)",  # orchestrator suffix is a guess, not the user's words
])
def test_positional_update_asks_and_writes_nothing(store, request_text):
    _seed(store)
    before = _snapshot(store)
    result, _ = _update(store, request_text, 4, status="closed", note="duplicate of 24")
    assert _snapshot(store) == before
    assert "Which case" in result.answer and result.status == "ok"
    assert result.case_id is None


def test_positional_with_null_id_asks_instead_of_parse_error(store):
    _seed(store)
    before = _snapshot(store)
    result, _ = _update(store, "close the last one on that list", None, status="closed")
    assert "Which case" in result.answer
    assert _snapshot(store) == before


def test_schema_positional_evidence_in_request_asks(store):
    _seed(store)
    before = _snapshot(store)
    ref = {"evidence": "the final entry", "kind": "positional"}
    result, _ = _update(store, "close the final entry", 3, ref=ref, status="closed")
    assert "Which case" in result.answer and _snapshot(store) == before


def test_schema_positional_with_invented_evidence_is_ignored(store):
    _seed(store)
    ref = {"evidence": "the last one", "kind": "positional"}
    _update(store, "close case 2", 2, ref=ref, status="closed")
    assert store.get_case(2)["status"] == "closed"


@pytest.mark.parametrize("request_text,case_id", [
    ("close case 15 and add note: duplicate of 24", 15),
    ("close case 15, the last one on that list", 15),
    ("escalate #3", 3),
])
def test_explicit_number_still_updates(store, request_text, case_id):
    _seed(store, 16)
    _update(store, request_text, case_id, status="closed" if "close" in request_text else "escalated")
    assert store.get_case(case_id)["status"] != "open"


def test_orchestrator_regarding_suffix_still_works_for_deictic_requests(store):
    _seed(store)
    _update(store, "make that case low priority (regarding case 4)", 4, priority="low")
    assert store.get_case(4)["priority"] == "low"


def test_position_resolves_against_a_listed_block(store):
    _seed(store, 16)
    block = "\n\n[prior turn's result]\n#3 A\n#9 B\n#15 C\n"
    _update(store, "close the last one on that list" + block, 2, status="closed")
    assert store.get_case(15)["status"] == "closed" and store.get_case(2)["status"] == "open"
    _update(store, "escalate the first one on that list" + block, None, status="escalated")
    assert store.get_case(3)["status"] == "escalated"


def test_position_beyond_the_listed_block_asks(store):
    _seed(store)
    before = _snapshot(store)
    result, _ = _update(store, "close the fifth one on that list\n\n[earlier result]\n#1 A\n#2 B\n", 1, status="closed")
    assert "Which case" in result.answer and _snapshot(store) == before


def test_invented_case_id_not_in_request_asks(store):
    _seed(store)
    before = _snapshot(store)
    result, _ = _update(store, "close the structuring case", 3, status="closed")
    assert "Which case" in result.answer and _snapshot(store) == before


def test_target_check_failure_asks_instead_of_writing(store, monkeypatch):
    import case_agent
    _seed(store)
    before = _snapshot(store)
    monkeypatch.setattr(case_agent, "_wants_positional", lambda *a, **k: 1 / 0)
    result, _ = _update(store, "close case 2", 2, status="closed")
    assert "Which case" in result.answer and _snapshot(store) == before


def test_parse_prompt_has_case_ref_evidence_first_and_no_guessing():
    from case_prompts import PARSE_REQUEST_SYSTEM_PROMPT as p
    assert p.index('"case_ref"') < p.index('"title"') and "never guess" in p
