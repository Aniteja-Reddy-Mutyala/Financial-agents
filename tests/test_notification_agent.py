"""Full-graph integration tests for NotificationAgentGraph with a fake LLM
and a real NotificationStore on a tmp_path file (no network calls, no AWS
cost, never the real data/notifications.json) — tests the graph's
PLUMBING (intent routing, severity routing, parse-failure/synthesize-
failure fallbacks, store-failure fallbacks), not real NL understanding.
Mirrors test_case_agent.py's pattern.
"""
import json

import pytest

from notification_agent import NotificationAgentGraph, _default_llm
from notification_store import NotificationStore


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


class _ParseThenFail:
    """First .chat() (parse) succeeds, the second (synthesize) raises."""

    model_id = "fake-test-model"

    def __init__(self, parse_reply):
        from groq_llm import GroqUnavailable

        self.parse_reply = parse_reply
        self.exc = GroqUnavailable("simulated outage")
        self.calls = 0

    def chat(self, system_prompt, user_message):
        self.calls += 1
        if self.calls == 1:
            return self.parse_reply
        raise self.exc


def _parse_reply(intent, **fields):
    base = {
        "intent": intent,
        "notification_id": None,
        "subject": "",
        "body": "",
        "severity": "",
        "recipient": "",
        "case_id": None,
        "status": "",
        "query": "",
    }
    base.update(fields)
    return json.dumps(base)


@pytest.fixture(autouse=True)
def _no_real_case_store(tmp_path, monkeypatch):
    """Point the default Case store at a nonexistent path so no test ever
    reads (or creates) the real data/cases.json."""
    import notification_agent

    monkeypatch.setattr(notification_agent, "DEFAULT_CASE_STORE_PATH", tmp_path / "no_such_dir" / "cases.json")


@pytest.fixture
def store(tmp_path):
    return NotificationStore(tmp_path / "notifications.json")


# --- Send ----------------------------------------------------------------


def test_send_creates_notification_routed_by_severity(store):
    reply = _parse_reply("send", subject="Structuring on acct 1234", severity="high", case_id=1)
    fake_llm = _FakeChatSummarizer(replies=[reply, "Sent it."])
    agent = NotificationAgentGraph(llm=fake_llm, notification_store=store)

    result = agent.handle("notify compliance about the structuring on case 1, it's urgent")

    sent = result.result["sent_notification"]
    assert sent["recipient"] == "Chief Compliance Officer"
    assert sent["case_id"] == 1
    assert store.list_notifications()[0]["severity"] == "high"
    assert result.answer == "Sent it."


def test_send_explicit_recipient_overrides_severity(store):
    reply = _parse_reply("send", subject="Heads up", severity="low", recipient="compliance manager")
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), notification_store=store)

    result = agent.handle("tell the compliance manager")

    assert result.result["sent_notification"]["recipient"] == "Compliance Manager"


def test_send_defaults_severity_to_medium_and_ignores_unknown_recipient(store):
    reply = _parse_reply("send", subject="Something", severity="catastrophic", recipient="the CEO", case_id="abc")
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), notification_store=store)

    result = agent.handle("notify someone")

    sent = result.result["sent_notification"]
    assert sent["severity"] == "medium"
    assert sent["recipient"] == "Compliance Manager"
    assert sent["case_id"] is None


def test_send_without_subject_uses_static_fallback(store):
    agent = NotificationAgentGraph(
        llm=_FakeChatSummarizer(replies=[_parse_reply("send", subject="  ")]), notification_store=store
    )

    result = agent.handle("notify someone")

    assert "couldn't understand" in result.answer
    assert store.list_notifications() == []


# --- Acknowledge ---------------------------------------------------------


def test_acknowledge_marks_notification(store):
    n = store.create_notification("Flagged")
    reply = _parse_reply("acknowledge", notification_id=n["id"])
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Acked."]), notification_store=store)

    result = agent.handle("acknowledge notification 1")

    assert result.result["acknowledged_notification"]["status"] == "acknowledged"
    assert store.get_notification(n["id"])["status"] == "acknowledged"


def test_acknowledge_accepts_string_id(store):
    n = store.create_notification("Flagged")
    reply = _parse_reply("acknowledge", notification_id=str(n["id"]))
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Acked."]), notification_store=store)

    agent.handle("ack #1")

    assert store.get_notification(n["id"])["status"] == "acknowledged"


def test_acknowledge_unknown_id_is_explained_not_a_store_error(store):
    reply = _parse_reply("acknowledge", notification_id=42)
    fake_llm = _FakeChatSummarizer(replies=[reply, "No such notification."])
    agent = NotificationAgentGraph(llm=fake_llm, notification_store=store)

    result = agent.handle("acknowledge notification 42")

    assert "rejected" in result.result
    assert len(fake_llm.calls) == 2  # reached synthesize
    assert "couldn't reach" not in result.answer


def test_acknowledge_rejected_template_fallback_names_the_problem(store):
    result = NotificationAgentGraph(
        llm=_ParseThenFail(_parse_reply("acknowledge", notification_id=42)), notification_store=store
    ).handle("acknowledge notification 42")

    assert "Couldn't acknowledge that notification" in result.answer
    assert "42" in result.answer


def test_acknowledge_without_id_uses_static_fallback(store):
    store.create_notification("Flagged")
    agent = NotificationAgentGraph(
        llm=_FakeChatSummarizer(replies=[_parse_reply("acknowledge")]), notification_store=store
    )

    result = agent.handle("acknowledge it")

    assert "couldn't understand" in result.answer
    assert store.get_notification(1)["status"] == "sent"


# --- Search --------------------------------------------------------------


def test_search_returns_matching_notifications(store):
    store.create_notification("Structuring pattern")
    reply = _parse_reply("search", query="structuring")
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Found it."]), notification_store=store)

    result = agent.handle("search notifications for structuring")

    assert result.result["notifications"][0]["subject"] == "Structuring pattern"


def test_search_no_match_returns_empty_list(store):
    reply = _parse_reply("search", query="nonexistent")
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Nothing."]), notification_store=store)

    assert agent.handle("search for nonexistent").result["notifications"] == []


# --- List ----------------------------------------------------------------


def test_list_filters_by_status_and_recipient(store):
    a = store.create_notification("A", severity="high")
    store.create_notification("B", severity="high")
    store.create_notification("C", severity="low")
    store.acknowledge_notification(a["id"])
    reply = _parse_reply("list", status="sent", recipient="chief compliance officer")
    fake_llm = _FakeChatSummarizer(replies=[reply, "Here."])
    agent = NotificationAgentGraph(llm=fake_llm, notification_store=store)

    result = agent.handle("list unacknowledged notifications to the CCO")

    assert [n["subject"] for n in result.result["notifications"]] == ["B"]
    assert len(fake_llm.calls) == 2


def test_list_invalid_filters_are_ignored_not_an_error(store):
    store.create_notification("A")
    reply = _parse_reply("list", status="bogus", recipient="nobody")
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Here."]), notification_store=store)

    result = agent.handle("list notifications")

    assert len(result.result["notifications"]) == 1


def _seed_severities(store):
    store.create_notification("Low one", severity="low")
    store.create_notification("High one", severity="high")
    store.create_notification("Medium one", severity="medium")
    store.create_notification("Low two", severity="low")


@pytest.mark.parametrize(
    "request_text, model_severity, expected",
    [
        ("List the low severity notifications", "", ["Low two", "Low one"]),  # model missed it
        ("List the low severity notifications", "high", ["Low two", "Low one"]),  # model wrong
        ("show me high priority notifications", "", ["High one"]),
        ("list medium severity notifications", "", ["Medium one"]),
        ("list urgent notifications", "", ["High one"]),
        ("list all notifications", "", ["Low two", "Medium one", "High one", "Low one"]),
        ("list all notifications", "high", ["Low two", "Medium one", "High one", "Low one"]),  # unstated: dropped
    ],
)
def test_list_severity_filter_is_decided_in_code(store, request_text, model_severity, expected):
    _seed_severities(store)
    reply = _parse_reply("list", severity=model_severity)
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Here."]), notification_store=store)

    result = agent.handle(request_text)

    assert [n["subject"] for n in result.result["notifications"]] == expected
    assert result.result["total"] == len(expected)


def test_search_severity_filter_and_empty_query_with_severity_lists(store):
    _seed_severities(store)
    reply = _parse_reply("search", query="one", severity="")
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Here."]), notification_store=store)
    result = agent.handle("search notifications for one with low severity")
    assert [n["subject"] for n in result.result["notifications"]] == ["Low one"]

    reply = _parse_reply("search", query="")
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Here."]), notification_store=store)
    result = agent.handle("search the low severity notifications")
    assert [n["subject"] for n in result.result["notifications"]] == ["Low two", "Low one"]


def test_severity_filter_template_names_scope_and_store_failure_degrades(store, monkeypatch):
    _seed_severities(store)
    reply = _parse_reply("list")
    agent = NotificationAgentGraph(
        llm=_ParseThenFail(reply), notification_store=store
    )
    result = agent.handle("List the low severity notifications")
    assert "severity 'low'" in result.answer
    assert "Low one" in result.answer and "High one" not in result.answer

    def boom(*a, **k):
        raise OSError("disk gone")

    monkeypatch.setattr(store, "list_notifications", boom)
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "x"]), notification_store=store)
    result = agent.handle("List the low severity notifications")
    assert "couldn't reach the local notification log" in result.answer


# --- Parse failure -------------------------------------------------------


def test_parse_failure_on_llm_unavailable_uses_static_fallback(store):
    from bedrock_llm import BedrockUnavailable

    fake_llm = _FailingChatSummarizer(exc=BedrockUnavailable("simulated provider outage"))
    agent = NotificationAgentGraph(llm=fake_llm, notification_store=store)

    result = agent.handle("notify someone")

    assert "couldn't understand" in result.answer
    assert len(fake_llm.calls) == 1
    assert any("parse failed" in line for line in result.trace)


@pytest.mark.parametrize("reply", ["not json at all", json.dumps({"intent": "delete_everything"}), "[1, 2]", "null"])
def test_parse_failure_on_bad_reply_uses_static_fallback(store, reply):
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply]), notification_store=store)

    assert "couldn't understand" in agent.handle("do something").answer


def test_none_intent_for_a_non_request_routes_to_parse_error_not_list(store):
    # Regression: a mis-parsed "!!!" used to come back as intent "list" and
    # dump the whole log. The prompt now offers "none", which must land on
    # the friendly static reply and touch nothing.
    store.create_notification("Existing")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("none")])
    agent = NotificationAgentGraph(llm=fake_llm, notification_store=store)

    result = agent.handle("!!!")

    assert "couldn't understand" in result.answer
    assert not hasattr(result, "result")  # no store node ran
    assert len(fake_llm.calls) == 1  # never reached synthesize


def test_parse_error_answer_hides_raw_error_but_trace_keeps_it(store):
    agent = NotificationAgentGraph(
        llm=_FakeChatSummarizer(replies=[_parse_reply("send", subject="  ")]), notification_store=store
    )

    result = agent.handle("notify someone")

    assert "reason" not in result.answer
    assert "'intent'" not in result.answer and "{" not in result.answer
    assert any("had no subject" in line for line in result.trace)


def test_prompts_offer_none_intent_and_pin_synthesis_to_the_intent(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("search", query="x"), "Nothing."])
    NotificationAgentGraph(llm=fake_llm, notification_store=store).handle("search notifications for x")

    parse_prompt, synth_prompt = fake_llm.calls[0]["system_prompt"], fake_llm.calls[1]["system_prompt"]
    assert '"none"' in parse_prompt
    assert "never says anything was sent" in synth_prompt


# --- Synthesize failure ---------------------------------------------------


def test_synthesize_llm_failure_falls_back_to_template(store):
    sent = NotificationAgentGraph(
        llm=_ParseThenFail(_parse_reply("send", subject="Structuring", severity="high", case_id=2)),
        notification_store=store,
    ).handle("notify, it's urgent")
    assert "Sent notification #1 ('Structuring', high severity) to Chief Compliance Officer" in sent.answer
    assert "Local demo notification log" in sent.answer
    assert any("LLM unavailable" in line for line in sent.trace)

    listed = NotificationAgentGraph(llm=_ParseThenFail(_parse_reply("list")), notification_store=store).handle("list")
    assert "#1 [sent, high, case #2] to Chief Compliance Officer: Structuring" in listed.answer

    acked = NotificationAgentGraph(
        llm=_ParseThenFail(_parse_reply("acknowledge", notification_id=1)), notification_store=store
    ).handle("ack 1")
    assert "Notification #1 ('Structuring') is acknowledged" in acked.answer

    empty = NotificationAgentGraph(
        llm=_ParseThenFail(_parse_reply("search", query="zzz", status="sent")), notification_store=store
    ).handle("search zzz")
    assert "No notifications with status 'sent' matching 'zzz'" in empty.answer


# --- Store failure -------------------------------------------------------


@pytest.mark.parametrize(
    "reply, method",
    [
        (_parse_reply("send", subject="A"), "create_notification"),
        (_parse_reply("acknowledge", notification_id=1), "acknowledge_notification"),
        (_parse_reply("search", query="a"), "search_notifications"),
        (_parse_reply("list"), "list_notifications"),
    ],
)
def test_store_oserror_falls_back_to_static_answer(store, monkeypatch, reply, method):
    def _broken(*args, **kwargs):
        raise OSError("simulated disk error")

    monkeypatch.setattr(store, method, _broken)
    fake_llm = _FakeChatSummarizer(replies=[reply])
    agent = NotificationAgentGraph(llm=fake_llm, notification_store=store)

    result = agent.handle("anything")

    assert "couldn't reach the local notification log" in result.answer
    assert len(fake_llm.calls) == 1  # never reached synthesize


@pytest.mark.parametrize(
    "reply",
    [
        _parse_reply("send", subject="A"),
        _parse_reply("acknowledge", notification_id=1),
        _parse_reply("search", query="a"),
        _parse_reply("list"),
    ],
)
def test_corrupted_store_file_falls_back_to_static_answer(tmp_path, reply):
    store_path = tmp_path / "notifications.json"
    store_path.write_text("{not valid json!!!")
    agent = NotificationAgentGraph(
        llm=_FakeChatSummarizer(replies=[reply]), notification_store=NotificationStore(store_path)
    )

    result = agent.handle("anything")

    assert "couldn't reach the local notification log" in result.answer
    assert any("notification store unavailable" in line for line in result.trace)


# --- Edge cases ----------------------------------------------------------


@pytest.mark.parametrize("request_text", ["", "   ", "!!!", "x" * 5000, "通知してください"])
def test_edge_case_requests_never_crash(store, request_text):
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=["not json"]), notification_store=store)

    result = agent.handle(request_text)

    assert result.answer
    assert result.trace


# --- Provider selection (mirrors test_case_agent.py's _default_llm coverage) ---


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

    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(), notification_store=store)
    assert isinstance(agent.langfuse_handler, fake_langfuse.handler_cls)

    captured = {}

    def _fake_invoke(state, config=None):
        captured["config"] = config
        return {"answer": "the final answer", "trace": []}

    agent.app.invoke = _fake_invoke
    agent.handle("notify something")
    assert captured["config"] == {"callbacks": [agent.langfuse_handler]}
    assert fake_langfuse.calls == [
        {"type": "propagate_attributes", "trace_name": "NotificationAgentGraph", "tags": ["notification"]},
        {
            "type": "span_open",
            "as_type": "span",
            "name": "NotificationAgentGraph",
            "input": {"request": "notify something"},
            "model": None,
        },
        {"type": "span_update", "output": {"answer": "the final answer"}, "usage_details": None},
    ]


# --- Severity default ------------------------------------------------------


@pytest.mark.parametrize(
    "recipient, severity, expected",
    [
        ("Compliance Analyst", "", "low"),
        ("compliance manager", "", "medium"),
        ("the CCO", "", "medium"),  # not a valid directory name -> no recipient -> medium
        ("Chief Compliance Officer", "", "high"),
        ("", "", "medium"),
        ("Chief Compliance Officer", "low", "low"),  # explicit severity never changed
        ("Compliance Analyst", "high", "high"),
        ("", "high", "high"),
    ],
)
def test_send_severity_default(store, recipient, severity, expected):
    reply = _parse_reply("send", subject="X", recipient=recipient, severity=severity)
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), notification_store=store)

    # A stated severity is only trusted when the request text backs it up.
    request = "notify, it's " + severity if severity else "notify"
    sent = agent.handle(request).result["sent_notification"]

    assert sent["severity"] == expected


@pytest.mark.parametrize(
    "cue, model_severity, expected",
    [
        ("urgent", "high", "high"),
        ("URGENTLY", "high", "high"),
        ("critical", "high", "high"),
        ("low priority", "low", "low"),
        ("routine", "low", "low"),
        ("asap", "high", "high"),
        ("heads-up", "low", "low"),
        ("minor", "low", "low"),
        ("important", "medium", "medium"),  # neutral cue: the model's parse is kept
        ("medium priority", "medium", "medium"),
    ],
)
def test_stated_severity_is_kept_when_request_has_a_cue(store, cue, model_severity, expected):
    reply = _parse_reply("send", subject="X", recipient="Chief Compliance Officer", severity=model_severity)
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), notification_store=store)

    result = agent.handle(f"notify the CCO, {cue}")

    assert result.parsed["severity"] == expected
    assert result.result["sent_notification"]["severity"] == expected


@pytest.mark.parametrize(
    "request_text, model_severity, expected",
    [
        ("notify the CCO FYI about the structuring pattern", "high", "low"),  # issue #34: FYI was high
        ("just an fyi for the compliance manager on case 2", "medium", "low"),
        ("this is not urgent, notify the analyst", "high", "low"),
        ("notify the manager, urgent", "low", "high"),
        ("fyi but urgent: notify the CCO", "low", None),  # mixed wording: model's parse kept
    ],
)
def test_severity_is_derived_from_wording_in_code(store, request_text, model_severity, expected):
    reply = _parse_reply("send", subject="X", severity=model_severity)
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), notification_store=store)

    result = agent.handle(request_text)

    assert result.parsed["severity"] == (expected or model_severity)
    assert result.result["sent_notification"]["severity"] == (expected or model_severity)


# --- Case link derived from the request (issue #34) ---------------------------


@pytest.mark.parametrize(
    "request_text, model_case_id, expected",
    [
        ("notify the CCO about the structuring pattern on case 1", None, 1),
        ("escalate case #7 to the manager", None, 7),
        ("notify about case 3", 5, 3),  # request wording beats a wrong model id
        ("notify about case 3 and case 4", None, None),  # ambiguous: not guessed
        ("notify the CCO about structuring", None, None),
        ("notify the CCO about structuring", 2, 2),  # model id kept when request is silent
    ],
)
def test_send_links_case_id_named_in_request(store, request_text, model_case_id, expected):
    reply = _parse_reply("send", subject="S", case_id=model_case_id)
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), notification_store=store, case_store=_SpyCaseStore({i: {} for i in range(1, 10)}))

    result = agent.handle(request_text)

    sent = result.result.get("sent_notification") or {}
    assert result.parsed["case_id"] == expected
    if sent:
        assert sent["case_id"] == expected


def test_case_id_not_derived_for_non_send_intents(store):
    reply = _parse_reply("list")
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), notification_store=store)

    assert agent.handle("list notifications on case 3").parsed["case_id"] is None


# --- Truncated lists say so (issue #34) -------------------------------------


def _fill(store, n):
    for i in range(n):
        store.create_notification(f"Item {i}", "structuring", "low")


def test_list_over_cap_reports_total_and_template_notice(store):
    from groq_llm import GroqUnavailable

    _fill(store, 13)
    llm = _ParseThenFail(_parse_reply("list"))
    result = NotificationAgentGraph(llm=llm, notification_store=store).handle("list notifications")

    assert len(result.result["notifications"]) == 10
    assert result.result["total"] == 13
    assert "Showing 10 of 13" in result.answer


def test_llm_answer_gets_notice_appended_when_it_omits_the_total(store):
    _fill(store, 12)
    llm = _FakeChatSummarizer(replies=[_parse_reply("search", query="structuring"), "Here they are."])
    result = NotificationAgentGraph(llm=llm, notification_store=store).handle("search structuring")

    assert result.result["total"] == 12
    assert "Showing 10 of 12" in result.answer


def test_llm_answer_not_duplicated_when_it_states_the_total(store):
    _fill(store, 12)
    llm = _FakeChatSummarizer(replies=[_parse_reply("list"), "Showing 10 of 12 notifications."])
    result = NotificationAgentGraph(llm=llm, notification_store=store).handle("list notifications")

    # The model's own count is stripped; the code-emitted notice appears once.
    assert result.answer.count("Showing 10 of 12") == 1


def test_list_under_cap_has_no_notice(store):
    _fill(store, 3)
    llm = _FakeChatSummarizer(replies=[_parse_reply("list"), "Three."])
    result = NotificationAgentGraph(llm=llm, notification_store=store).handle("list notifications")

    assert result.result["total"] == 3
    assert result.answer == "Three."


@pytest.mark.parametrize("hallucinated", ["low", "medium", "high"])
def test_unstated_severity_from_the_model_is_ignored(store, hallucinated):
    # Regression from the live Bedrock test: Nova returned severity "medium"
    # for "notify the chief compliance officer about the structuring pattern"
    # (no severity stated), which overrode the CCO's default of high.
    reply = _parse_reply("send", subject="Structuring", recipient="Chief Compliance Officer", severity=hallucinated)
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), notification_store=store)

    result = agent.handle("notify the chief compliance officer about the structuring pattern")

    assert result.parsed["severity"] is None
    assert result.result["sent_notification"]["severity"] == "high"  # the CCO's own level
    assert any(f"ignored unstated severity '{hallucinated}'" in line for line in result.trace)
    assert any(line.startswith("[NotificationOrchestrator] parsed ->") for line in result.trace)  # earlier lines kept


def test_parse_prompt_no_longer_defaults_severity_to_medium():
    from notification_prompts import PARSE_REQUEST_SYSTEM_PROMPT

    assert 'default "medium"' not in PARSE_REQUEST_SYSTEM_PROMPT
    assert "do not default" in PARSE_REQUEST_SYSTEM_PROMPT


# --- Case-id check (blocks only on a positive "no such case") ---------------


class _SpyCaseStore:
    def __init__(self, cases=None, exc=None):
        self.cases = cases or {}
        self.exc = exc
        self.lookups = []

    def get_case(self, case_id):
        from case_store import CaseStoreError

        self.lookups.append(case_id)
        if self.exc:
            raise self.exc
        if case_id not in self.cases:
            raise CaseStoreError(f"no case with id {case_id}")
        return self.cases[case_id]


def _send(store, case_store, **fields):
    fields.setdefault("subject", "Structuring")
    llm = _FakeChatSummarizer(replies=[_parse_reply("send", **fields), "ok"])
    agent = NotificationAgentGraph(llm=llm, notification_store=store, case_store=case_store)
    return agent.handle("notify"), llm


def test_send_with_existing_case_has_no_warning(store):
    spy = _SpyCaseStore(cases={1: {"id": 1}})
    result, _ = _send(store, spy, case_id=1)
    assert "send_blocked" not in result.result
    assert spy.lookups == [1]


def test_send_with_missing_case_is_blocked_and_creates_nothing(store):
    result, llm = _send(store, _SpyCaseStore(), case_id=42)
    assert result.result == {"send_blocked": "no case with id 42"}
    assert store.list_notifications() == []
    assert len(llm.calls) == 1  # parse only; the blocked answer is fixed text, no synthesis call
    assert "didn't send" in result.answer and "no case with id 42" in result.answer
    assert any("send blocked" in line for line in result.trace)


def test_blocked_send_answer_never_claims_it_was_sent_even_if_llm_would(store):
    llm = _FakeChatSummarizer(replies=[_parse_reply("send", subject="S", case_id=9), "Sent #1 to the CCO."])
    agent = NotificationAgentGraph(llm=llm, notification_store=store, case_store=_SpyCaseStore())
    answer = agent.handle("notify").answer
    assert "Sent #1" not in answer and "didn't send" in answer


@pytest.mark.parametrize("exc", [OSError("disk gone"), json.JSONDecodeError("bad", "", 0)])
def test_broken_case_store_degrades_to_no_check(store, exc):
    result, _ = _send(store, _SpyCaseStore(exc=exc), case_id=1)
    assert "send_blocked" not in result.result
    assert len(store.list_notifications()) == 1


def test_send_without_case_id_does_no_lookup(store):
    spy = _SpyCaseStore()
    result, _ = _send(store, spy)
    assert spy.lookups == []
    assert "send_blocked" not in result.result


def test_default_case_store_is_used_only_if_its_file_exists(store, tmp_path, monkeypatch):
    import notification_agent
    from case_store import CaseStore

    # No file: no check, and the file is NOT created as a side effect.
    missing = tmp_path / "cases_dir" / "cases.json"
    monkeypatch.setattr(notification_agent, "DEFAULT_CASE_STORE_PATH", missing)
    result, _ = _send(store, None, case_id=5)
    assert "send_blocked" not in result.result
    assert not missing.exists() and not missing.parent.exists()

    # File exists (empty): the missing case is flagged.
    path = tmp_path / "cases.json"
    CaseStore(path)
    monkeypatch.setattr(notification_agent, "DEFAULT_CASE_STORE_PATH", path)
    result, _ = _send(store, None, case_id=5)
    assert result.result["send_blocked"] == "no case with id 5"

    # Corrupt file: silently no check.
    path.write_text("{not json")
    result, _ = _send(store, None, case_id=5)
    assert "send_blocked" not in result.result


def test_no_warning_note_is_added_without_a_case_warning(store):
    reply = _parse_reply("send", subject="Plain", severity="low")
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Sent #1."]), notification_store=store)

    assert agent.handle("notify, low priority").answer == "Sent #1."


def test_synthesis_message_omits_unspecified_fields_and_prompt_asks_for_ids_and_full_lists(store):
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list", status="sent"), "ok"])

    NotificationAgentGraph(llm=fake_llm, notification_store=store).handle("list unacknowledged notifications")

    sent = json.loads(fake_llm.calls[1]["user_message"].split("\n")[0].split(": ", 1)[1])
    assert sent == {"intent": "list", "status": "sent"}
    prompt = fake_llm.calls[1]["system_prompt"]
    assert "state the notification id" in prompt
    assert "EVERY notification" in prompt



@pytest.mark.parametrize(
    "claim", ["I emailed the officer.", "The email was sent to the officer.", "I texted them and paged the CCO."]
)
def test_reply_claiming_email_or_text_is_rewritten_to_logged(store, claim):
    reply = _parse_reply("send", subject="CTR report ready", severity="low")
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, claim]), notification_store=store)
    result = agent.handle("fyi the CTR report is ready")
    assert "logged" in result.answer
    assert "was sent" not in result.answer
    assert "texted them" not in result.answer


def test_clean_reply_unchanged_by_delivery_guard(store):
    reply = _parse_reply("send", subject="CTR report ready", severity="low")
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "Logged notification #1."]), notification_store=store)
    assert agent.handle("x").answer == "Logged notification #1."


# --- Issue #39: unacknowledged filter decided in code -----------------------


def _seed_one_acked_one_open(store):
    acked = store.create_notification("Old address change", "", "low")
    store.acknowledge_notification(acked["id"])
    open_ = store.create_notification("Routine address change on 9023", "", "low")
    return acked, open_


@pytest.mark.parametrize(
    "request_text",
    [
        "show all notifications not yet acknowledged",
        "list the unacknowledged notifications",
        "which notifications haven't been acknowledged",
        "what is still pending",
        "notifications that are yet to be acknowledged",
    ],
)
def test_unacknowledged_wording_lists_only_unacknowledged_even_if_model_inverts(store, request_text):
    """Regression (#39): model returned status="acknowledged" for "not yet
    acknowledged"; the request wording must win."""
    acked, open_ = _seed_one_acked_one_open(store)
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list", status="acknowledged"), "ok"])

    result = NotificationAgentGraph(llm=fake_llm, notification_store=store).handle(request_text)

    assert result.parsed["status"] == "sent"
    assert [n["id"] for n in result.result["notifications"]] == [open_["id"]]
    assert any("status filter set to 'sent'" in line for line in result.trace)


def test_unacknowledged_wording_applies_to_search_too(store):
    acked, open_ = _seed_one_acked_one_open(store)
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("search", query="address", status="acknowledged"), "ok"])

    result = NotificationAgentGraph(llm=fake_llm, notification_store=store).handle(
        "search notifications about address not yet acknowledged"
    )

    assert [n["id"] for n in result.result["notifications"]] == [open_["id"]]


def test_plain_acknowledged_wording_lists_acknowledged_even_if_model_says_sent(store):
    acked, open_ = _seed_one_acked_one_open(store)
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list", status="sent"), "ok"])

    result = NotificationAgentGraph(llm=fake_llm, notification_store=store).handle("show acknowledged notifications")

    assert [n["id"] for n in result.result["notifications"]] == [acked["id"]]


def test_no_status_wording_keeps_model_status_and_no_status_means_all(store):
    acked, open_ = _seed_one_acked_one_open(store)
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("list"), "ok"])

    result = NotificationAgentGraph(llm=fake_llm, notification_store=store).handle("show all notifications")

    assert result.parsed["status"] is None
    assert len(result.result["notifications"]) == 2


def test_status_wording_does_not_touch_send_or_acknowledge(store):
    created = store.create_notification("Thing", "", "low")
    fake_llm = _FakeChatSummarizer(replies=[_parse_reply("acknowledge", notification_id=created["id"]), "ok"])

    result = NotificationAgentGraph(llm=fake_llm, notification_store=store).handle(
        "acknowledge notification 1, it was pending"
    )

    assert result.parsed["status"] is None
    assert store.list_notifications()[0]["status"] == "acknowledged"


# --- Follow-up to #49: model-invented count claims are stripped ----------------


def test_invented_showing_claim_stripped_from_send_answer(store):
    reply = _parse_reply("send", subject="Structuring on case 1", severity="high")
    agent = NotificationAgentGraph(
        llm=_FakeChatSummarizer(replies=[reply, "Notification #1 logged. (Note: Showing 1 of 1)"]),
        notification_store=store,
    )
    result = agent.handle("notify the officer, urgent")
    assert "howing" not in result.answer
    assert "#1" in result.answer


def test_model_showing_claim_replaced_by_code_notice_on_capped_list(store):
    for i in range(12):
        store.create_notification(f"s{i}", "b", "low")
    reply = _parse_reply("list")
    agent = NotificationAgentGraph(
        llm=_FakeChatSummarizer(replies=[reply, "Here they are. Showing 12 of 12 notifications."]),
        notification_store=store,
    )
    result = agent.handle("list notifications")
    assert "12 of 12" not in result.answer
    assert "Showing 10 of 12" in result.answer


# --- Issue #63: the reply must state the real stored id ----------------------


def _seed_ids(store, n):
    for i in range(n):
        store.create_notification(f"filler {i}", "", "low")


@pytest.mark.parametrize(
    "reply",
    [
        "I sent a notification to the Compliance Manager. Notification logged: #3",
        "Notification #3 was sent to the Compliance Manager.",
        "Logged: #3 for the Compliance Manager.",
    ],
)
def test_wrong_notification_id_in_reply_is_corrected_to_stored_id(store, reply):
    _seed_ids(store, 30)  # next real id is 31
    parse = _parse_reply("send", subject="fyi case 19", severity="low")
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[parse, reply]), notification_store=store)
    result = agent.handle("fyi notify compliance officer about case 19")
    stored = result.result["sent_notification"]["id"]
    assert stored == 31
    assert "#31" in result.answer
    assert "#3 " not in result.answer + " " and not result.answer.rstrip().endswith("#3")


def test_case_number_in_reply_is_not_rewritten_by_id_guard(store):
    _seed_ids(store, 30)
    parse = _parse_reply("send", subject="x", severity="low", case_id=None)
    reply = "Notification #31 logged about case #19."
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[parse, reply]), notification_store=store)
    assert agent.handle("x").answer == reply


# --- #106: "acknowledge it" resolves its id from the earlier turn ----------------

NOTE_CONTEXT = "User: notify the CCO about the structuring pattern on case 1\nAssistant: Notification logged: #3 to the Chief Compliance Officer about case 1."


def _ack(store, reply, request="acknowledge it", context=NOTE_CONTEXT):
    for _ in range(3):
        store.create_notification("Structuring pattern", "x", "high", "Chief Compliance Officer")
    fake = _FakeChatSummarizer(replies=[reply, "Acknowledged."])
    return NotificationAgentGraph(llm=fake, notification_store=store).handle(request, context=context), fake


def test_acknowledge_it_takes_the_id_the_earlier_turn_named(store):
    result, fake = _ack(store, _parse_reply("acknowledge", notification_id=3))
    assert store.get_notification(3)["status"] == "acknowledged"
    assert "Earlier conversation" in fake.calls[0]["user_message"]


def test_an_id_the_earlier_turn_never_named_acknowledges_nothing(store):
    result, _ = _ack(store, _parse_reply("acknowledge", notification_id=2))
    assert result.status == "failed" and all(n["status"] == "sent" for n in store.list_notifications())


def test_a_case_number_is_not_taken_for_a_notification_id(store):
    result, _ = _ack(store, _parse_reply("acknowledge", notification_id=1), context="Assistant: Opened case #1 for structuring.")
    assert result.status == "failed" and all(n["status"] == "sent" for n in store.list_notifications())


def test_without_context_the_acknowledge_id_is_not_checked_as_before(store):
    result, fake = _ack(store, _parse_reply("acknowledge", notification_id=2), request="acknowledge notification 2", context="")
    assert store.get_notification(2)["status"] == "acknowledged"
    assert "Earlier conversation" not in fake.calls[0]["user_message"]


@pytest.mark.parametrize("fields", [
    {"query": ["audit", "sar"]}, {"query": None}, {"query": 5},
])
def test_non_string_search_query_never_raises(store, fields):
    reply = _parse_reply("search", **fields)
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), notification_store=store)
    assert agent.handle("find audit notifications").answer


def test_list_valued_subject_never_raises(store):
    reply = _parse_reply("send", subject=["SAR", "deadline"], body="b", recipient="x")
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), notification_store=store)
    assert agent.handle("notify x about the SAR deadline").answer


# --- #116: named person, resend keeps original, no invented body ----------


def _agent(store, replies):
    return NotificationAgentGraph(llm=_FakeChatSummarizer(replies), notification_store=store)


def test_named_person_not_used_as_recipient_and_answer_says_so(store):
    reply = _parse_reply(
        "send", subject="QA-TEST structuring", severity="high",
        recipient="Chief Compliance Officer", named_person="Priya Fakeperson",
    )
    result = _agent(store, [reply, "Logged it for Priya Fakeperson with the body you provided."]).handle(
        "notify Priya Fakeperson (compliance officer) about it, high priority"
    )
    sent = result.result["sent_notification"]
    assert sent["recipient"] == "Chief Compliance Officer"  # severity routing, not a guessed role
    assert "'Priya Fakeperson' was not used" in result.answer
    assert "body" not in result.answer.lower().split("note:")[0]  # no claim about a body nobody gave


def test_role_guessed_for_named_person_is_dropped(store):
    reply = _parse_reply("send", subject="X", recipient="Chief Compliance Officer", named_person="Priya Fakeperson")
    result = _agent(store, [reply, "ok"]).handle("notify Priya Fakeperson about X")
    assert result.parsed["recipient"] is None
    assert result.result["sent_notification"]["recipient"] == "Compliance Manager"  # medium default


def test_named_role_alongside_person_is_kept(store):
    reply = _parse_reply("send", subject="X", recipient="Compliance Manager", named_person="Priya Fakeperson")
    result = _agent(store, [reply, "ok"]).handle("notify Priya Fakeperson, the compliance manager, about X")
    assert result.result["sent_notification"]["recipient"] == "Compliance Manager"


def test_urgent_to_test_person_states_not_used(store):
    reply = _parse_reply("send", subject="Case 33", severity="high", named_person="Test Person")
    result = _agent(store, [reply, "Notified."]).handle("send an urgent notification to Test Person about case 33")
    assert result.result["sent_notification"]["recipient"] == "Chief Compliance Officer"
    assert "'Test Person' was not used" in result.answer


@pytest.mark.parametrize("claimed", ["the CCO", "Compliance Manager", "someone not in the request"])
def test_named_person_must_be_a_person_in_the_request(store, claimed):
    reply = _parse_reply("send", subject="X", severity="low", named_person=claimed)
    result = _agent(store, [reply, "ok"]).handle("notify the CCO about X, low priority")
    assert result.parsed["named_person"] == ""
    assert "was not used" not in result.answer


def test_named_person_note_survives_llm_outage_template(store):
    from groq_llm import GroqUnavailable

    reply = _parse_reply("send", subject="X", severity="high", named_person="Test Person")
    llm = _ParseThenFail(reply)
    result = NotificationAgentGraph(llm=llm, notification_store=store).handle("urgent: notify Test Person about X")
    assert "'Test Person' was not used" in result.answer
    assert result.answer.rstrip().endswith("real person.)")


def test_resend_keeps_original_body_severity_and_case(store):
    orig = store.create_notification("Structuring QA-TEST", "Wk of Dec 7 pattern", "high", case_id=None)
    reply = _parse_reply("send", subject="Resend", body="", severity="medium", named_person="Priya Fakeperson")
    context = f"user: notify Priya about it\nassistant: Notification #{orig['id']} logged (high severity) to Chief Compliance Officer."
    agent = _agent(store, [reply, "Resent."])
    result = agent.handle("send it again to Priya Fakeperson", context=context)
    sent = result.result["sent_notification"]
    assert sent["id"] != orig["id"]
    assert (sent["subject"], sent["body"], sent["severity"]) == ("Structuring QA-TEST", "Wk of Dec 7 pattern", "high")
    assert result.result["resent_from"] == orig["id"]
    assert "'Priya Fakeperson' was not used" in result.answer


def test_resend_stated_severity_wins(store):
    orig = store.create_notification("S", "B", "high")
    reply = _parse_reply("send", subject="S", severity="low")
    result = _agent(store, [reply, "ok"]).handle(
        "resend it, low priority", context=f"assistant: Notification #{orig['id']} logged."
    )
    assert result.result["sent_notification"]["severity"] == "low"
    assert result.result["sent_notification"]["body"] == "B"


@pytest.mark.parametrize(
    "request_text, context",
    [
        ("send it again, low priority", ""),  # no earlier turn
        ("send it again, low priority", "assistant: Notification #1 and notification #2 were logged."),  # ambiguous
        ("send a new one, low priority", "assistant: Notification #1 logged."),  # no resend cue
        ("send it again, low priority", "assistant: Notification #99 logged."),  # unknown id
    ],
)
def test_resend_not_applied_without_one_clear_original(store, request_text, context):
    store.create_notification("Old", "old body", "high")
    reply = _parse_reply("send", subject="New", body="new body", severity="low")
    result = _agent(store, [reply, "ok"]).handle(request_text, context=context)
    sent = result.result["sent_notification"]
    assert (sent["subject"], sent["body"], sent["severity"]) == ("New", "new body", "low")
    assert "resent_from" not in result.result


def test_answer_never_mentions_body_when_none_exists(store):
    reply = _parse_reply("send", subject="X", severity="low")
    result = _agent(store, [reply, "Logged. Here is the body you provided. Done."]).handle("low priority notify X")
    assert "body" not in result.answer.lower()
