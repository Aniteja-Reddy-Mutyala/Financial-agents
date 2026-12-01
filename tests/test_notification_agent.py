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


@pytest.mark.parametrize("cue", ["urgent", "URGENTLY", "critical", "low priority", "routine", "asap", "heads-up", "minor"])
def test_stated_severity_is_kept_when_request_has_a_cue(store, cue):
    reply = _parse_reply("send", subject="X", recipient="Chief Compliance Officer", severity="low")
    agent = NotificationAgentGraph(llm=_FakeChatSummarizer(replies=[reply, "ok"]), notification_store=store)

    result = agent.handle(f"notify the CCO, {cue}")

    assert result.parsed["severity"] == "low"
    assert result.result["sent_notification"]["severity"] == "low"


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


# --- Case-id check (warn, never block) --------------------------------------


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
    assert "case_warning" not in result.result
    assert spy.lookups == [1]


def test_send_with_missing_case_warns_but_still_sends(store):
    result, llm = _send(store, _SpyCaseStore(), case_id=42)
    assert result.result["case_warning"] == "no case with id 42"
    assert len(store.list_notifications()) == 1
    assert store.list_notifications()[0]["case_id"] == 42
    assert "case_warning" in llm.calls[1]["user_message"]
    assert any("case warning" in line for line in result.trace)


def test_missing_case_warning_appears_in_template_fallback(store):
    agent = NotificationAgentGraph(
        llm=_ParseThenFail(_parse_reply("send", subject="S", case_id=9)),
        notification_store=store,
        case_store=_SpyCaseStore(),
    )
    assert "no case with id 9" in agent.handle("notify").answer


@pytest.mark.parametrize("exc", [OSError("disk gone"), json.JSONDecodeError("bad", "", 0)])
def test_broken_case_store_degrades_to_no_check(store, exc):
    result, _ = _send(store, _SpyCaseStore(exc=exc), case_id=1)
    assert "case_warning" not in result.result
    assert len(store.list_notifications()) == 1


def test_send_without_case_id_does_no_lookup(store):
    spy = _SpyCaseStore()
    result, _ = _send(store, spy)
    assert spy.lookups == []
    assert "case_warning" not in result.result


def test_default_case_store_is_used_only_if_its_file_exists(store, tmp_path, monkeypatch):
    import notification_agent
    from case_store import CaseStore

    # No file: no check, and the file is NOT created as a side effect.
    missing = tmp_path / "cases_dir" / "cases.json"
    monkeypatch.setattr(notification_agent, "DEFAULT_CASE_STORE_PATH", missing)
    result, _ = _send(store, None, case_id=5)
    assert "case_warning" not in result.result
    assert not missing.exists() and not missing.parent.exists()

    # File exists (empty): the missing case is flagged.
    path = tmp_path / "cases.json"
    CaseStore(path)
    monkeypatch.setattr(notification_agent, "DEFAULT_CASE_STORE_PATH", path)
    result, _ = _send(store, None, case_id=5)
    assert result.result["case_warning"] == "no case with id 5"

    # Corrupt file: silently no check.
    path.write_text("{not json")
    result, _ = _send(store, None, case_id=5)
    assert "case_warning" not in result.result


# --- Case warning always reaches the user; synthesis hygiene -------------------


def _send_with_missing_case(store, model_reply):
    reply = _parse_reply("send", subject="Wire check", recipient="Chief Compliance Officer", severity="high", case_id=888)
    fake_llm = _FakeChatSummarizer(replies=[reply, model_reply])
    return NotificationAgentGraph(llm=fake_llm, notification_store=store, case_store=_EmptyCaseStore()).handle(
        "notify the CCO about the wire check on case 888, it's urgent"
    )


class _EmptyCaseStore:
    def get_case(self, case_id):
        from case_store import CaseStoreError

        raise CaseStoreError(f"no case with id {case_id}")


def test_case_warning_is_appended_when_the_model_omits_it(store):
    # Regression from live Bedrock testing: Nova's reply for a notification
    # about a nonexistent case never mentioned it.
    result = _send_with_missing_case(
        store, "Sent #1 to the CCO about case 888.\n(Local demo notification log — nothing delivered.)"
    )

    assert "no case with id 888" in result.answer
    assert "the notification was still sent" in result.answer
    assert result.answer.rstrip().endswith("nothing delivered.)")  # disclaimer stays last


def test_case_warning_goes_after_a_paragraph_that_ends_with_the_disclaimer(store):
    # Live Bedrock replied with one paragraph ending in the disclaimer; the
    # note must not be inserted above the whole paragraph.
    model_reply = "Sent #1 about case 888. This is a local demo notification log: nothing was delivered."
    result = _send_with_missing_case(store, model_reply)

    assert result.answer.startswith(model_reply)
    assert result.answer.endswith("the notification was still sent.")


def test_case_warning_without_a_disclaimer_line_is_appended_at_the_end(store):
    result = _send_with_missing_case(store, "Sent #1 to the CCO about case 888.")

    assert result.answer.endswith("the notification was still sent.")


@pytest.mark.parametrize(
    "model_reply",
    ["Sent. Note case 888 does not exist.", "Sent; I couldn't find case 888.", "Sent. There is no case with id 888."],
)
def test_case_warning_is_not_duplicated_when_the_model_already_says_it(store, model_reply):
    result = _send_with_missing_case(store, model_reply)

    assert result.answer == model_reply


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

