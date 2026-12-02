"""Owns the structured `.status` field every action agent returns from
`.handle()` ("ok" / "failed" / "rejected"), consumed by
OrchestratorGraph.dispatch_node (GitHub issue #20). Fake LLM, temp stores."""
import json
from types import SimpleNamespace

import pytest

from calendar_agent import CalendarAgentGraph
from calendar_store import CalendarStore
from case_agent import CaseAgentGraph
from case_store import CaseStore
from document_agent import DocumentAgentGraph
from document_store import DocumentStore
from email_agent import EmailAgentGraph
from email_store import EmailStore
from notification_agent import NotificationAgentGraph
from notification_store import NotificationStore


class _Llm:
    model_id = "fake"

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, system, user):
        return self.replies.pop(0) if self.replies else "ok"


def _build(name, tmp_path, replies):
    llm = _Llm(replies)
    if name == "calendar":
        return CalendarAgentGraph(llm=llm, calendar_store=CalendarStore(tmp_path / "c.json"))
    if name == "email":
        return EmailAgentGraph(llm=llm, email_store=EmailStore(tmp_path / "e.json"))
    if name == "case":
        return CaseAgentGraph(llm=llm, case_store=CaseStore(tmp_path / "k.json"))
    if name == "notification":
        return NotificationAgentGraph(llm=llm, notification_store=NotificationStore(tmp_path / "n.json"))
    return DocumentAgentGraph(llm=llm, store=DocumentStore(tmp_path / "d.json"))


_LIST = {"calendar": "list_events", "email": "list", "case": "list", "notification": "list", "document": "list"}
_NAMES = ["calendar", "email", "case", "notification", "document"]


@pytest.mark.parametrize("name", _NAMES)
def test_unparseable_request_has_failed_status(tmp_path, name):
    result = _build(name, tmp_path, ["not json at all"]).handle("x")
    assert result.status == "failed"


@pytest.mark.parametrize("name", _NAMES)
def test_store_failure_has_failed_status(tmp_path, name):
    agent = _build(name, tmp_path, [json.dumps({"intent": _LIST[name]}), "ok"])
    store_attr = {"calendar": "calendar_store", "email": "email_store", "case": "case_store",
                  "notification": "notification_store", "document": "store"}[name]
    path = getattr(agent, store_attr).path if hasattr(getattr(agent, store_attr), "path") else None
    assert path is not None
    path.write_text("{corrupt!!")
    assert agent.handle("list everything").status == "failed"


@pytest.mark.parametrize("name", _NAMES)
def test_successful_list_has_ok_status(tmp_path, name):
    result = _build(name, tmp_path, [json.dumps({"intent": _LIST[name], "date_phrase": "2030-01-02"}), "nothing here"]).handle("list")
    assert result.status == "ok"


class _NoCases:
    def get_case(self, case_id):
        from case_store import CaseStoreError

        raise CaseStoreError(f"no case with id {case_id}")


def test_blocked_notification_send_has_rejected_status(tmp_path):
    llm = _Llm([json.dumps({"intent": "send", "subject": "S", "severity": "high", "case_id": 42}), "Sent!"])
    agent = NotificationAgentGraph(llm=llm, notification_store=NotificationStore(tmp_path / "n.json"), case_store=_NoCases())
    result = agent.handle("notify")
    assert "send_blocked" in result.result
    assert result.status == "rejected"


def test_blocked_document_submit_has_rejected_status(tmp_path):
    llm = _Llm([json.dumps({"intent": "submit", "title": "T", "case_id": 42}), "Submitted!"])
    agent = DocumentAgentGraph(llm=llm, store=DocumentStore(tmp_path / "d.json"), case_store=_NoCases())
    result = agent.handle("submit")
    assert "submit_blocked" in result.result
    assert result.status == "rejected"
