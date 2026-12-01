"""Full-graph tests for DocumentAgentGraph with a fake LLM and a real
DocumentStore on a tmp_path file (no network, no AWS). Tests plumbing:
intent routing, parse/synthesize failure fallbacks, store failures."""
import json

import pytest

from document_agent import DocumentAgentGraph, _default_llm
from document_store import DocumentStore
from groq_llm import GroqUnavailable


class _Fake:
    model_id = "fake-test-model"

    def __init__(self, replies=None):
        self.replies = replies
        self.calls = []

    def chat(self, system_prompt, user_message):
        self.calls.append(user_message)
        if isinstance(self.replies, list):
            return self.replies[len(self.calls) - 1]
        return self.replies or "fake synthesized answer"


class _Failing:
    model_id = "fake-test-model"

    def __init__(self, exc):
        self.exc = exc

    def chat(self, system_prompt, user_message):
        raise self.exc


class _ParseThenFail:
    model_id = "fake-test-model"

    def __init__(self, parse_reply):
        self.parse_reply = parse_reply
        self.n = 0

    def chat(self, system_prompt, user_message):
        self.n += 1
        if self.n == 1:
            return self.parse_reply
        raise GroqUnavailable("simulated outage")


def _parse(intent, **fields):
    base = {
        "intent": intent,
        "document_id": None,
        "decision": "",
        "title": "",
        "doc_type": "",
        "notes": "",
        "reviewer": "",
        "case_id": None,
        "status": "",
        "query": "",
    }
    base.update(fields)
    return json.dumps(base)


@pytest.fixture
def store(tmp_path):
    return DocumentStore(tmp_path / "documents.json")


def _agent(store, replies):
    return DocumentAgentGraph(llm=_Fake(replies), store=store)


def test_submit_creates_document_routed_by_type(store):
    r = _agent(store, [_parse("submit", title="Q3 access log", doc_type="hipaa_access_log"), "done"]).handle("x")
    d = store.get_document(1)
    assert d["reviewer"] == "Chief Compliance Officer"
    assert d["status"] == "pending"
    assert r.answer == "done"


def test_submit_explicit_reviewer_and_invalid_values_cleaned(store):
    _agent(
        store,
        [_parse("submit", title="T", doc_type="weird", reviewer="records analyst", case_id="abc", status="bad"), "ok"],
    ).handle("x")
    d = store.get_document(1)
    assert d["doc_type"] == "other"
    assert d["reviewer"] == "Records Analyst"
    assert d["case_id"] is None


def test_submit_without_title_uses_static_fallback(store):
    r = _agent(store, [_parse("submit")]).handle("x")
    assert "need a title" in r.answer
    assert store.list_documents() == []


@pytest.mark.parametrize("title", ["Document for Review", "document", "A Record for Review", "  ", "Untitled"])
def test_submit_with_invented_placeholder_title_creates_no_record_and_asks_for_title(store, title):
    # e2e failure:missing-title — the LLM invented "Document for Review".
    r = _agent(store, [_parse("submit", title=title)]).handle("submit a document for review")
    assert "need a title" in r.answer
    assert store.list_documents() == []


def test_submit_with_real_title_containing_generic_words_is_kept(store):
    r = _agent(store, [_parse("submit", title="Q3 HIPAA access log review"), "ok"]).handle("x")
    assert store.get_document(1)["title"] == "Q3 HIPAA access log review"


def test_sign_off_approves(store):
    store.submit_document("T")
    r = _agent(store, [_parse("sign_off", document_id="1", decision="approved", notes="fine"), "ok"]).handle("x")
    assert store.get_document(1)["status"] == "approved"
    assert r.answer == "ok"


def test_sign_off_unknown_id_is_explained_not_a_store_error(store):
    fake = _Fake([_parse("sign_off", document_id=9, decision="rejected"), "no such doc"])
    r = DocumentAgentGraph(llm=fake, store=store).handle("x")
    assert r.answer == "no such doc"
    assert len(fake.calls) == 2
    assert "no document with id 9" in fake.calls[1]


def test_sign_off_already_reviewed_is_rejected_outcome(store):
    store.submit_document("T")
    store.review_document(1, "approved")
    fake = _Fake([_parse("sign_off", document_id=1, decision="rejected"), "already done"])
    r = DocumentAgentGraph(llm=fake, store=store).handle("x")
    assert r.answer == "already done"
    assert store.get_document(1)["status"] == "approved"


def test_sign_off_template_fallback_names_problem(store):
    llm = _ParseThenFail(_parse("sign_off", document_id=5, decision="approved"))
    r = DocumentAgentGraph(llm=llm, store=store).handle("x")
    assert "no document with id 5" in r.answer


@pytest.mark.parametrize(
    "reply",
    [_parse("sign_off", decision="approved"), _parse("sign_off", document_id=1), _parse("sign_off", document_id=1, decision="maybe")],
)
def test_sign_off_missing_id_or_decision_uses_static_fallback(store, reply):
    r = _agent(store, [reply]).handle("x")
    assert "couldn't understand" in r.answer


def test_search_and_list(store):
    store.submit_document("Alpha log")
    store.submit_document("Beta record", "fda_record")
    fake = _Fake([_parse("search", query="alpha"), "found"])
    DocumentAgentGraph(llm=fake, store=store).handle("x")
    assert "Alpha log" in fake.calls[1] and "Beta" not in fake.calls[1]
    fake = _Fake([_parse("list", doc_type="fda_record", status="pending"), "listed"])
    DocumentAgentGraph(llm=fake, store=store).handle("x")
    assert "Beta record" in fake.calls[1] and "Alpha" not in fake.calls[1]


def test_list_invalid_filters_ignored(store):
    store.submit_document("A")
    r = _agent(store, [_parse("list", status="bogus", reviewer="Bob"), "ok"]).handle("x")
    assert r.answer == "ok"


def test_synthesize_failure_falls_back_to_template(store):
    store.submit_document("Alpha log")
    r = DocumentAgentGraph(llm=_ParseThenFail(_parse("list")), store=store).handle("x")
    assert "#1" in r.answer and "Alpha log" in r.answer
    assert "Local demo" in r.answer


def test_template_empty_search(store):
    r = DocumentAgentGraph(llm=_ParseThenFail(_parse("search", query="zzz")), store=store).handle("x")
    assert "No documents" in r.answer and "zzz" in r.answer


def test_submit_template_fallback(store):
    r = DocumentAgentGraph(llm=_ParseThenFail(_parse("submit", title="T")), store=store).handle("x")
    assert "Submitted document #1" in r.answer


def test_parse_failure_on_llm_unavailable(store):
    r = DocumentAgentGraph(llm=_Failing(GroqUnavailable("down")), store=store).handle("x")
    assert "couldn't understand" in r.answer
    assert "down" not in r.answer
    assert any("down" in line for line in r.trace)


@pytest.mark.parametrize("reply", ["not json", "[]", json.dumps({"intent": "bogus"}), _parse("none")])
def test_parse_failure_on_bad_reply(store, reply):
    r = _agent(store, [reply]).handle("x")
    assert "couldn't understand" in r.answer


_REPLIES = [
    (_parse("submit", title="Q3 log"), "submit_document"),
    (_parse("sign_off", document_id=1, decision="approved"), "review_document"),
    (_parse("search", query="a"), "search_documents"),
    (_parse("list"), "list_documents"),
]


@pytest.mark.parametrize("reply, method", _REPLIES)
def test_store_oserror_falls_back_to_static_answer(store, monkeypatch, reply, method):
    def _broken(*a, **k):
        raise OSError("simulated disk error")

    monkeypatch.setattr(store, method, _broken)
    fake = _Fake([reply])
    r = DocumentAgentGraph(llm=fake, store=store).handle("x")
    assert "couldn't reach the local document review log" in r.answer
    assert len(fake.calls) == 1


@pytest.mark.parametrize("reply, _method", _REPLIES)
def test_corrupted_store_file_falls_back_to_static_answer(tmp_path, reply, _method):
    p = tmp_path / "documents.json"
    p.write_text("{not valid json!!!")
    r = DocumentAgentGraph(llm=_Fake([reply]), store=DocumentStore(p)).handle("x")
    assert "couldn't reach the local document review log" in r.answer
    assert any("document store unavailable" in line for line in r.trace)


@pytest.mark.parametrize("text", ["", "   ", "!!!", "x" * 5000, "文書を確認"])
def test_edge_case_requests_never_crash(store, text):
    r = _agent(store, ["not json"]).handle(text)
    assert r.answer and r.trace


def test_default_llm_provider_selection(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert type(_default_llm()).__name__ == "BedrockSummarizer"
    monkeypatch.setenv("LLM_PROVIDER", "GROQ")
    assert type(_default_llm()).__name__ == "GroqSummarizer"
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(ValueError):
        _default_llm()


# --- Case-id check (positively-missing case blocks the submit) --------------------------------------


@pytest.fixture(autouse=True)
def _no_real_case_store(tmp_path, monkeypatch):
    """Point the default Case store at a nonexistent path so no test ever
    reads (or creates) the real data/cases.json."""
    import document_agent

    monkeypatch.setattr(document_agent, "DEFAULT_CASE_STORE_PATH", tmp_path / "no_such_dir" / "cases.json")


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


def _submit(store, case_store, reply="ok", **fields):
    fields.setdefault("title", "Q3 log")
    llm = _Fake([_parse("submit", **fields), reply])
    return DocumentAgentGraph(llm=llm, store=store, case_store=case_store).handle("x"), llm


def test_submit_with_existing_case_still_submits(store):
    spy = _SpyCaseStore(cases={1: {"id": 1}})
    r, _ = _submit(store, spy, case_id=1)
    assert "submitted_document" in r.result and "submit_blocked" not in r.result
    assert store.get_document(1)["case_id"] == 1
    assert spy.lookups == [1]


def test_submit_with_missing_case_is_blocked_no_record_no_synthesis_call(store):
    r, llm = _submit(store, _SpyCaseStore(), reply="Submitted document #1 for review!", case_id=42)
    assert r.result == {"submit_blocked": "no case with id 42"}
    assert store.list_documents() == []  # nothing created
    assert len(llm.calls) == 1  # only the parse call; no synthesis call
    assert "no case with id 42" in r.answer
    assert "didn't submit" in r.answer
    assert "Submitted document" not in r.answer
    assert any("submit blocked" in line for line in r.trace)


def test_blocked_submit_answer_never_says_submitted_even_when_llm_down(store):
    agent = DocumentAgentGraph(
        llm=_ParseThenFail(_parse("submit", title="T", case_id=9)), store=store, case_store=_SpyCaseStore()
    )
    answer = agent.handle("x").answer
    assert "no case with id 9" in answer and "didn't submit" in answer
    assert store.list_documents() == []


@pytest.mark.parametrize("exc", [OSError("disk gone"), json.JSONDecodeError("bad", "", 0)])
def test_broken_case_store_degrades_to_no_check(store, exc):
    r, _ = _submit(store, _SpyCaseStore(exc=exc), case_id=1)
    assert "submit_blocked" not in r.result
    assert store.get_document(1)["status"] == "pending"


def test_submit_without_case_id_does_no_lookup(store):
    spy = _SpyCaseStore()
    r, _ = _submit(store, spy)
    assert spy.lookups == []
    assert "submit_blocked" not in r.result and store.get_document(1)["status"] == "pending"


def test_default_case_store_not_created_as_side_effect(store, tmp_path):
    import document_agent

    r, _ = _submit(store, None, case_id=5)
    assert "submit_blocked" not in r.result
    assert not document_agent.DEFAULT_CASE_STORE_PATH.exists()
