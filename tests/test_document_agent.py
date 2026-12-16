"""Full-graph tests for DocumentAgentGraph with a fake LLM and a real
DocumentStore on a tmp_path file (no network, no AWS). Tests plumbing:
intent routing, parse/synthesize failure fallbacks, store failures."""
import json

import pytest

from document_agent import _DECISION_CUE, DocumentAgentGraph, _default_llm
from document_store import DocumentStore
from groq_llm import GroqUnavailable


def _evidence_from(user_message: str) -> str:
    """What a well-behaved parse model quotes: the clause from the first decision word,
    taken from the <user_message> block when there is one, else <request>."""
    for tag in ("user_message", "request"):
        if f"<{tag}>" in user_message:
            text = user_message.split(f"<{tag}>\n", 1)[1].split(f"\n</{tag}>", 1)[0]
            break
    else:
        return ""
    m = _DECISION_CUE.search(text)
    if not m:
        return text.split()[-1] if text.split() else ""
    return text[m.start():].split("\n")[0].split(",")[0].split("?")[0].strip()


def _fill(reply, user_message):
    if isinstance(reply, str) and "@auto" in reply:
        return reply.replace("@auto", json.dumps(_evidence_from(user_message))[1:-1])
    return reply


class _Fake:
    model_id = "fake-test-model"

    def __init__(self, replies=None):
        self.replies = replies
        self.calls = []

    def chat(self, system_prompt, user_message):
        self.calls.append(user_message)
        if isinstance(self.replies, list):
            return _fill(self.replies[len(self.calls) - 1], user_message)
        return _fill(self.replies, user_message) or "fake synthesized answer"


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
            return _fill(self.parse_reply, user_message)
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
    if intent == "sign_off" and "decision_requested" not in base:
        # "@auto": the fake model quotes the user's own decision words (see _evidence_from).
        base["decision_evidence"] = base.get("decision_evidence", "@auto")
        base["decision_requested"] = {"approved": "approve", "rejected": "reject"}.get(base["decision"], "none")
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
    r = _agent(store, [_parse("sign_off", document_id="1", decision="approved", notes="fine"), "ok"]).handle("approve document 1")
    assert store.get_document(1)["status"] == "approved"
    assert r.answer == "ok"


def test_sign_off_unknown_id_is_explained_not_a_store_error(store):
    fake = _Fake([_parse("sign_off", document_id=9, decision="rejected"), "no such doc"])
    r = DocumentAgentGraph(llm=fake, store=store).handle("reject document 9")
    assert r.answer.startswith("I did not sign off that document: no document with id 9")
    assert r.status == "rejected"
    assert len(fake.calls) == 1  # fixed answer, no synthesis call (#48)


def test_sign_off_already_reviewed_is_rejected_outcome(store):
    store.submit_document("T")
    store.review_document(1, "approved")
    fake = _Fake([_parse("sign_off", document_id=1, decision="rejected"), "already done"])
    r = DocumentAgentGraph(llm=fake, store=store).handle("reject document 1")
    assert r.answer.startswith("I did not sign off") and "already approved" in r.answer
    assert r.status == "rejected"
    assert store.get_document(1)["status"] == "approved"


def test_sign_off_template_fallback_names_problem(store):
    llm = _ParseThenFail(_parse("sign_off", document_id=5, decision="approved"))
    r = DocumentAgentGraph(llm=llm, store=store).handle("approve document 5")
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
    r = DocumentAgentGraph(llm=fake, store=store).handle("approve document 1 / list / search")
    assert "couldn't reach the local document review log" in r.answer
    assert len(fake.calls) == 1


@pytest.mark.parametrize("reply, _method", _REPLIES)
def test_corrupted_store_file_falls_back_to_static_answer(tmp_path, reply, _method):
    p = tmp_path / "documents.json"
    p.write_text("{not valid json!!!")
    r = DocumentAgentGraph(llm=_Fake([reply]), store=DocumentStore(p)).handle("approve document 1 / list / search")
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


# --- issue #26: status lookups degrade to a read-only search -----------------


def _seeded(store):
    store.submit_document("Q3 HIPAA access log", "hipaa_access_log")
    store.submit_document("Q3 audit trail review", "fda_record")
    store.submit_document("Electronic signature manifest", "fda_record")


@pytest.mark.parametrize(
    "reply",
    [
        _parse("sign_off"),
        _parse("sign_off", decision="approved"),
        _parse("sign_off", document_id=1),
        _parse("sign_off", document_id=2, decision="approved"),  # id not in the text
        _parse("none"),
    ],
)
def test_status_lookup_misparse_degrades_to_search_and_writes_nothing(store, reply):
    _seeded(store)
    before = store.list_documents()
    fake = _Fake([reply, "found it"])
    r = DocumentAgentGraph(llm=fake, store=store).handle("Is the Q3 audit trail sign-off done?")
    assert r.answer == "found it"
    assert "Q3 audit trail review" in fake.calls[1]
    assert store.list_documents() == before
    assert all(d["status"] == "pending" for d in store.list_documents())


def test_degraded_search_ignores_llm_filters_and_generic_words(store):
    _seeded(store)
    fake = _Fake([_parse("none", status="approved", doc_type="other"), "ok"])
    DocumentAgentGraph(llm=fake, store=store).handle("What is the review status of the electronic signature manifest")
    assert "Electronic signature manifest" in fake.calls[1] and "HIPAA" not in fake.calls[1]


def test_degraded_search_no_match_is_empty_not_error(store):
    _seeded(store)
    r = DocumentAgentGraph(llm=_ParseThenFail(_parse("none")), store=store).handle("Was the BSA training record rejected?")
    assert "No documents" in r.answer


@pytest.mark.parametrize("request_text", ["x", "hello there", "!!!"])
def test_none_without_status_cue_still_asks_to_rephrase(store, request_text):
    r = _agent(store, [_parse("none")]).handle(request_text)
    assert "couldn't understand" in r.answer


def test_sign_off_with_id_not_in_text_and_no_cue_never_executes(store):
    store.submit_document("T")
    r = _agent(store, [_parse("sign_off", document_id=1, decision="approved")]).handle("looks fine, go ahead")
    assert store.get_document(1)["status"] == "pending"
    assert "couldn't understand" in r.answer


@pytest.mark.parametrize("text, decision", [("approve document review 2", "approved"), ("reject document #2 because of gaps", "rejected")])
def test_genuine_sign_off_still_executes(store, text, decision):
    _seeded(store)
    r = _agent(store, [_parse("sign_off", document_id=2, decision=decision), "done"]).handle(text)
    assert store.get_document(2)["status"] == decision
    assert r.answer == "done"


@pytest.mark.parametrize("reply", [
    _parse("submit", title="Movie review"),
    _parse("sign_off", document_id=1, decision="approved"),
])
def test_read_only_blocks_writes_even_with_user_typed_id(store, reply):
    store.submit_document("Q3 HIPAA access log")
    r = DocumentAgentGraph(llm=_Fake([reply, "ok"]), store=store).handle("approve document 1", read_only=True)
    assert [d["status"] for d in store.list_documents()] == ["pending"] and len(store.list_documents()) == 1
    assert r.answer == "ok"


def test_read_only_still_allows_search_and_list(store):
    store.submit_document("Alpha log")
    fake = _Fake([_parse("list"), "listed"])
    DocumentAgentGraph(llm=fake, store=store).handle("show reviews", read_only=True)
    assert "Alpha log" in fake.calls[1]


def test_direct_genuine_actions_unchanged_when_not_read_only(store):
    r = _agent(store, [_parse("submit", title="Q3 HIPAA access log"), "ok"]).handle("submit the Q3 HIPAA access log for review")
    assert store.get_document(1)["title"] == "Q3 HIPAA access log"
    _agent(store, [_parse("sign_off", document_id=1, decision="approved"), "ok"]).handle("approve review 1")
    assert store.get_document(1)["status"] == "approved"


@pytest.mark.parametrize("query", ["review 1", "Document #1", "1", "doc 1?", "review number 1"])
def test_search_by_id_reference_returns_that_document(store, query):
    store.submit_document("Q3 HIPAA access log", "hipaa_access_log")
    store.submit_document("Other")
    fake = _Fake([_parse("search", query=query), "found"])
    r = DocumentAgentGraph(llm=fake, store=store).handle("whats the status of that one?")
    assert [d["id"] for d in r.result["documents"]] == [1]


def test_search_by_missing_id_reference_is_empty_not_text_search(store):
    store.submit_document("Review 7 notes")  # title text must not match an id lookup
    r = DocumentAgentGraph(llm=_ParseThenFail(_parse("search", query="review 7")), store=store).handle("x")
    assert r.result["documents"] == []


# --- issue #54: a status question must never approve/reject -----------------


@pytest.mark.parametrize("decision", ["approved", "rejected"])
@pytest.mark.parametrize("text", [
    "Is it approved yet?",
    "has it been approved?",
    "was it signed off yet",
    "is it approved yet for document #1 (Q3 HIPAA access log)",  # a planner rewrite
    "what's the status of document 1",
    "Should I approve it?",
    'Has anyone signed off on it? ("it" refers to the outcome of this other request: submitted #1)',
])
def test_status_question_misparsed_as_sign_off_never_mutates_and_is_logged(store, text, decision):
    store.submit_document("Q3 HIPAA access log")
    fake = _Fake([_parse("sign_off", document_id=1, decision=decision), "still pending"])
    r = DocumentAgentGraph(llm=fake, store=store).handle(text)
    assert store.get_document(1)["status"] == "pending"
    assert "reviewed document" not in " ".join(r.trace)
    # A plain "status of document 1" lookup is read in code (#59) and never reaches the model at all.
    assert any(
        ("read-only search" in t and "explicit decision" in t) or "read in code" in t or "resolving it in code" in t
        for t in r.trace
    )


def test_sign_off_without_any_decision_cue_or_status_cue_asks_to_rephrase(store):
    store.submit_document("T")
    r = _agent(store, [_parse("sign_off", document_id=1, decision="approved")]).handle("go ahead with document 1")
    assert store.get_document(1)["status"] == "pending"
    assert "couldn't understand" in r.answer


@pytest.mark.parametrize("text, decision", [
    ("approve review 2", "approved"),
    ("sign off as approved on document 2 with note looks fine", "approved"),
    ("reject document 2", "rejected"),
    ("Sorry, the Q3 log was approved by the officer, please sign off as approved on document 2", "approved"),
    ("Can you approve document 2?", "approved"),
    ("please mark document 2 as rejected", "rejected"),
])
def test_explicit_sign_offs_still_execute(store, text, decision):
    _seeded(store)
    r = _agent(store, [_parse("sign_off", document_id=2, decision=decision), "done"]).handle(text)
    assert store.get_document(2)["status"] == decision
    assert r.answer == "done"


# --- #54 follow-up: the planner's imperative rewrite must not hide a status question


@pytest.mark.parametrize("original", ["is that one done", "is that one finished?", "are we done with it?", "done with that one yet?"])
@pytest.mark.parametrize("rewrite", ["approve document review 1", "approve document 1"])
def test_rewritten_imperative_of_a_status_question_never_mutates(store, original, rewrite):
    store.submit_document("Q3 HIPAA access log")
    fake = _Fake([_parse("sign_off", document_id=1, decision="approved"), "still pending"])
    r = DocumentAgentGraph(llm=fake, store=store).handle(rewrite, original_query=original)
    assert store.get_document(1)["status"] == "pending"
    assert any("read-only search" in t for t in r.trace)


@pytest.mark.parametrize("text, original, decision", [
    ("approve document 1", "approve document 1", "approved"),
    ("reject document 1", "reject document 1", "rejected"),
    ("sign off review 1 as approved with note no anomalies", "sign off review 1 as approved with note no anomalies", "approved"),
    ("can you approve document 1?", "can you approve document 1?", "approved"),
    ("approve document review 1", "ok approve that one", "approved"),  # original has its own cue
])
def test_legit_sign_off_with_original_query_still_executes(store, text, original, decision):
    store.submit_document("Q3 HIPAA access log")
    DocumentAgentGraph(llm=_Fake([_parse("sign_off", document_id=1, decision=decision), "ok"]), store=store).handle(
        text, original_query=original
    )
    assert store.get_document(1)["status"] == decision


def test_no_original_query_keeps_old_behavior(store):
    store.submit_document("T")
    DocumentAgentGraph(llm=_Fake([_parse("sign_off", document_id=1, decision="approved"), "ok"]), store=store).handle("approve document 1")
    assert store.get_document(1)["status"] == "approved"


_NO_ID = "Sorry, the Q3 log was approved by the officer, please sign off as approved"


def test_id_less_sign_off_resolves_the_single_matching_pending_document(store):
    store.submit_document("Q3 HIPAA access log")
    r = DocumentAgentGraph(llm=_Fake([_parse("sign_off", document_id=1, decision="approved"), "ok"]), store=store).handle(_NO_ID, original_query=_NO_ID)
    assert store.get_document(1)["status"] == "approved"
    assert r.answer == "ok"


@pytest.mark.parametrize("titles", [
    ["Q3 HIPAA access log", "Q3 FDA record"],  # two pending: ambiguous
    ["Q2 HIPAA access log"],  # digit word disagrees with the title
    ["Vendor contract"],  # no shared word
])
def test_id_less_sign_off_that_cannot_be_resolved_safely_does_nothing(store, titles):
    for t in titles:
        store.submit_document(t)
    r = DocumentAgentGraph(llm=_Fake([_parse("sign_off", document_id=1, decision="approved"), "could not"]), store=store).handle(_NO_ID)
    assert all(d["status"] == "pending" for d in store.list_documents())
    assert r.result["rejected"].startswith("I could not tell which document")


def test_id_less_status_question_is_still_read_only(store):
    store.submit_document("Q3 HIPAA access log")
    DocumentAgentGraph(llm=_Fake([_parse("sign_off", document_id=1, decision="approved"), "pending"]), store=store).handle("was the Q3 log approved yet")
    assert store.get_document(1)["status"] == "pending"


# --- #52: "is it approved yet?" / "that one" resolves to the pending document, read-only


def _two_docs(store):
    store.submit_document("Vendor contract")
    store.review_document(1, "approved")
    store.submit_document("Q3 HIPAA access log")  # id 2, the pending one


@pytest.mark.parametrize("parse_reply", [
    _parse("search", query="that one"),  # nothing matches
    _parse("search", query="", status="approved"),  # status filter from the question wording
    _parse("none"),
    _parse("sign_off", document_id=2, decision="approved"),  # misparse: must not write
    _parse("list", status="approved"),
])
@pytest.mark.parametrize("text", ["Is it approved yet?", "whats the status of that one?", "Has anyone approved the document yet?"])
def test_referential_status_question_resolves_to_pending_document_read_only(store, text, parse_reply):
    _two_docs(store)
    r = DocumentAgentGraph(llm=_Fake([parse_reply, "it is pending"]), store=store).handle(text)
    assert [d["id"] for d in r.result["documents"]] == [2]
    assert r.result["documents"][0]["status"] == "pending"
    assert store.get_document(2)["status"] == "pending"
    assert not r.result.get("not_found")


def test_referent_resolves_from_orchestrator_context_over_most_recent(store):
    store.submit_document("Q3 HIPAA access log")
    store.submit_document("Vendor contract")  # newer, also pending
    request = 'Is it approved yet? ("it" refers to the outcome of this other request: submit the Q3 HIPAA access log for review)'
    r = DocumentAgentGraph(llm=_Fake([_parse("search", status="approved"), "pending"]), store=store).handle(request)
    assert [d["id"] for d in r.result["documents"]] == [1]


def test_referential_question_with_no_pending_uses_most_recent_document(store):
    store.submit_document("Old log")
    store.submit_document("New log")
    store.review_document(2, "approved")
    store.review_document(1, "rejected")
    r = DocumentAgentGraph(llm=_Fake([_parse("search", query="that one"), "x"]), store=store).handle("whats the status of that one?")
    assert [d["id"] for d in r.result["documents"]] == [2]


def test_status_question_with_wrong_status_filter_retries_without_it(store):
    _two_docs(store)
    r = DocumentAgentGraph(llm=_Fake([_parse("search", query="Q3 HIPAA", status="approved"), "pending"]), store=store).handle(
        "Check whether the Q3 HIPAA access log is approved?"
    )
    assert [d["id"] for d in r.result["documents"]] == [2]
    assert store.get_document(2)["status"] == "pending"


def test_planner_style_rewrite_without_question_mark_also_retries_without_status(store):
    _two_docs(store)
    r = DocumentAgentGraph(llm=_Fake([_parse("search", query="Q3 HIPAA", status="approved"), "pending"]), store=store).handle(
        "Check whether the Q3 HIPAA access log is approved"
    )
    assert [d["id"] for d in r.result["documents"]] == [2]


def test_named_document_that_does_not_exist_is_not_resolved_to_another(store):
    _two_docs(store)
    r = DocumentAgentGraph(llm=_Fake([_parse("search", query="Zebra audit"), "none"]), store=store).handle(
        "Is the Zebra audit approved?"
    )
    assert r.result["documents"] == []


def test_referential_resolution_on_empty_store_is_a_plain_empty_answer(store):
    r = DocumentAgentGraph(llm=_Fake([_parse("search", query="that one"), "none"]), store=store).handle("Is it approved yet?")
    assert r.result["documents"] == []


def test_referential_resolution_store_failure_degrades(store, monkeypatch):
    _two_docs(store)

    def boom(*a, **k):
        raise OSError("disk gone")

    monkeypatch.setattr(store, "list_documents", boom)
    r = DocumentAgentGraph(llm=_Fake([_parse("search", query="that one"), "x"]), store=store).handle("Is it approved yet?")
    assert "couldn't reach the local document review log" in r.answer


def test_polite_imperative_still_signs_off_and_is_not_treated_as_a_question(store):
    _two_docs(store)
    DocumentAgentGraph(llm=_Fake([_parse("sign_off", document_id=2, decision="approved"), "ok"]), store=store).handle(
        "can you approve document 2?", original_query="can you approve document 2?"
    )
    assert store.get_document(2)["status"] == "approved"


def test_referential_question_resolves_even_when_the_parse_llm_is_down(store):
    _two_docs(store)
    r = DocumentAgentGraph(llm=_Failing(GroqUnavailable("down")), store=store).handle("Is it approved yet?")
    assert [d["id"] for d in r.result["documents"]] == [2]
    assert "pending" in r.answer
    assert store.get_document(2)["status"] == "pending"


# --- #45: an explicit decision plus a status question in one message ---------


@pytest.mark.parametrize("text,decision,final", [
    ("approve review 1, and what's the status of it", "approved", "approved"),
    ("Approve document 1 and tell me whether it was approved?", "approved", "approved"),
    ("reject review 1, then what is the status of review 1?", "rejected", "rejected"),
    ("please approve review 1 and what's its status", "approved", "approved"),
])
def test_decision_plus_status_question_still_applies_the_decision(store, text, decision, final):
    store.submit_document("Q3 HIPAA access log")
    fake = _Fake([_parse("sign_off", document_id=1, decision=decision), "done"])
    DocumentAgentGraph(llm=fake, store=store).handle(text, original_query=text)
    assert store.get_document(1)["status"] == final


@pytest.mark.parametrize("text", [
    "what's the status of review 1",
    "has review 1 been approved?",
    "is review 1 approved, and what's the status of it",
    "should I approve review 1, and what's the status",
    "has review 1 been approved or rejected, and what is the status of it?",
])
@pytest.mark.parametrize("decision", ["approved", "rejected"])
def test_pure_status_questions_never_sign_off_even_with_compound_shape(store, text, decision):
    store.submit_document("Q3 HIPAA access log")
    fake = _Fake([_parse("sign_off", document_id=1, decision=decision), "pending"])
    DocumentAgentGraph(llm=fake, store=store).handle(text, original_query=text)
    assert store.get_document(1)["status"] == "pending"


# --- #45 schema fix: decision_requested + decision_evidence, validated in code --


def _raw(evidence, requested, **extra):
    return json.dumps({"intent": "sign_off", "document_id": 1, "decision": "approved", "decision_evidence": evidence, "decision_requested": requested, **extra})


def _status_after(store, parse, text, original=None):
    store.submit_document("Q3 HIPAA access log")
    r = DocumentAgentGraph(llm=_Fake([parse, "ok"]), store=store).handle(text, original_query=original or text)
    return store.get_document(1)["status"], r


def test_valid_evidence_signs_off_in_a_compound_message(store):
    text = "approve review 1, and what's the status of it"
    status, _ = _status_after(store, _raw("approve review 1", "approve"), text)
    assert status == "approved"


@pytest.mark.parametrize("parse", [
    _raw("approve review 1", "none"),  # model said no decision
    _raw("approve review 1", "maybe"),  # malformed value
    _raw("approve review 1", None),
    _raw("", "approve"),  # no evidence
    _raw("sign it off please", "approve"),  # evidence has no decision word
    _raw("approve review 7 now", "approve"),  # evidence is not in the user's words
    _raw(["approve review 1"], "approve"),  # wrong type
    json.dumps({"intent": "sign_off", "document_id": 1, "decision": "approved"}),  # fields missing
])
def test_missing_malformed_or_unsupported_decision_never_signs_off(store, parse):
    status, r = _status_after(store, parse, "approve review 1, and what's the status of it")
    assert status == "pending"
    assert any("read-only search" in t for t in r.trace)


@pytest.mark.parametrize("text, quote", [
    ("should I approve review 1", "approve review 1"),  # quote is the tail of a question
    ("what happens if I approve review 1", "approve review 1"),
    ("has review 1 been approved?", "approved"),
    ("is review 1 signed off as approved?", "as approved"),
])
def test_a_quote_taken_from_a_question_never_signs_off(store, text, quote):
    status, _ = _status_after(store, _raw(quote, "approve"), text)
    assert status == "pending"


def test_evidence_must_come_from_the_users_words_not_the_planner_rewrite(store):
    status, _ = _status_after(store, _raw("approve document review 1", "approve"), "approve document review 1", original="is that one done")
    assert status == "pending"


def test_decision_is_taken_from_decision_requested_not_the_loose_decision_field(store):
    store.submit_document("T")
    DocumentAgentGraph(llm=_Fake([_raw("reject review 1", "reject"), "ok"]), store=store).handle("reject review 1")
    assert store.get_document(1)["status"] == "rejected"  # decision field said "approved"


def test_parse_message_puts_the_request_in_a_delimited_block():
    from document_prompts import build_parse_request_message

    plain = build_parse_request_message("approve review 1")
    assert "<request>\napprove review 1\n</request>" in plain and "<user_message>" not in plain
    rewritten = build_parse_request_message("approve document 1", "is that one done")
    assert "<user_message>\nis that one done\n</user_message>" in rewritten


@pytest.mark.parametrize("fields", [
    {"query": ["audit", "sar"]}, {"query": None}, {"query": 5},
])
def test_non_string_search_query_never_raises(store, fields):
    reply = _parse("search", **fields)
    assert _agent(store, [reply, "ok"]).handle("find audit documents").answer


def test_list_valued_title_never_raises(store):
    reply = _parse("submit", title=["Validation", "plan"])
    assert _agent(store, [reply, "ok"]).handle("submit the validation plan").answer


# --- #123: "status of that doc? and approve it" answers the status AND approves ---


def _compound(store, text, status_quote, parse_extra=None, doc_id=1):
    store.submit_document("HIPAA access log review procedure", "hipaa_access_log")
    parse = _raw("approve it", "approve", **{"document_id": doc_id, "status_question_evidence": status_quote, **(parse_extra or {})})
    fake = _Fake([parse, "plain synthesized reply"])
    r = DocumentAgentGraph(llm=fake, store=store).handle(text, original_query=text)
    return r, fake


def test_status_question_plus_order_reports_prior_status_then_approves(store):
    r, fake = _compound(store, "whats the status of document 1? and approve it", "whats the status of document 1")
    assert store.get_document(1)["status"] == "approved"
    assert "was pending before your request" in r.answer and "approved" in r.answer
    assert len(fake.calls) == 1  # the answer was decided in code, no synthesis call


@pytest.mark.parametrize("quote", ["", None, "how is the weather", "what is the status of document 9", ["x"]])
def test_unsupported_status_evidence_falls_back_to_the_plain_sign_off(store, quote):
    r, _ = _compound(store, "whats the status of document 1? and approve it", quote)
    assert store.get_document(1)["status"] == "approved"  # the order still counts
    assert "before your request" not in r.answer


def test_status_evidence_never_causes_a_write_without_a_valid_order(store):
    store.submit_document("T")
    parse = json.dumps({"intent": "sign_off", "document_id": 1, "decision": "approved", "decision_requested": "none",
                        "decision_evidence": "", "status_question_evidence": "whats the status of document 1"})
    DocumentAgentGraph(llm=_Fake([parse, "ok"]), store=store).handle("whats the status of document 1?")
    assert store.get_document(1)["status"] == "pending"


def test_bare_referential_question_with_a_valid_order_is_not_swallowed(store):
    text = 'whats the status of that doc? and approve it ("it" refers to the HIPAA access log review procedure document)'
    r, _ = _compound(store, text, "whats the status of that doc", {"document_id": None})
    assert store.get_document(1)["status"] == "approved"
    assert "was pending before your request" in r.answer


def test_id_less_compound_without_a_resolvable_document_writes_nothing(store):
    r, _ = _compound(store, "whats the status of that doc? and approve it", "whats the status of that doc", {"document_id": None})
    assert store.get_document(1)["status"] == "pending"
    assert "review id" in r.answer


def test_status_before_store_failure_degrades_to_store_error(store, monkeypatch):
    store.submit_document("T")
    parse = _raw("approve it", "approve", status_question_evidence="status of document 1")

    def boom(*a, **k):
        raise OSError("disk gone")

    monkeypatch.setattr(store, "get_document", boom)
    r = DocumentAgentGraph(llm=_Fake([parse]), store=store).handle("status of document 1? and approve it")
    assert "couldn't reach the local document review log" in r.answer
