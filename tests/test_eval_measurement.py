"""Free checks on the Compliance eval's measurement fixes (issue #19):
well-posed dataset templates, deterministic junk-aware scoring, section-level
retrieval scoring with the on-disk query-embedding cache, and the judge's
evidence/consistency plumbing. No network, no AWS, no LLM.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

EVAL = Path(__file__).resolve().parent.parent / "eval"
DATA = Path(__file__).resolve().parent.parent / "data"
sys.path.insert(0, str(EVAL))

import generate_dataset as gd  # noqa: E402
import llm_judge  # noqa: E402
import retrieval_eval as rev  # noqa: E402
import run_eval  # noqa: E402
import run_judge  # noqa: E402
import scoring  # noqa: E402


# --- dataset templates ------------------------------------------------------


@pytest.fixture(scope="module")
def cases():
    return {name: gen() for name, gen in gd.GENERATORS.items()}


def test_built_dataset_has_no_duplicate_queries():
    ds = gd.build_dataset()
    queries = [c["query"] for c in ds]
    assert len(queries) == len(set(queries))
    assert [c["case_id"] for c in ds] == list(range(len(ds)))


def test_every_case_has_existing_expected_sections(cases):
    kb_ids = {r["id"] for r in json.loads((DATA / "kb.json").read_text())}
    for intent, cs in cases.items():
        assert cs, intent
        for c in cs:
            assert c["expected_sections"], (intent, c["query"])
            assert set(c["expected_sections"]) <= kb_ids, (intent, c["query"])


def test_ctr_questions_never_use_non_currency_transactions(cases):
    for c in cases["ctr_filing"]:
        assert "wire" not in c["query"].lower(), c["query"]
    assert all("wire transfer" not in t for t in gd.CTR_TRANSACTION_TYPES)


def test_hipaa_notification_only_asks_about_breach_actions(cases):
    notif = [c for c in cases["hipaa_privacy_security"] if "require notification" in c["query"]]
    assert notif
    for c in notif:
        assert any(a in c["query"] for a in gd.PHI_BREACH_ACTIONS), c["query"]
        assert "marketing" not in c["query"] and "subpoena" not in c["query"]
        assert all(s.startswith("45 CFR 164.4") for s in c["expected_sections"])


def test_sox_certify_questions_use_only_certifying_roles_and_items(cases):
    certify = [c for c in cases["sox_internal_controls"] if " certify " in c["query"] or "sign off" in c["query"]]
    assert certify
    for c in certify:
        assert any(r in c["query"] for r in gd.CERTIFYING_ROLES), c["query"]
        assert "audit committee" not in c["query"] and "controller" not in c["query"]
        assert "scope of management" not in c["query"], c["query"]
        assert c["expected_sections"] == gd.SOX_CERT_SECTIONS


def test_retention_questions_do_not_use_the_threshold_keyword(cases):
    retention = [c for c in cases["recordkeeping"] if "retain" in c["query"] or "retention" in c["query"]]
    assert retention
    for c in retention:
        kws = c["expected_keywords"]
        assert "five years" in kws
        assert not {"$3,000", "3,000", "retain", "retention"} & set(kws)
        assert "31 CFR 1010.430" in c["expected_sections"]


def test_funds_transfer_threshold_questions_only_use_amounts_at_or_above_threshold(cases):
    thr = [c for c in cases["recordkeeping"] if "or more" in c["query"]]
    assert thr
    for c in thr:
        amount = int(c["query"].split("$")[1].split(" ")[0].replace(",", ""))
        assert amount >= 3000
        assert c["expected_keywords"] == ["$3,000", "3,000"]


# --- scoring ----------------------------------------------------------------

GOOD = (
    "A bank must file a Suspicious Activity Report within thirty calendar days of initial detection of "
    "facts that may constitute a basis for filing, as set out in the regulation.\n\nCitations: 31 CFR 1020.320"
)


def test_keyword_match_is_token_based_not_substring():
    assert scoring.keyword_in_text("sar", "File a SAR today")
    assert not scoring.keyword_in_text("sar", "That was sarcasm")
    assert not scoring.keyword_in_text("phi", "a trip to Philadelphia")
    assert scoring.keyword_in_text("phi", "PHI must be protected")
    assert scoring.keyword_in_text("electronic record", "Electronic records must be kept")
    assert scoring.keyword_in_text("certif", "the CEO must certify")  # stem keywords stay prefix matches
    assert scoring.keyword_in_text("$10,000", "more than $10,000 in currency")
    assert not scoring.keyword_in_text("10,000", "a $110,000 deposit")


def test_keyword_hit_ignores_echoes_and_is_none_when_nothing_is_informative():
    q = "do we need to file a SAR for this?"
    # 'sar' and 'suspicious activity report' ... only 'sar' is echoed by the question
    assert scoring.keyword_hit(["suspicious activity report", "sar"], q, GOOD) is True
    # only the echoed keyword is in the answer -> no informative hit
    assert scoring.keyword_hit(["thirty days", "sar"], q, "File a SAR. " + "word " * 20) is False
    # every keyword echoed from the question -> not measurable
    assert scoring.keyword_hit(["sar"], q, GOOD) is None


@pytest.mark.parametrize(
    "answer,reason",
    [
        ("", "empty"),
        ("Query intent: SAR (confidence 90%)\n\nRelevant regulatory text:\n" + "x " * 50, "template_fallback"),
        ("Query intent: x\n\n⚠️ Could not confidently ground this answer in the regulatory knowledge base.", "template_fallback"),
        ("Yes.\n\nCitations: 31 CFR 1020.320", "too_short"),
        ("I'm sorry, but I cannot help with that request. " + "pad " * 20, "refusal"),
        ("Please note: Could not confidently ground this answer in the knowledge base, " + "pad " * 20, "escalation_fallback"),
        (GOOD, None),
    ],
)
def test_junk_reason(answer, reason):
    assert scoring.junk_reason(answer) == reason


def test_junk_answers_never_pass_keyword_or_domain_checks():
    junk = "Yes.\n\nCitations: 31 CFR 1020.320"
    assert scoring.keyword_hit(["sar", "yes"], "q", junk) is False
    assert scoring.citation_domain_correct(["31 CFR 1020.320"], "31 CFR", junk) is False
    assert scoring.citation_domain_correct(["31 CFR 1020.320"], "31 CFR", GOOD) is True
    assert scoring.citation_domain_correct(["45 CFR 164.308"], "31 CFR", GOOD) is False


def test_section_hit_and_rank():
    assert scoring.section_hit(["a", "b"], ["x", "b"])
    assert not scoring.section_hit(["a"], ["x", "y"])
    assert not scoring.section_hit([], ["x"])
    assert scoring.section_rank(["a", "b"], ["x", "b", "a"]) == 2
    assert scoring.section_rank(["a"], ["x"]) is None


def _fake_result(answer=GOOD, evidence=("31 CFR 1020.320", "31 CFR 1010.311"), citations=("31 CFR 1020.320",)):
    return SimpleNamespace(
        answer=answer,
        intent={"intent": "sar_filing"},
        verification={"grounded": True, "citations": list(citations)},
        evidence=[{"source_id": s} for s in evidence],
    )


def test_run_eval_score_case_records_section_and_junk_fields():
    case = {
        "case_id": 1, "query": "do we need a SAR?", "expected_intent": "sar_filing",
        "expected_citation_prefix": "31 CFR", "expected_keywords": ["thirty calendar days"],
        "expected_sections": ["31 CFR 1020.320"],
    }
    r = run_eval._score_case(case, _fake_result())
    assert r["section_hit"] is True and r["keyword_hit"] is True and r["junk_answer"] is None
    assert r["citation_domain_correct"] is True and r["retrieved_sections"][0] == "31 CFR 1020.320"
    bad = run_eval._score_case(case, _fake_result(answer="Yes.", evidence=("45 CFR 164.308",)))
    assert bad["junk_answer"] == "too_short" and bad["citation_domain_correct"] is False
    assert bad["keyword_hit"] is False and bad["section_hit"] is False
    legacy = dict(case)
    del legacy["expected_sections"]
    assert run_eval._score_case(legacy, _fake_result())["section_hit"] is None


def test_keyword_rate_helpers_skip_unmeasurable_cases():
    rows = [{"keyword_hit": True}, {"keyword_hit": None}, {"keyword_hit": False}]
    assert run_eval._kw_rate(rows) == 0.5
    assert run_eval._kw_rate([{"keyword_hit": None}]) == 0.0


# --- offline retrieval scoring ------------------------------------------------


class _CountingEmbedder:
    def __init__(self):
        self.calls = []

    def embed_query(self, text):
        self.calls.append(text)
        return [1.0, 0.0, 0.5]


def test_caching_embedder_offline_miss_raises_and_never_calls_network(tmp_path):
    emb = rev.CachingEmbedder(None, path=tmp_path / "c.npz")
    with pytest.raises(rev.QueryEmbeddingMissing):
        emb.embed_query("anything")


def test_caching_embedder_roundtrip_embeds_each_text_once(tmp_path):
    path = tmp_path / "c.npz"
    inner = _CountingEmbedder()
    emb = rev.CachingEmbedder(inner, path=path)
    emb.embed_query("a")
    emb.embed_query("a")
    emb.embed_query("b")
    emb.save()
    assert inner.calls == ["a", "b"] and emb.misses == 2
    offline = rev.CachingEmbedder(None, path=path)  # fresh process, no inner, cache only
    assert np.allclose(offline.embed_query("b"), [1.0, 0.0, 0.5])
    assert offline.misses == 0


def test_caching_embedder_saves_incrementally_atomically_and_resumes(tmp_path):
    path = tmp_path / "c.npz"
    emb = rev.CachingEmbedder(_CountingEmbedder(), path=path, save_every=2)
    emb.embed_query("a")
    assert not path.exists()
    emb.embed_query("b")  # 2nd paid embedding triggers a save without an explicit save()
    assert set(rev.CachingEmbedder(None, path=path).vectors) == {"a", "b"}
    assert not list(tmp_path.glob("*.tmp"))  # temp file renamed away
    # resume: a fresh embedder re-pays only for the new text
    inner = _CountingEmbedder()
    resumed = rev.CachingEmbedder(inner, path=path, save_every=2)
    for t in ("a", "b", "c"):
        resumed.embed_query(t)
    assert inner.calls == ["c"]


def test_caching_embedder_paces_calls_without_real_sleep(tmp_path):
    now, slept = [0.0], []
    emb = rev.CachingEmbedder(
        _CountingEmbedder(), path=tmp_path / "c.npz", min_interval=1.0,
        sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)), clock=lambda: now[0],
    )
    for t in ("a", "b", "c"):
        emb.embed_query(t)
    assert slept == [1.0, 1.0]  # first call free, then one call per interval


def test_caching_embedder_backs_off_exponentially_on_throttling(tmp_path):
    class Flaky:
        n = 0

        def embed_query(self, text):
            Flaky.n += 1
            if Flaky.n <= 2:
                raise RuntimeError("ThrottlingException: Too many requests")
            return [1.0, 0.0]

    slept = []
    emb = rev.CachingEmbedder(Flaky(), path=tmp_path / "c.npz", base_delay=5.0, sleep=slept.append)
    emb.embed_query("a")
    assert slept == [5.0, 10.0] and "a" in emb.vectors


def test_caching_embedder_gives_up_and_records_failure(tmp_path):
    class Dead:
        def embed_query(self, text):
            raise RuntimeError("ThrottlingException")

    slept = []
    emb = rev.CachingEmbedder(Dead(), path=tmp_path / "c.npz", max_retries=2, sleep=slept.append)
    with pytest.raises(rev.EmbeddingFailed):
        emb.embed_query("a")
    assert len(slept) == 2 and "a" in emb.failed and "a" not in emb.vectors


def test_caching_embedder_save_with_empty_cache_writes_nothing(tmp_path):
    rev.CachingEmbedder(None, path=tmp_path / "c.npz").save()
    assert not (tmp_path / "c.npz").exists()


def test_score_retrieval_and_summary():
    case = {"case_id": 3, "query": "q", "expected_intent": "ctr_filing", "expected_citation_prefix": "31 CFR",
            "expected_sections": ["31 CFR 1010.311"]}
    hit = rev.score_retrieval(case, ["31 CFR 1010.330", "31 CFR 1010.311"], ["31 CFR 1010.311"])
    miss = rev.score_retrieval(case, ["31 CFR 1010.330"], [])
    assert hit["section_hit"] and hit["section_rank"] == 2 and hit["prefix_hit"]
    assert not miss["section_hit"] and miss["prefix_hit"] and not miss["grounded"]  # right title, wrong section
    stats = rev.summarize_scores([hit, miss])["OVERALL"]
    assert stats["n"] == 2 and stats["section_hit"] == 0.5 and stats["prefix_hit"] == 1.0
    assert stats["mrr"] == pytest.approx(0.25)


# --- judge evidence + consistency ---------------------------------------------

CHUNKS = [
    {"source_id": "31 CFR 1010.311", "text": "A financial institution shall file a report of each deposit of more than $10,000 in currency."},
    {"source_id": "31 CFR 1010.311", "text": "Unrelated administrative clause about forms."},
    {"source_id": "31 CFR 1020.320", "text": "A bank shall file a suspicious activity report."},
]


def test_build_evidence_picks_query_relevant_chunks_per_section_and_caps_length():
    ev = llm_judge.build_evidence(["31 CFR 1010.311", "31 CFR 1010.311", "31 CFR 9.9"], "deposit more than $10,000 currency", CHUNKS, per_section=1)
    assert [e["source_id"] for e in ev] == ["31 CFR 1010.311"]  # deduped; unknown section skipped
    assert "$10,000" in ev[0]["text"] and "administrative" not in ev[0]["text"]
    capped = llm_judge.build_evidence(["31 CFR 1010.311"], "deposit", CHUNKS, max_chars=20)
    assert len(capped[0]["text"]) == 20


def test_judge_prompt_includes_evidence_only_when_given():
    base = llm_judge._build_user_prompt("q", "a", "31 CFR", ["k"])
    assert "Retrieved regulatory text" not in base
    with_ev = llm_judge._build_user_prompt("q", "a", "31 CFR", ["k"], evidence=[{"source_id": "S1", "text": "T1"}])
    assert "[S1] T1" in with_ev and "Retrieved regulatory text" in with_ev
    assert "retrieved regulatory text" in llm_judge.JUDGE_SYSTEM_PROMPT.lower()


def test_judges_pass_evidence_through_to_the_shared_prompt():
    seen = {}

    class J(llm_judge.BedrockJudge):
        def complete(self, system_prompt, user_prompt):
            seen["p"] = user_prompt
            return '{"correct": true, "reasoning": "ok"}'

    v = J().judge("q", "a", "31 CFR", ["k"], evidence=[{"source_id": "S1", "text": "T1"}])
    assert v["correct"] is True and "[S1] T1" in seen["p"]


def test_run_judge_joins_by_query_not_case_id_and_drops_stale_results():
    dataset = [{"case_id": 0, "query": "Q-new"}, {"case_id": 1, "query": "Q-kept"}]
    results = [
        {"case_id": 7, "query": "Q-kept", "answer": "x"},   # stale id, same query -> joined to case 1
        {"case_id": 0, "query": "Q-removed", "answer": "y"},  # template removed from dataset -> dropped
        {"case_id": 2, "query": "Q-new", "error": "boom"},    # errored -> dropped
    ]
    joined = run_judge._join_results_to_dataset(results, dataset)
    assert list(joined) == [1] and joined[1][0]["answer"] == "x" and joined[1][1]["query"] == "Q-kept"


def test_agreement_rate_ignores_unparsed_pairs():
    assert run_judge.agreement_rate([True, False, None, True], [True, True, True, None]) == (0.5, 2)
    assert run_judge.agreement_rate([None], [True]) == (None, 0)


def test_content_text_flattens_str_and_block_lists():
    assert llm_judge._content_text("  hi ") == "hi"
    assert llm_judge._content_text([{"type": "text", "text": "a"}, {"type": "reasoning", "text": "no"}, "b"]) == "ab"
    assert llm_judge._content_text(None) == ""


def test_bedrock_judge_accumulates_token_usage():
    j = llm_judge.BedrockJudge()
    j._llm = SimpleNamespace(invoke=lambda msgs: SimpleNamespace(
        content=[{"type": "text", "text": "{}"}], usage_metadata={"input_tokens": 100, "output_tokens": 7}))
    assert j.complete("s", "u") == "{}"
    j.complete("s", "u")
    assert (j.input_tokens, j.output_tokens) == (200, 14)
    j._llm = SimpleNamespace(invoke=lambda msgs: SimpleNamespace(content="x"))  # no usage -> no crash
    j.complete("s", "u")
    assert j.input_tokens == 200


def test_compare_runs_pairs_by_case_id_and_skips_unparsed():
    a = [{"case_id": 1, "judge_correct": True}, {"case_id": 2, "judge_correct": True},
         {"case_id": 3, "judge_correct": False}, {"case_id": 4, "judge_correct": None}, {"case_id": 9, "judge_correct": True}]
    b = [{"case_id": 1, "judge_correct": True}, {"case_id": 2, "judge_correct": False},
         {"case_id": 3, "judge_correct": True}, {"case_id": 4, "judge_correct": True}]
    out = run_judge.compare_runs(a, b)
    assert out["n"] == 3 and out["agreement"] == pytest.approx(1 / 3)
    assert (out["flips_to_wrong"], out["flips_to_right"]) == (1, 1)
    assert out["rate_first"] == pytest.approx(2 / 3) and out["rate_second"] == pytest.approx(2 / 3)
    assert run_judge.compare_runs([{"case_id": 1, "judge_correct": None}], b) is None


def test_run_judge_writes_to_out_path_not_the_default_file(tmp_path, monkeypatch):
    class _J:
        model_id = "fake-judge"

        def judge(self, **kw):
            return {"correct": True, "reasoning": "ok"}

    ds = [{"case_id": 0, "query": "Q", "expected_citation_prefix": "31 CFR", "expected_keywords": ["k"]}]
    res = [{"query": "Q", "answer": "A", "citations": ["31 CFR 1010.311"], "expected_intent": "ctr_filing",
            "actual_intent": "ctr_filing", "citation_domain_correct": True}]
    rp, dp, jp = tmp_path / "r.json", tmp_path / "d.json", tmp_path / "default_judge.json"
    rp.write_text(json.dumps(res))
    dp.write_text(json.dumps(ds))
    monkeypatch.setattr(run_judge, "RESULTS_PATH", rp)
    monkeypatch.setattr(run_judge, "DATASET_PATH", dp)
    monkeypatch.setattr(run_judge, "JUDGE_RESULTS_PATH", jp)
    monkeypatch.setattr(run_judge, "_build_judge", lambda provider, model: (_J(), RuntimeError))
    sleeps = []
    out = tmp_path / "scratch.json"
    run_judge.run(5, provider="bedrock", duplicates=1, out_path=out, pace=0.5, sleep=sleeps.append)
    rows = json.loads(out.read_text())
    assert not jp.exists() and rows[0]["judge_correct"] is True and rows[0]["judge_correct_repeat"] is True
    assert rows[0]["judge_model"] == "fake-judge" and sleeps == [0.5, 0.5]


def test_backup_stale_outputs_copies_once_and_never_overwrites_a_backup(tmp_path):
    a, b = tmp_path / "results.json", tmp_path / "judge_results.json"
    a.write_text("old-results")
    made = run_eval.backup_stale_outputs([a, b])  # b missing -> skipped
    assert [m.name for m in made] == ["results.json.pre-regen.bak"]
    a.write_text("partial-rerun")
    assert run_eval.backup_stale_outputs([a, b]) == []  # existing backup is preserved
    assert (tmp_path / "results.json.pre-regen.bak").read_text() == "old-results"
