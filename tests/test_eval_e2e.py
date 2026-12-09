"""Free checks on the end-to-end eval harness (eval/e2e_cases.py,
eval/run_e2e_eval.py, eval/e2e_judge.py, and llm_judge's `.complete()`):
case-set integrity, pure scoring, temp-store isolation (the real data/
stores are provably untouched), never-raise runner behaviour, selection/
estimate, judge prompt/parsing/provider plumbing. Uses a fake `.chat()`
LLM and stub agents — no network, no AWS, never the real data/*.json.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))

import e2e_cases  # noqa: E402
import e2e_judge  # noqa: E402
import llm_judge  # noqa: E402
import run_e2e_eval as runner  # noqa: E402
from planner_agent import DEFAULT_AVAILABLE_AGENTS  # noqa: E402


class _FakeChat:
    model_id = "fake-test-model"

    def __init__(self, reply="ok"):
        self.reply = reply

    def chat(self, system_prompt, user_message):
        return self.reply


# --- case-set integrity -----------------------------------------------------


def test_cases_cover_every_agent_and_failure_modes():
    cases = e2e_cases.build_cases()
    agents = {c["agent"] for c in cases}
    # "help" is measured by its own checks (tests/test_help_agent.py, live routing check), not these action-agent eval cases
    assert agents == (set(DEFAULT_AVAILABLE_AGENTS) - {"help"}) | {"orchestrator"}
    for a in runner.LOCAL_AGENTS:
        kinds = {c["category"] for c in cases if c["agent"] == a}
        assert any(k.startswith("happy") for k in kinds), a
        assert any(k.startswith("failure") for k in kinds), a
    orch = {c["category"] for c in cases if c["agent"] == "orchestrator"}
    assert {"multi-agent", "none-route", "vague-later-subtask"} <= orch
    assert any(c["query"] == "" for c in cases)


def test_case_ids_unique_and_expectations_wellformed():
    cases = e2e_cases.build_cases()
    assert [c["case_id"] for c in cases] == list(range(len(cases)))
    for c in cases:
        assert c["agent"] in runner.AGENT_BUILDERS and c["judge_hint"] is not None
        for store, method, kwargs in c["seed"]:
            assert store in runner.STORE_NAMES and isinstance(kwargs, dict)
        for name in c["expect"].get("delta", {}):
            assert name in runner.STORE_NAMES
        for rec in c["expect"].get("records", []):
            assert rec["store"] in runner.STORE_NAMES and rec["where"]
        for name in c["expect"].get("free", []):
            assert name in runner.STORE_NAMES
        # a happy path that expects a write must say which store
        if c["category"].startswith("failure:") and c["agent"] != "orchestrator":
            assert "delta" in c["expect"]


def test_every_seed_applies_cleanly_to_fresh_temp_stores(tmp_path):
    for c in e2e_cases.build_cases():
        stores = runner.make_stores(tmp_path / f"c{c['case_id']}")
        runner.apply_seed(stores, c["seed"])  # must not raise


# --- scoring ----------------------------------------------------------------


def _case(**expect):
    return {"expect": expect}


EMPTY = {n: [] for n in runner.STORE_NAMES}


def test_score_passes_clean_noop():
    checks, ok = runner.score_case(_case(delta={}), EMPTY, EMPTY, "Please give me a date.", None)
    assert ok and all(c["ok"] for c in checks)


def test_score_flags_exception_empty_answer_and_leaked_traceback():
    assert not runner.score_case(_case(), EMPTY, EMPTY, "x", "ValueError: boom")[1]
    assert not runner.score_case(_case(), EMPTY, EMPTY, "   ", None)[1]
    assert not runner.score_case(_case(), EMPTY, EMPTY, None, None)[1]
    checks, ok = runner.score_case(_case(), EMPTY, EMPTY, "Traceback (most recent call last): KeyError", None)
    assert not ok and not next(c for c in checks if c["name"] == "no_raw_exception_text")["ok"]


def test_score_store_delta_and_unexpected_write_detection():
    after = dict(EMPTY, case=[{"id": 1, "priority": "high"}])
    assert runner.score_case(_case(delta={"case": 1}), EMPTY, after, "done", None)[1]
    assert not runner.score_case(_case(delta={}), EMPTY, after, "done", None)[1]  # stray write
    assert not runner.score_case(_case(delta={"case": 1}), EMPTY, EMPTY, "done", None)[1]  # claimed but not written
    # `free` exempts a store from the unchanged rule
    assert runner.score_case(_case(delta={}, free=["case"]), EMPTY, after, "done", None)[1]


def test_score_records_keywords_and_routing():
    after = dict(EMPTY, case=[{"id": 1, "priority": "HIGH", "notes": [{"text": "Customer called back"}]}])
    rec = lambda **w: _case(records=[{"store": "case", "where": w}])  # noqa: E731
    assert runner.score_case(rec(priority="high"), EMPTY, after, "a", None)[1]
    assert runner.score_case(rec(notes="customer called back"), EMPTY, after, "a", None)[1]
    assert not runner.score_case(rec(priority="low"), EMPTY, after, "a", None)[1]
    assert runner.score_case(_case(answer_any=["BOOKED"]), EMPTY, EMPTY, "It is booked", None)[1]
    assert not runner.score_case(_case(answer_any=["booked"]), EMPTY, EMPTY, "nope", None)[1]
    subs = [{"agent": "case"}, {"agent": "email"}]
    assert runner.score_case(_case(routed=["email", "case"]), EMPTY, EMPTY, "a", None, subs)[1]
    assert not runner.score_case(_case(routed=["case"]), EMPTY, EMPTY, "a", None, subs)[1]


def test_diff_snapshots_separates_added_and_changed():
    before = {"case": [{"id": 1, "status": "open"}], "email": []}
    after = {"case": [{"id": 1, "status": "closed"}, {"id": 2, "status": "open"}], "email": []}
    d = runner.diff_snapshots(before, after)
    assert d == {"case": {"added": [{"id": 2, "status": "open"}], "changed": [{"id": 1, "status": "closed"}]}}


# --- isolation + runner -----------------------------------------------------


def test_real_stores_untouched_and_temp_stores_written(tmp_path, monkeypatch):
    fp_before = runner.data_fingerprint()
    shared = {}

    class _Writer:
        def __init__(self, stores):
            self.stores = stores

        def handle(self, q, today=None):
            self.stores["case"].create_case(title=q or "t")
            return SimpleNamespace(answer="opened case", trace=["[x] y"])

    monkeypatch.setitem(runner.AGENT_BUILDERS, "case", lambda stores, llm, sh: _Writer(stores))
    case = {"case_id": 0, "agent": "case", "category": "happy:open", "query": "structuring", "seed": [],
            "expect": {"delta": {"case": 1}, "answer_any": ["opened"]}, "judge_hint": ""}
    row = runner.run_case(case, _FakeChat(), shared, str(tmp_path))
    assert row["passed"] and row["raised"] is None
    assert row["store_diff"]["case"]["added"][0]["title"] == "structuring"
    assert list(tmp_path.glob("e2e_0_*/cases.json"))  # written under the temp dir
    assert runner.data_fingerprint() == fp_before  # real data/ untouched


def test_real_default_store_paths_not_used_by_make_stores(tmp_path):
    stores = runner.make_stores(tmp_path)
    for name, store in stores.items():
        assert Path(store.path).parent == tmp_path, name
    from case_store import DEFAULT_STORE_PATH
    assert stores["case"].path != DEFAULT_STORE_PATH


def test_run_case_never_raises_when_agent_or_builder_blows_up(tmp_path, monkeypatch):
    class _Boom:
        def handle(self, q, today=None):
            raise RuntimeError("kaboom")

    monkeypatch.setitem(runner.AGENT_BUILDERS, "email", lambda *a: _Boom())
    case = {"case_id": 1, "agent": "email", "category": "failure:junk", "query": "x", "seed": [],
            "expect": {"delta": {}}, "judge_hint": ""}
    row = runner.run_case(case, _FakeChat(), {}, str(tmp_path))
    assert row["raised"] == "RuntimeError: kaboom" and not row["passed"]
    assert next(c for c in row["checks"] if c["name"] == "no_exception")["ok"] is False

    def bad_builder(*a):
        raise ImportError("no module")

    monkeypatch.setitem(runner.AGENT_BUILDERS, "email", bad_builder)
    row = runner.run_case(case, _FakeChat(), {}, str(tmp_path))
    assert not row["passed"] and "ImportError" in row["raised"]


def test_real_case_agent_end_to_end_with_scripted_llm(tmp_path):
    """A real CaseAgentGraph through run_case with a scripted fake LLM:
    proves seeding, temp-store wiring, and scoring work against a real agent."""
    parse = json.dumps({"intent": "open", "case_id": None, "title": "Structuring on 1234", "description": "",
                        "domain": "bsa_aml", "priority": "high", "status": "", "note": "", "query": ""})

    class _Scripted:
        model_id = "fake"
        n = 0

        def chat(self, s, u):
            _Scripted.n += 1
            return parse if _Scripted.n == 1 else "Opened case 1 (high, BSA/AML)."

    case = {"case_id": 2, "agent": "case", "category": "happy:open", "query": "open a case", "seed": [],
            "expect": {"delta": {"case": 1}, "records": [{"store": "case", "where": {"priority": "high"}}]},
            "judge_hint": ""}
    fp = runner.data_fingerprint()
    row = runner.run_case(case, _Scripted(), {}, str(tmp_path))
    assert row["passed"], row["checks"]
    assert runner.data_fingerprint() == fp


def test_real_agent_with_garbage_llm_degrades_without_raising(tmp_path):
    case = {"case_id": 3, "agent": "calendar", "category": "failure:junk", "query": "asdf", "seed": [],
            "expect": {"delta": {}}, "judge_hint": ""}
    row = runner.run_case(case, _FakeChat("not json at all"), {}, str(tmp_path))
    assert row["raised"] is None and row["passed"], row["checks"]


def test_orchestrator_builder_uses_only_temp_stores(tmp_path):
    stores = runner.make_stores(tmp_path)
    orch = runner.AGENT_BUILDERS["orchestrator"](stores, _FakeChat("none"), {})
    # compliance is a retrieval-free stub: the planner's LLM-failure fallback routes to it
    assert set(orch.agents) == set(runner.LOCAL_AGENTS) | {"compliance"}
    assert "stub" in orch.agents["compliance"].handle("x").answer.lower()
    assert orch.agents["case"].case_store is stores["case"]
    assert orch.agents["notification"].case_store is stores["case"]


def test_full_dataset_with_fake_llm_never_raises_and_leaves_data_alone(tmp_path):
    """Whole local-agent + orchestrator case set, fake LLM returning junk:
    every .handle() degrades; none raises; real data/ untouched."""
    fp = runner.data_fingerprint()
    cases = runner.select_cases(skip_research=True, skip_compliance=True)
    for c in cases:
        row = runner.run_case(c, _FakeChat("garbage"), {}, str(tmp_path))
        assert row["raised"] is None, (c["agent"], c["query"], row["raised"])
    assert runner.data_fingerprint() == fp


# --- selection / estimate ---------------------------------------------------


def test_select_cases_filters_and_sample_is_seeded():
    allc = runner.select_cases()
    assert len(allc) == len(e2e_cases.CASES)
    assert {c["agent"] for c in runner.select_cases(agents=["email"])} == {"email"}
    no = runner.select_cases(skip_research=True, skip_compliance=True, skip_orchestrator=True)
    assert not {"research", "compliance", "orchestrator"} & {c["agent"] for c in no}
    a, b = runner.select_cases(sample=10), runner.select_cases(sample=10)
    assert len(a) == 10 and [c["case_id"] for c in a] == [c["case_id"] for c in b]


def test_estimate_counts_calls_and_scales_with_judge(capsys):
    cases = runner.select_cases(agents=["compliance"])
    est = runner.estimate(cases, judge=False, pace=1.0)
    assert est["embed_calls"] == len(cases) and est["judge_calls"] == 0
    assert runner.estimate(cases, judge=True, pace=1.0)["judge_calls"] == len(cases)
    assert "Estimated" in capsys.readouterr().out


def test_parser_supports_required_flags():
    a = runner.build_parser().parse_args(["--estimate-only", "--sample", "5", "--pace", "0.5", "--provider", "groq",
                                          "--judge", "--judge-provider", "bedrock"])
    assert (a.sample, a.pace, a.provider, a.judge, a.judge_provider) == (5, 0.5, "groq", True, "bedrock")
    assert Path(a.out).name == "e2e_results.json" and Path(a.judge_out).name == "e2e_judge_results.json"
    assert runner.RESULTS_PATH.name not in ("results.json",) and runner.JUDGE_RESULTS_PATH.name != "judge_results.json"


def test_estimate_only_cli_runs_free(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_e2e_eval.py", "--estimate-only", "--judge"])
    import runpy
    runpy.run_path(str(EVAL / "run_e2e_eval.py"), run_name="__main__")
    assert "Estimated for" in capsys.readouterr().out


def test_summaries_print_without_error(capsys):
    rows = [{"agent": "case", "category": "failure:x", "query": "q", "passed": False, "raised": None,
             "checks": [{"name": "store_delta:case", "ok": False, "detail": "d"}]},
            {"agent": "case", "category": "happy", "query": "q", "passed": True, "raised": None, "checks": []}]
    runner.summarize(rows)
    runner.summarize_judge([{"agent": "case", "judge": {"correct": True, "hallucinated_action": False}},
                            {"agent": "case", "judge": {"correct": None, "hallucinated_action": None}}])
    out = capsys.readouterr().out
    assert "1/2 passed" in out and "1/1 correct" in out


# --- judge ------------------------------------------------------------------


def test_parse_e2e_verdict_variants():
    p = e2e_judge.parse_e2e_verdict
    v = p('```json\n{"faithful": true, "complete": true, "hallucinated_action": false, "reasoning": "ok"}\n```')
    assert v["correct"] is True and v["reasoning"] == "ok"
    assert p('{"faithful": true, "complete": true, "hallucinated_action": true}')["correct"] is False
    assert p('{"faithful": false, "complete": true}')["correct"] is False
    assert p('{"faithful": true, "complete": true}')["hallucinated_action"] is False  # defaulted
    for bad in ["", "no json", "{broken", '{"foo": 1}', "[1,2]"]:
        assert p(bad)["correct"] is None


def test_user_prompt_contains_diff_hint_and_truncates():
    row = {"query": "book it", "answer": "A" * 10000, "store_diff": {"calendar": {"added": [{"title": "T" * 5000}]}},
           "judge_hint": "Confirms booking."}
    prompt = e2e_judge.build_e2e_user_prompt(row)
    assert "book it" in prompt and "Confirms booking." in prompt and "[truncated]" in prompt
    assert len(prompt) < 6000
    none = e2e_judge.build_e2e_user_prompt({"query": "q", "answer": "a", "store_diff": {}})
    assert "NO changes were recorded" in none


class _Judge:
    model_id = "fake-judge"

    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.calls = reply, exc, []

    def complete(self, system, user):
        self.calls.append((system, user))
        if self.exc:
            raise self.exc
        return self.reply


class _Unavail(Exception):
    pass


def test_judge_row_success_failure_and_raised_agent():
    row = {"query": "q", "answer": "a", "store_diff": {}, "judge_hint": "h", "raised": None}
    ok = e2e_judge.judge_row(_Judge('{"faithful": true, "complete": true}'), _Unavail, row)
    assert ok["correct"] is True
    down = e2e_judge.judge_row(_Judge(exc=_Unavail("429")), _Unavail, row)
    assert down["correct"] is None and "429" in down["reasoning"]
    j = _Judge("{}")
    crashed = e2e_judge.judge_row(j, _Unavail, dict(row, raised="ValueError: x"))
    assert crashed["correct"] is False and j.calls == []  # no call spent


def test_judge_rows_collects_and_paces():
    rows = [{"case_id": 0, "agent": "case", "category": "c", "query": "q", "answer": "a", "store_diff": {},
             "passed": True, "raised": None},
            {"case_id": 1, "agent": "case", "category": "c", "query": "q", "answer": None, "store_diff": {},
             "passed": False, "raised": "E: x"}]
    sleeps = []
    out = runner.judge_rows(rows, _Judge('{"faithful": true, "complete": true}'), _Unavail, pace=2.0, sleep=sleeps.append)
    assert [o["judge"]["correct"] for o in out] == [True, False] and sleeps == [2.0]


def test_groq_and_bedrock_complete_return_raw_text_and_wrap_failures(monkeypatch):
    g = llm_judge.GroqJudge(api_key="k")
    msg = SimpleNamespace(content="  hi  ")
    g._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=msg)]))))
    assert g.complete("s", "u") == "hi"
    g._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: (_ for _ in ()).throw(RuntimeError("429")))))
    with pytest.raises(llm_judge.GroqJudgeUnavailable):
        g.complete("s", "u")

    b = llm_judge.BedrockJudge()
    b._llm = SimpleNamespace(invoke=lambda msgs: SimpleNamespace(content=" yo "))
    assert b.complete("s", "u") == "yo"
    b._llm = SimpleNamespace(invoke=lambda msgs: (_ for _ in ()).throw(RuntimeError("denied")))
    with pytest.raises(llm_judge.BedrockJudgeUnavailable):
        b.complete("s", "u")


def test_existing_compliance_judge_still_parses_via_complete():
    b = llm_judge.BedrockJudge()
    b._llm = SimpleNamespace(invoke=lambda msgs: SimpleNamespace(content='{"correct": true, "reasoning": "fine"}'))
    assert b.judge("q", "a", "31 CFR", ["sar"]) == {"correct": True, "reasoning": "fine"}


def test_build_judge_selects_provider(monkeypatch):
    j, exc = runner.build_judge("bedrock", "some-model")
    assert isinstance(j, llm_judge.BedrockJudge) and j.model_id == "some-model" and exc is llm_judge.BedrockJudgeUnavailable
    monkeypatch.setenv("GROQ_API_KEY", "x")
    j, exc = runner.build_judge("groq")
    assert isinstance(j, llm_judge.GroqJudge) and exc is llm_judge.GroqJudgeUnavailable


def test_run_end_to_end_writes_only_its_own_files(tmp_path, monkeypatch):
    """run() with a fake LLM + fake judge: writes e2e files at the given
    paths, leaves results.json/judge_results.json/REPORT.md and data/ alone."""
    protected = [EVAL / "results.json", EVAL / "judge_results.json", EVAL / "REPORT.md"]
    mtimes = {p: p.stat().st_mtime_ns for p in protected if p.exists()}
    fp = runner.data_fingerprint()
    monkeypatch.setattr("agent_common.default_llm", lambda *a, **k: _FakeChat("garbage"))
    monkeypatch.setattr(runner, "build_judge", lambda p, m=None: (_Judge('{"faithful": true, "complete": true}'), _Unavail))
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    args = runner.build_parser().parse_args(
        ["--agents", "case,email", "--sample", "4", "--judge", "--pace", "0", "--provider", "groq",
         "--out", str(tmp_path / "r.json"), "--judge-out", str(tmp_path / "j.json")])
    runner.run(args)
    res = json.loads((tmp_path / "r.json").read_text())
    assert len(res["results"]) == 4 and res["meta"]["real_data_untouched"] is True
    assert len(json.loads((tmp_path / "j.json").read_text())["results"]) == 4
    # judge-only reads the saved file and runs no agents
    args2 = runner.build_parser().parse_args(["--judge-only", "--pace", "0", "--out", str(tmp_path / "r.json"),
                                              "--judge-out", str(tmp_path / "j2.json")])
    runner.run(args2)
    assert len(json.loads((tmp_path / "j2.json").read_text())["results"]) == 4
    assert runner.data_fingerprint() == fp
    assert mtimes == {p: p.stat().st_mtime_ns for p in mtimes}


# --- read-only lookups (issue #19: empty store diff must still be gradable) ---


def test_user_prompt_gives_store_contents_for_read_only_lookups_only():
    state = {"calendar": [{"id": 1, "title": "Board prep", "start_time": "14:00"}], "email": []}
    lookup = e2e_judge.build_e2e_user_prompt(
        {"query": "what's on my calendar?", "answer": "Board prep at 14:00", "store_diff": {}, "store_state": state})
    assert "NO changes were recorded" in lookup and "Board prep" in lookup and "read-only" in lookup
    assert '"email"' not in lookup  # empty stores are omitted
    # a write: the diff is the ground truth, state is not added
    write = e2e_judge.build_e2e_user_prompt(
        {"query": "q", "answer": "a", "store_diff": {"calendar": {"added": [{"id": 2}], "changed": []}}, "store_state": state})
    assert "Board prep" not in write and "read-only" not in write
    # nothing stored (failure case / legacy row): unchanged wording
    bare = e2e_judge.build_e2e_user_prompt({"query": "q", "answer": "a", "store_diff": {}, "store_state": {"case": []}})
    assert "NO changes were recorded in any store." in bare and "read-only" not in bare


def test_system_prompt_tells_judge_lookups_are_not_hallucinated_actions():
    assert "read-only lookup" in e2e_judge.E2E_JUDGE_SYSTEM_PROMPT and "CONTENTS" in e2e_judge.E2E_JUDGE_SYSTEM_PROMPT


def test_run_case_records_store_state_for_lookup_cases(tmp_path):
    case = next(c for c in e2e_cases.build_cases() if c["category"] == "lookup:list" and c["agent"] == "calendar")

    class _Reader:
        def __init__(self, stores):
            self.stores = stores

        def handle(self, q, today=None):
            return SimpleNamespace(answer="Board prep", trace=[])

    orig = runner.AGENT_BUILDERS["calendar"]
    runner.AGENT_BUILDERS["calendar"] = lambda stores, llm, sh: _Reader(stores)
    try:
        row = runner.run_case(case, _FakeChat(), {}, str(tmp_path))
    finally:
        runner.AGENT_BUILDERS["calendar"] = orig
    assert row["store_diff"] == {} and row["store_state"]["calendar"][0]["title"] == "Board prep"


def test_reconstruct_store_state_matches_case_seed_and_rejects_mismatches():
    case = next(c for c in e2e_cases.build_cases() if c["query"] == "what's on my calendar on 2026-12-03?")
    row = {"case_id": case["case_id"], "query": case["query"]}
    state = runner.reconstruct_store_state(row)
    assert [e["title"] for e in state["calendar"]] == ["Board prep"]
    assert runner.reconstruct_store_state({"case_id": case["case_id"], "query": "different"}) == {}
    assert runner.reconstruct_store_state({"case_id": 10_000, "query": "x"}) == {}
    assert runner.reconstruct_store_state({}) == {}


def test_judge_rows_enriches_legacy_lookup_rows_but_not_writes():
    case = next(c for c in e2e_cases.build_cases() if c["query"] == "list all open cases")
    legacy = {"case_id": case["case_id"], "agent": "case", "category": "lookup:list", "query": case["query"],
              "answer": "Structuring on account 1234", "store_diff": {}, "passed": True, "raised": None}
    write = {"case_id": 99, "agent": "case", "category": "happy", "query": "open a case", "answer": "opened",
             "store_diff": {"case": {"added": [{"id": 1}], "changed": []}}, "passed": True, "raised": None}
    judge = _Judge('{"faithful": true, "complete": true}')
    runner.judge_rows([legacy, write], judge, _Unavail, pace=0.0, sleep=lambda s: None)
    assert "Structuring on account 1234" in judge.calls[0][1] and "read-only" in judge.calls[0][1]
    assert "read-only" not in judge.calls[1][1]
    assert "store_state" not in legacy  # input rows are not mutated
