"""Tests for the prototype schema-based subtask resolution explored in
src/subtask_schema.py (see the branch's exploration report). Mirrors
tests/test_orchestrator_agent.py's #69/#70 regression tests in shape and
intent — same scenarios, same assertions on the resulting dispatched task
text — but exercising parse_structured_plan/resolve_subtask_task directly
rather than going through OrchestratorGraph, since this schema is not wired
into the graph. Not AWS/LLM-network dependent.
"""
from subtask_schema import parse_structured_plan, resolve_subtask_task


def test_same_turn_reference_pulls_the_named_earlier_subtasks_result():
    subtasks, error = parse_structured_plan(
        '[{"agent": "research", "task": "research recent FinCEN guidance", '
        '"content_source": {"kind": "self"}}, '
        '{"agent": "email", "task": "email sam the summary", '
        '"content_source": {"kind": "same_turn", "subtask_index": 0}}]',
        {"research", "email"},
    )
    assert error is None
    same_turn_results = [{"agent": "research", "status": "ok", "answer": "FinCEN guidance requires EDD on mixing services."}]

    task0 = resolve_subtask_task(subtasks[0], 0, same_turn_results, history=None)
    task1 = resolve_subtask_task(subtasks[1], 1, same_turn_results, history=None)

    assert task0 == "research recent FinCEN guidance"  # self-contained, unchanged
    assert "FinCEN guidance requires EDD on mixing services." in task1


def test_history_turn_reference_is_not_confused_with_an_unrelated_same_turn_subtask():
    # Regression shape of issue #69: "11am works, book that, and email sam a
    # heads up that it got bumped to high priority" - the calendar subtask
    # runs THIS turn, but the fact ("it got bumped to high priority") is from
    # the PRIOR turn, not the same-turn booking. Under the old free-text
    # approach, a vague "it" pronoun with no digit got the nearest other
    # same-turn subtask attached as "what it refers to" (the wrong one, see
    # orchestrator_agent._with_context). Here the Planner states explicitly
    # which turn the fact is from, so there is nothing for code to guess.
    subtasks, error = parse_structured_plan(
        '[{"agent": "calendar", "task": "book 11am meeting with the compliance officer", '
        '"content_source": {"kind": "self"}}, '
        '{"agent": "email", "task": "email sam a heads up that it got bumped to high priority", '
        '"content_source": {"kind": "history_turn", "turn_index": -1}}]',
        {"calendar", "email"},
    )
    assert error is None
    same_turn_results = [{"agent": "calendar", "status": "ok", "answer": "Booked for 11am."}]
    history = [{"query": "update that case to high priority", "answer": "Case 20 priority updated to high."}]

    email_task = resolve_subtask_task(subtasks[1], 1, same_turn_results, history)

    assert "Case 20 priority updated to high." in email_task
    assert "Booked for 11am." not in email_task  # the same-turn booking is NOT pulled in


def test_history_turn_reference_feeds_a_case_note_not_just_email():
    # Regression shape of issue #70: "add a note to that case summarizing the
    # research findings" needs the PRIOR turn's research answer. The old
    # mechanism that pulls a history fact into a subtask was hardcoded to the
    # email agent only, so a case subtask got nothing. Here content_source is
    # agent-agnostic: any agent's subtask can declare a history_turn source.
    subtasks, error = parse_structured_plan(
        '[{"agent": "case", "task": "add a note to that case summarizing the research findings", '
        '"content_source": {"kind": "history_turn", "turn_index": -1}}, '
        '{"agent": "notification", "task": "notify the compliance officer that the case was opened, medium severity", '
        '"content_source": {"kind": "self"}}]',
        {"case", "notification"},
    )
    assert error is None
    history = [{
        "query": "research recent FinCEN guidance on cryptocurrency mixing services",
        "answer": "FinCEN guidance requires enhanced due diligence on mixing-service exposure under 31 CFR 1010.610.",
    }]

    case_task = resolve_subtask_task(subtasks[0], 0, same_turn_results=[], history=history)

    assert "FinCEN guidance requires enhanced due diligence" in case_task


def test_entity_reference_carries_an_explicit_case_id_not_a_guess():
    # Shape of issues #72/#73: "add a note to that case" should carry the
    # real case id code-resolved from the Planner's own explicit reference,
    # not left for the case agent's own LLM parse to infer from prose (which
    # issue #73 shows is non-deterministic) or risk picking up an unrelated
    # account number in the text (which issue #72's drift is adjacent to).
    subtasks, error = parse_structured_plan(
        '[{"agent": "case", "task": "add a note summarizing the research findings", '
        '"content_source": {"kind": "entity", "entity_type": "case", "entity_id": 6}}]',
        {"case"},
    )
    assert error is None

    task = resolve_subtask_task(subtasks[0], 0, same_turn_results=[], history=None)

    assert "regarding case 6" in task


def test_entity_ref_and_history_turn_content_source_combine_issue70_and_73_shape():
    # Phase 1 live check gap (#70 + #73 combined): "add a note to that case
    # summarizing the research" needs BOTH an entity to resolve (the case)
    # AND a content source (the research, from history) at once. A single
    # one-of-four content_source can't express both — entity_ref is the
    # separate field that lets them combine instead of forcing a choice.
    subtasks, error = parse_structured_plan(
        '[{"agent": "case", "task": "add a note summarizing the research findings", '
        '"entity_ref": {"entity_type": "case", "entity_id": 22}, '
        '"content_source": {"kind": "history_turn", "turn_index": -1}}]',
        {"case"},
    )
    assert error is None
    assert subtasks[0]["entity_ref"] == {"entity_type": "case", "entity_id": 22}
    history = [{
        "query": "research recent FinCEN guidance",
        "answer": "FinCEN guidance requires enhanced due diligence under 31 CFR 1010.610.",
    }]

    task = resolve_subtask_task(subtasks[0], 0, same_turn_results=[], history=history)

    # Both resolved: the case is named explicitly, AND the real content is attached.
    assert "regarding case 22" in task
    assert "FinCEN guidance requires enhanced due diligence" in task
    # The entity suffix comes before the content block, not inside it.
    assert task.index("regarding case 22") < task.index("FinCEN guidance")


def test_entity_ref_alone_with_self_content_source():
    subtasks, error = parse_structured_plan(
        '[{"agent": "case", "task": "escalate that case to high priority", '
        '"entity_ref": {"entity_type": "case", "entity_id": 9}, '
        '"content_source": {"kind": "self"}}]',
        {"case"},
    )
    assert error is None

    task = resolve_subtask_task(subtasks[0], 0, same_turn_results=[], history=None)

    assert task == "escalate that case to high priority (regarding case 9)"


def test_malformed_entity_ref_is_repaired_to_none_not_dropped():
    subtasks, error = parse_structured_plan(
        '[{"agent": "case", "task": "update it", "entity_ref": "case 6", '
        '"content_source": {"kind": "self"}}, '
        '{"agent": "case", "task": "update it too", '
        '"entity_ref": {"entity_type": "account", "entity_id": 9}, '
        '"content_source": {"kind": "self"}}]',
        {"case"},
    )
    assert error is None
    assert subtasks[0]["entity_ref"] is None
    assert subtasks[1]["entity_ref"] is None


def test_out_of_range_same_turn_index_is_a_safe_no_op():
    subtasks, error = parse_structured_plan(
        '[{"agent": "email", "task": "email sam the summary", '
        '"content_source": {"kind": "same_turn", "subtask_index": 5}}]',
        {"email"},
    )
    assert error is None

    task = resolve_subtask_task(subtasks[0], 0, same_turn_results=[], history=None)

    assert task == "email sam the summary"  # unresolvable reference -> unchanged, not an error


def test_malformed_content_source_is_repaired_to_self_not_dropped():
    subtasks, error = parse_structured_plan(
        '[{"agent": "email", "task": "send the update", "content_source": "same_turn"}, '
        '{"agent": "case", "task": "update the case", "content_source": {"kind": "entity", "entity_type": "case", "entity_id": "not-a-number"}}]',
        {"email", "case"},
    )
    assert error is None
    assert subtasks[0]["content_source"] == {"kind": "self"}
    assert subtasks[1]["content_source"] == {"kind": "self"}


def test_unparseable_json_falls_back_with_a_reason_not_a_crash():
    subtasks, error = parse_structured_plan("not json at all", {"compliance"})
    assert subtasks == []
    assert error is not None and error.startswith("json_parse_error")


def test_unknown_agent_name_is_dropped_like_the_free_text_parser():
    subtasks, error = parse_structured_plan(
        '[{"agent": "sorcery", "task": "cast a spell", "content_source": {"kind": "self"}}, '
        '{"agent": "compliance", "task": "what is a CTR?", "content_source": {"kind": "self"}}]',
        {"compliance"},
    )
    assert error is None
    assert [s["agent"] for s in subtasks] == ["compliance"]


def test_none_agent_short_circuits_like_the_free_text_parser():
    subtasks, error = parse_structured_plan(
        '[{"agent": "none", "task": "just a greeting", "content_source": {"kind": "self"}}, '
        '{"agent": "compliance", "task": "ignored", "content_source": {"kind": "self"}}]',
        {"compliance"},
    )
    assert error is None
    assert subtasks == [{"agent": "none", "task": "just a greeting", "content_source": {"kind": "self"}, "entity_ref": None}]


# --- order_by_same_turn -------------------------------------------------

import pytest

from subtask_schema import order_by_same_turn


def _st(agent, idx=None, **extra):
    cs = {"kind": "self"} if idx is None else {"kind": "same_turn", "subtask_index": idx}
    return {"agent": agent, "task": f"{agent} task", "content_source": cs, "entity_ref": None, **extra}


def test_order_already_correct_plan_is_unchanged():
    plan = [_st("research"), _st("email", 0)]
    out, notes = order_by_same_turn(plan)
    assert out is plan and notes == []


def test_order_moves_dependent_after_source_and_remaps_index():
    plan = [_st("email", 1), _st("research")]
    out, notes = order_by_same_turn(plan)
    assert [s["agent"] for s in out] == ["research", "email"]
    assert out[1]["content_source"] == {"kind": "same_turn", "subtask_index": 0}
    assert plan[0]["content_source"]["subtask_index"] == 1  # input not mutated
    assert notes


def test_order_remap_with_three_subtasks_and_independent_stay_stable():
    plan = [_st("email", 2), _st("calendar"), _st("research")]
    out, _ = order_by_same_turn(plan)
    assert [s["agent"] for s in out] == ["calendar", "research", "email"]
    assert out[2]["content_source"]["subtask_index"] == 1


def test_order_cycle_fails_open_without_raising():
    plan = [_st("email", 1), _st("research", 0), _st("calendar")]
    out, notes = order_by_same_turn(plan)
    assert [s["agent"] for s in out] == ["calendar", "email", "research"]
    assert any("cycle" in n for n in notes)


@pytest.mark.parametrize("bad", [0, 9, -1, "1", None, True, 1.5])
def test_order_self_or_unusable_reference_keeps_order(bad):
    plan = [_st("research"), _st("email", bad)]
    out, _ = order_by_same_turn(plan)
    assert [s["agent"] for s in out] == ["research", "email"]
