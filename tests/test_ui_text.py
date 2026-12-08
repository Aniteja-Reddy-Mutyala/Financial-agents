import ast
import glob

from ui_text import answer_body, escape_dollars


def test_escapes_dollar_amounts_so_markdown_cannot_pair_them_as_latex():
    assert escape_dollars("between $5,000 and $10,000") == r"between \$5,000 and \$10,000"


def test_idempotent_and_leaves_escaped_alone():
    once = escape_dollars("$10,000")
    assert escape_dollars(once) == once == r"\$10,000"


def test_no_dollar_and_empty_inputs():
    assert escape_dollars("no money here") == "no money here"
    assert escape_dollars("") == ""
    assert escape_dollars(None) == ""


def test_answer_body_strips_trailing_citations_for_a_single_subtask():
    # The single-subtask verbatim-forward case (compose_node's own
    # no-LLM-call shortcut) — the only case this stripping is meant for.
    answer = "SOX whistleblower retaliation protections require X.\n\nCitations: 17 CFR 240.14a-101"
    assert answer_body(answer, [{"agent": "compliance", "task": "..."}]) == (
        "SOX whistleblower retaliation protections require X."
    )
    # No subtasks at all (e.g. a clarify/ack static reply) behaves the same.
    assert answer_body(answer, []) == "SOX whistleblower retaliation protections require X."
    assert answer_body(answer, None) == "SOX whistleblower retaliation protections require X."


def test_answer_body_does_not_drop_a_later_agents_answer_github_71():
    """GitHub #71: when the Orchestrator's composer LLM fails on a multi-part
    answer, compose_node's ChatterUnavailable fallback concatenates every
    agent's own answer (`[agent] answer`, in order). If an earlier agent's
    answer (e.g. compliance) ends with its own embedded "Citations:" footer,
    a naive rsplit("...Citations:", 1)[0] would cut everything after that
    footer — silently dropping every later agent's whole answer, with no
    caveat. answer_body must leave a multi-subtask answer alone."""
    compliance_part = (
        "[compliance] SOX whistleblower retaliation protections require X.\n\n"
        "Citations: 17 CFR 240.14a-101"
    )
    case_part = "[case] You have 18 open cases: Case 1 (open), Case 2 (open), ..."
    concatenated = f"{compliance_part}\n\n{case_part}"
    subtasks = [{"agent": "compliance", "task": "..."}, {"agent": "case", "task": "..."}]

    result = answer_body(concatenated, subtasks)

    assert result == concatenated
    assert "18 open cases" in result


def test_answer_body_handles_empty_and_none_answer():
    assert answer_body("", [{"agent": "compliance", "task": "..."}]) == ""
    assert answer_body(None, [{"agent": "compliance", "task": "..."}]) == ""


def test_every_streamlit_page_escapes_st_write():
    """Streamlit pages have no UI tests; guard against a bare st.write(...)."""
    for path in ["app_ui.py", *glob.glob("pages/*.py")]:
        for node in ast.walk(ast.parse(open(path).read())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "write"
                and getattr(node.func.value, "id", "") == "st"
            ):
                arg = node.args[0]
                assert isinstance(arg, ast.Call) and arg.func.id == "escape_dollars", (
                    f"{path}:{node.lineno} st.write without escape_dollars"
                )
