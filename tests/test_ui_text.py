import ast
import glob

from ui_text import escape_dollars


def test_escapes_dollar_amounts_so_markdown_cannot_pair_them_as_latex():
    assert escape_dollars("between $5,000 and $10,000") == r"between \$5,000 and \$10,000"


def test_idempotent_and_leaves_escaped_alone():
    once = escape_dollars("$10,000")
    assert escape_dollars(once) == once == r"\$10,000"


def test_no_dollar_and_empty_inputs():
    assert escape_dollars("no money here") == "no money here"
    assert escape_dollars("") == ""
    assert escape_dollars(None) == ""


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
