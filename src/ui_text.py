"""Presentation helper shared by the Streamlit pages (no business logic)."""
import re

_UNESCAPED_DOLLAR = re.compile(r"(?<!\\)\$")


def escape_dollars(text: str) -> str:
    """Escape `$` so Streamlit's markdown doesn't treat "$10,000 ... $5,000"
    as an inline LaTeX span (issue #29). Already-escaped `\\$` is left alone."""
    return _UNESCAPED_DOLLAR.sub(r"\\$", text or "")
