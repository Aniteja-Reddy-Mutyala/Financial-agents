import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _no_real_sleep_during_tests(monkeypatch):
    """retry_utils.retry_with_backoff sleeps between retries — every
    *Unavailable-on-failure test now exercises that retry loop (see
    test_retry_utils.py for dedicated coverage of the loop itself), so
    without this the whole suite would pick up several real seconds of
    sleep per failure test. Only the sleep is faked; retry counting and
    backoff math run for real in test_retry_utils.py."""
    monkeypatch.setattr("retry_utils.time.sleep", lambda *a, **kw: None)
