"""Structured dollar-threshold facts, with the amount-vs-threshold comparison
computed in code (issues #16/#17: "guarantees in code, hints in prompts").

Nova Micro mis-compares numbers ("$10,500 is below $10,000") and mis-reads
strict vs inclusive wording ("more than $10,000" vs "$3,000 or more"). So
the comparison is never left to the model: each regulation's dollar
threshold is declared ONCE, as typed data (`THRESHOLD_FACTS`), keyed by
regulation concept and the KB section that contains it - not by any
evaluation case - and `threshold_facts()` compares the dollar amounts found
in the query against every applicable threshold, handing the model a
verified sentence to follow.

Guards (so a fact can never mislead or introduce an unseen citation):
* a fact is only emitted when its section is among the retrieved excerpts
  actually shown to the model;
* a fact is only emitted when the query mentions the concept (`applies`)
  and not a competing one (`not_applies`, e.g. a bank CTR vs a dealer's
  Form 8300 - the same $10,000 wording lives in two sections);
* each fact's `quote` is the verbatim KB wording; tests assert it is still
  present in data/kb.json, so the table cannot silently drift from the KB.

Adding a threshold is one table row (plus a test row), not new code.
Never raises.
"""

import re
from dataclasses import dataclass

_AMOUNT_RE = re.compile(
    r"\$\s*(\d[\d,]*(?:\.\d+)?)\s*(k|thousand|million|m)?\b"
    r"|\b(\d[\d,]*(?:\.\d+)?)\s*(k|thousand|million)?\s+dollars\b",
    re.IGNORECASE,
)
_MULT = {"k": 1_000, "thousand": 1_000, "m": 1_000_000, "million": 1_000_000}
_AGGREGATE_RE = re.compile(r"same (business )?day|aggregat|total|combined|series|related|multiple|\btwo\b|\bthree\b", re.I)
_OPS = {">": "more than", ">=": "at least"}


def extract_amounts(query) -> list:
    """Dollar amounts mentioned in `query`, in order, as floats."""
    amounts = []
    for m in _AMOUNT_RE.finditer(str(query or "")):
        raw, mult = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        amounts.append(value * _MULT.get((mult or "").lower(), 1))
    return amounts


def meets(amount: float, op: str, limit: float) -> bool:
    """Whether `amount` satisfies `op limit` (">" strict, ">=" inclusive)."""
    if op == ">":
        return amount > limit
    if op == ">=":
        return amount >= limit
    raise ValueError(f"unknown operator {op!r}")


def _money(value: float) -> str:
    return f"${value:,.0f}" if value == int(value) else f"${value:,.2f}"


@dataclass(frozen=True)
class ThresholdFact:
    concept: str
    section: str  # source_id of the KB section that states the threshold
    op: str  # ">" = strictly more than, ">=" = at least
    amount: float
    quote: str  # verbatim KB wording (verified against data/kb.json in tests)
    subject: str  # what the dollar figure is compared to, in plain words
    applies: re.Pattern  # query must mention the concept
    not_applies: re.Pattern = None  # ...and not this competing concept


def _re(p):
    return re.compile(p, re.IGNORECASE)


_DEALER = r"trade or business|8300|dealer|jewel|retail|auction|attorney|\bnon-?bank"
_CARRY = r"transport|carry|carrying|mail|ship|cmir|border|out of the united states|into the united states|abroad"
_FOREIGN_ACCT = r"foreign (financial |bank )?account|fbar"
_INTL = r"international|foreign|outside the (u\.?s|united states)|abroad|cross-border"

THRESHOLD_FACTS = (
    ThresholdFact(
        "currency_transaction_report", "31 CFR 1010.311", ">", 10_000,
        "a transaction in currency of more than $10,000",
        "a bank's currency transaction report (CTR) threshold",
        _re(r"\bctrs?\b|currency|cash|money order|cashier|deposit|withdraw"),
        _re(f"{_DEALER}|{_CARRY}|{_FOREIGN_ACCT}"),
    ),
    ThresholdFact(
        "sar_dollar_minimum", "31 CFR 1020.320", ">=", 5_000,
        "aggregates at least $5,000 in funds or other assets",
        "the general dollar minimum for a bank's suspicious activity report (SAR)",
        _re(r"\bsars?\b|suspicious"),
    ),
    ThresholdFact(
        "funds_transfer_records", "31 CFR 1020.410", ">=", 3_000,
        "a funds transfer in the amount of $3,000 or more",
        "a bank's funds-transfer recordkeeping requirement",
        _re(r"wire|funds transfer|transmittal|payment order"),
        _re(_INTL),
    ),
    ThresholdFact(
        "travel_rule", "31 CFR 1010.410", ">=", 3_000,
        "transmittal of funds in the amount of $3,000 or more",
        "the funds transmittal (travel rule) requirement",
        _re(r"travel rule|transmittal|funds transfer|wire"),
        _re(_INTL),
    ),
    ThresholdFact(
        "monetary_instrument_sales", "31 CFR 1010.415", ">=", 3_000,
        "for $3,000 or more in currency",
        "the recordkeeping requirement for selling a bank check, cashier's check, money order or traveler's check for currency",
        _re(r"cashier|money order|traveler|bank check|bank draft"),
    ),
    ThresholdFact(
        "currency_transport_report", "31 CFR 1010.340", ">", 10_000,
        "in an aggregate amount exceeding $10,000 at one time",
        "the report for transporting currency or monetary instruments across the U.S. border (CMIR)",
        _re(_CARRY),
    ),
    ThresholdFact(
        "foreign_account_report", "31 CFR 1010.306", ">", 10_000,
        "foreign financial accounts exceeding $10,000",
        "the report of foreign financial accounts (FBAR)",
        _re(_FOREIGN_ACCT),
    ),
    ThresholdFact(
        "nonbank_currency_report", "31 CFR 1010.330", ">", 10_000,
        "receives currency in excess of $10,000",
        "a trade or business's report of currency received (Form 8300)",
        _re(_DEALER),
    ),
)


def _applicable(fact: ThresholdFact, query: str, source_ids) -> bool:
    if fact.section not in source_ids:
        return False
    if not fact.applies.search(query):
        return False
    return not (fact.not_applies and fact.not_applies.search(query))


def _verdict(amount: float, fact: ThresholdFact) -> str:
    limit = _money(fact.amount)
    wording = _OPS[fact.op]
    if meets(amount, fact.op, fact.amount):
        rel = "equal to" if amount == fact.amount else "greater than"
        return f"{_money(amount)} is {rel} {limit}, which IS {wording} {limit}: the threshold IS met."
    if amount == fact.amount:
        return f"{_money(amount)} is exactly {limit}, which is NOT {wording} {limit}: the threshold is NOT met."
    return f"{_money(amount)} is less than {limit}, which is NOT {wording} {limit}: the threshold is NOT met."


def _fact_text(fact: ThresholdFact, amounts: list, query: str) -> str:
    parts = [_verdict(a, fact) for a in amounts[:6]]
    if 2 <= len(amounts) <= 6 and _AGGREGATE_RE.search(query):
        total = sum(amounts)
        parts.append(
            f"If these amounts are aggregated (same business day or related transactions) the total is "
            f"{_money(total)}: " + _verdict(total, fact)
        )
    return (
        f"{fact.section} sets {fact.subject} at {_OPS[fact.op]} {_money(fact.amount)} "
        f'(the section says "{fact.quote}"). ' + " ".join(parts)
    )


def threshold_facts(query, source_ids) -> list:
    """Computed, verified amount-vs-threshold sentences (possibly empty)."""
    try:
        q = str(query or "")
        amounts = extract_amounts(q)
        ids = {str(s) for s in (source_ids or [])}
        if not amounts:
            return []
        return [_fact_text(f, amounts, q) for f in THRESHOLD_FACTS if _applicable(f, q, ids)]
    except Exception:  # an optional extra; never break an answer
        return []


def threshold_block(query, source_ids) -> str:
    """The facts as one block starting 'Computed amount check' ('' if none)."""
    facts = threshold_facts(query, source_ids)
    if not facts:
        return ""
    return "Computed amount check (verified arithmetic, trust it over your own comparison):\n" + "\n".join(
        f"- {f}" for f in facts
    )
