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
    r"|\b(\d[\d,]*(?:\.\d+)?)\s*(k|thousand|million)?\s+(?:dollars|usd)\b"
    r"|\busd\s*(\d[\d,]*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_MULT = {"k": 1_000, "thousand": 1_000, "m": 1_000_000, "million": 1_000_000}
_AGGREGATE_RE = re.compile(r"same (business )?day|aggregat|total|combined|series|related|multiple|\btwo\b|\bthree\b", re.I)
_OPS = {">": "more than", ">=": "at least"}


def extract_amounts(query) -> list:
    """Dollar amounts mentioned in `query`, in order, as floats."""
    amounts = []
    for m in _AMOUNT_RE.finditer(str(query or "")):
        if m.group(1):
            raw, mult = m.group(1), m.group(2)
        elif m.group(3):
            raw, mult = m.group(3), m.group(4)
        else:
            raw, mult = m.group(5), None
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


_COUNT_RE = re.compile(r"\b(\d+)\s+(?:[\w-]+\s+){0,2}?(?:transactions?|deposits?|withdrawals?|payments?|transfers?|wires?)\b", re.I)
_MANY_RE = re.compile(r"\b(?:multiple|several|repeated|keeps|consecutive|separate days|different days|several days|few days|each day|every day)\b", re.I)
# Several amounts told as prose across different days ("$9,000 Monday, $9,500 Tuesday ..."), GitHub #36.
_DAYS_RE = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|tues|wed|thu|thur|thurs|fri)\b"
    r"|\b(?:separate|different|consecutive|successive|following|next|few|several|multiple|three|two|four|five)\s+(?:business\s+)?days?\b"
    r"|\bday after day\b|\bnext day\b|\bthe day after\b|\bover (?:a|the) (?:week|weekend|course of)\b|\bon (?:the )?\d{1,2}(?:st|nd|rd|th)\b",
    re.I,
)
MULTI_TXN_PAD = "multiple currency transactions treated as a single transaction during one business day"
MULTI_TXN_QUERY = "structure or assist in structuring a transaction to evade currency transaction reporting requirements"


def multi_amounts(query) -> list:
    """Per-transaction amounts when the query describes several transactions: a count with one amount
    ("4 transactions each of 5000 usd" -> [5000]*4), one amount with an unstated count ("keeps wiring
    6,000" -> [6000]), or several amounts joined by an aggregation cue. Else []."""
    q = str(query or "")
    amounts, m = extract_amounts(q), _COUNT_RE.search(q)
    if len(amounts) == 1 and m and 2 <= int(m.group(1)) <= 100:
        return amounts * int(m.group(1))
    if len(amounts) == 1 and _MANY_RE.search(q):
        return amounts
    return amounts if len(amounts) >= 2 and (_AGGREGATE_RE.search(q) or _DAYS_RE.search(q)) else []


def multi_txn_note(amounts, source_ids) -> str:
    """Computed total plus the aggregation / structuring / SAR rules for several transactions; each
    sentence only when its KB section was retrieved, so it adds no unseen citation."""
    ids = {str(s) for s in source_ids or []}
    ctr, sar = (next(f for f in THRESHOLD_FACTS if f.concept == c) for c in ("currency_transaction_report", "sar_dollar_minimum"))
    total = sum(amounts)
    out = [f"These {len(amounts)} transactions total {_money(total)} (computed in code)."] if len(amounts) > 1 else []
    if ctr.section in ids:
        out.append(f"CTR ({ctr.section}): the largest single one - " + _verdict(max(amounts), ctr))
    if "31 CFR 1010.313" in ids:
        out.append("31 CFR 1010.313(b) aggregates multiple CURRENCY transactions by one person only within ONE business "
                   "day, so spread over several days (or by check/wire) they are not automatically one transaction; "
                   + (f"if all were cash on one business day, then {_verdict(total, ctr)}" if len(amounts) > 1 else ""))
    struct = next((x for x in ("31 CFR 1010.314", "31 CFR 1020.314") if x in ids), None)
    if struct:
        out.append(f"Structuring to evade reporting is itself prohibited ({struct}) even when no single transaction or "
                   "day reaches the CTR threshold; repeated just-below-threshold activity is a red flag to review, "
                   "not proof.")
    if sar.section in ids:
        out.append(f"SAR ({sar.section}): {_verdict(total, sar)} Suspicion, not amount alone, triggers a SAR; "
                   "never tell the customer (31 CFR 1020.320(e)); escalate to the BSA/AML officer.")
    return " ".join(out)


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
    multi = multi_amounts(query)
    note = multi_txn_note(multi, source_ids) if multi else ""
    facts += [note] if note else []
    facts += deadline_facts(query, source_ids)
    s_note = structuring_note(query, source_ids)
    facts += [s_note] if s_note and "1010.314" not in note else []
    if not facts:
        return ""
    return "Computed amount check (verified arithmetic, trust it over your own comparison):\n" + "\n".join(
        f"- {f}" for f in facts
    )


# --- filing deadlines and structuring (GitHub #36) ---------------------------
# Same pattern as THRESHOLD_FACTS: typed data, verbatim KB quote (tests assert
# it is still in data/kb.json), emitted only when its section was retrieved.
@dataclass(frozen=True)
class DeadlineFact:
    concept: str
    section: str
    quote: str
    statement: str  # plain-words rule handed to the model
    applies: re.Pattern


_DEADLINE_CUE = r"deadline|due date|how (many days|long)|within how|time ?frame|time limit|by when|when (is|must|do|does|should)|how soon|days (to|after)"
DEADLINE_FACTS = (
    DeadlineFact(
        "sar_deadline", "31 CFR 1020.320",
        "no later than 30 calendar days after the date of initial detection",
        "A bank must file a SAR no later than 30 calendar days after the date of initial detection of facts that may "
        "constitute a basis for filing; if no suspect was identified it may delay an additional 30 calendar days to "
        "identify one, but never more than 60 calendar days after initial detection (31 CFR 1020.320(b)(3)).",
        _re(rf"(\bsars?\b|suspicious)[\s\S]*({_DEADLINE_CUE})|({_DEADLINE_CUE})[\s\S]*(\bsars?\b|suspicious)"),
    ),
    DeadlineFact(
        "ctr_deadline", "31 CFR 1010.306",
        "shall be filed by the financial institution within 15 days following the day on which the reportable transaction occurred",
        "A CTR must be filed within 15 days following the day on which the reportable transaction occurred "
        "(31 CFR 1010.306(a)(1)).",
        _re(rf"(\bctrs?\b|currency transaction)[\s\S]*({_DEADLINE_CUE})|({_DEADLINE_CUE})[\s\S]*(\bctrs?\b|currency transaction)"),
    ),
)

STRUCTURING_RE = _re(
    r"structur|smurf|\bsplit(s|ting)?\b.{0,40}(deposit|cash|amount|transaction|payment|it up|up over)"
    r"|(break|breaking|broke)\s+(it|the (cash|money|deposit|amount))?\s*up|just (under|below)\b|stay(s|ing)? (under|below)"
    r"|(dodge|evad|avoid|skirt|get around)\w*.{0,40}(report|ctr|threshold|10,?000)"
    r"|(separate|different|consecutive) days.{0,80}(deposit|cash|transaction)|(deposit|cash|transaction).{0,80}(separate|different|consecutive) days"
)


def structuring_cue(query) -> bool:
    """Whether the query describes (or asks about) splitting cash to avoid reporting."""
    return bool(STRUCTURING_RE.search(str(query or "")))


def deadline_facts(query, source_ids) -> list:
    """Filing-deadline statements for SAR/CTR questions, only when the section was retrieved."""
    try:
        q, ids = str(query or ""), {str(s) for s in (source_ids or [])}
        return [f.statement for f in DEADLINE_FACTS if f.section in ids and f.applies.search(q)]
    except Exception:
        return []


def structuring_note(query, source_ids) -> str:
    """Name and legality of structuring for a structuring-style question, only when 1010.314 was retrieved."""
    try:
        ids = {str(s) for s in (source_ids or [])}
        if not structuring_cue(query) or "31 CFR 1010.314" not in ids:
            return ""
        return ("Splitting cash deposits or transactions to evade currency transaction reporting is called "
                "'structuring'; it is prohibited by 31 CFR 1010.314 even when no single transaction or day reaches "
                "the $10,000 CTR threshold and the money is legitimate. Cite 31 CFR 1010.314 for this, not an "
                "unrelated section.")
    except Exception:
        return ""
