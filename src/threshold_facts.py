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


_ASKS_THRESHOLD_RE = re.compile(
    r"\b(?:threshold|minimum|min\b|floor|dollar (?:amount|figure|value)|how much|what amount|at what amount|limit)", re.I
)


def _stated_text(fact: ThresholdFact) -> str:
    return (
        f"{fact.section} sets {fact.subject} at {_OPS[fact.op]} {_money(fact.amount)} "
        f'(the section says "{fact.quote}"). This is a real dollar threshold in the regulation; state it plainly and '
        "do not say the rule has no dollar amount."
    )


_WORD_COUNTS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12}
_COUNT_RE = re.compile(
    r"\b(\d+|" + "|".join(_WORD_COUNTS) + r")\s+(?:[\w-]+\s+){0,2}?(?:transactions?|deposits?|withdrawals?|payments?|transfers?|wires?)\b", re.I
)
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
    count = (int(m.group(1)) if m.group(1).isdigit() else _WORD_COUNTS[m.group(1).lower()]) if m else 0
    if len(amounts) == 1 and 2 <= count <= 100:
        return amounts * count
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
            # "What is the minimum for a SAR?" names no figure: still state the section's own threshold.
            if not _ASKS_THRESHOLD_RE.search(q):
                return []
            return [_stated_text(f) for f in THRESHOLD_FACTS if _applicable(f, q, ids)]
        multi = multi_amounts(q)
        out = []
        for f in THRESHOLD_FACTS:
            if not _applicable(f, q, ids):
                continue
            if f.concept == "sar_dollar_minimum" and len(multi) > 1:
                # a SAR threshold is met when the activity "involves or aggregates" the amount: compare the
                # total, never each deposit on its own (GitHub #40: "$4,000 each ... falls short of $5,000").
                out.append(_fact_text(f, [sum(multi)], q).replace("(the section says", f"(the {len(multi)} transactions aggregate; the section says"))
            else:
                out.append(_fact_text(f, amounts, q))
        return out
    except Exception:  # an optional extra; never break an answer
        return []


def threshold_block(query, source_ids, asked=None, fact_kind=None) -> str:
    """The facts as one block starting 'Computed amount check' ('' if none)."""
    facts = threshold_facts(query, source_ids)
    multi = multi_amounts(query)
    note = multi_txn_note(multi, source_ids) if multi else ""
    facts += [note] if note else []
    facts += deadline_facts(query, source_ids, asked, fact_kind)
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
    not_applies: re.Pattern = None


_DEADLINE_CUE = r"deadline|due date|how (many days|long)|within how|time ?frame|time limit|by when|when (is|must|do|does|should|are|can|will)|how soon|days (to|after)|timeline|how (?:quickly|fast)|how much time|by what date"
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

# HIPAA breach-notification deadlines (GitHub #40): the 60-day outer limit never reached the answer.
# A privacy incident worded without the word "breach" ("a stolen laptop with patient data", "ransomware hit our EHR")
# still triggers breach notification (GitHub #53). Needs an incident word and a health-data word together, so
# "breach of contract" or a bank's own data incident does not match.
# "breach" in the legal sense (breach of contract / of the agreement with our business associate / of the BAA /
# of fiduciary duty / a vendor "breached our agreement") is not a privacy incident, so it is not an incident cue.
LEGAL_BREACH_NOT = (
    r"(?!\s+(?:(?:of|under)\s+)?(?:the\s+|our\s+|a\s+|an\s+|this\s+|that\s+|its\s+|their\s+|my\s+)?"
    r"(?:[\w'-]+\s+){0,2}?(?:contracts?|agreements?|baa|fiduciary|duty|duties|warranty|warranties|trust|covenants?)\b)"
)
BREACH_WORD = rf"\bbreach(?:es|ed)?\b{LEGAL_BREACH_NOT}"
INCIDENT = (
    rf"{BREACH_WORD}|ransomware|malware|phishing|hack\w*|"
    r"\bstol[ea]n?\b|\blost\b|\bmisplaced\b|\bleak\w*|\bexposed\b|unauthori[sz]ed (?:access|disclosure|use)|"
    r"(?:wrong|incorrect) (?:person|recipient|patient|address|fax)|mistakenly (?:sent|emailed|faxed|disclosed)"
)
HEALTH_DATA = (
    r"patients?|\bphi\b|\bephi\b|health (?:information|records?|data)|medical|hipaa|\bhhs\b|hospital|clinic|"
    r"covered entit|business associate|\behrs?\b"
)
_BREACH = rf"(?:{BREACH_WORD}|(?:{INCIDENT})[\s\S]*(?:{HEALTH_DATA})|(?:{HEALTH_DATA})[\s\S]*(?:{INCIDENT}))"
# A head-count of 500+ is a cue by itself, so the 60-day and HHS rules reach "who must be told?" (GitHub #53).
_BIG_HEADCOUNT = (r"\b(?:[5-9]\d{2}|\d{1,3}(?:,\d{3})+|\d{4,})\s+(?:[\w-]+\s+){0,2}?"
                  r"(?:patients?|individuals?|people|persons?|members?|residents?|records?)\b")
_BREACH_CUE = (rf"{_DEADLINE_CUE}|notif|\breport|\btell\b|\btold\b|\binform|\bwho\b|what (?:do|must|should|are)|obligations?|\bowe\b|"
               rf"requirements?|need to do|{_BIG_HEADCOUNT}")
_BA = r"business associate|\bbaa?s?\b|vendor|subcontractor"
_BREACH_APPLIES = _re(rf"(?=[\s\S]*{_BREACH})(?=[\s\S]*({_BREACH_CUE}))")
BREACH_FACTS = (
    DeadlineFact(
        "breach_individual_notice", "45 CFR 164.404",
        "without unreasonable delay and in no case later than 60 calendar days after discovery of a breach",
        "A covered entity must notify each affected individual of a breach of unsecured PHI without unreasonable "
        "delay and in no case later than 60 calendar days after discovery of the breach (45 CFR 164.404(b)); "
        "60 days is an outer limit, not a permitted delay, and 'immediately' is not the rule.",
        _BREACH_APPLIES, _re(_BA),
    ),
    DeadlineFact(
        "breach_hhs_notice", "45 CFR 164.408",
        "contemporaneously with the notice required by",
        "Notice to HHS (the Secretary) depends on size: for a breach of 500 or more individuals, notify HHS "
        "contemporaneously with the individual notice (45 CFR 164.408(b)), i.e. also without unreasonable delay and "
        "no later than 60 calendar days after discovery; for fewer than 500, keep a log and notify HHS not later "
        "than 60 days after the end of each calendar year, for breaches discovered in that year (45 CFR 164.408(c)).",
        _BREACH_APPLIES, _re(_BA),
    ),
    DeadlineFact(
        "breach_media_notice", "45 CFR 164.406",
        "in no case later than 60 calendar days after discovery of a breach",
        "For a breach involving more than 500 residents of a State or jurisdiction, the covered entity must also "
        "notify prominent media outlets serving it, without unreasonable delay and no later than 60 calendar days "
        "after discovery (45 CFR 164.406).",
        _re(rf"(?=[\s\S]*{_BREACH})(?=[\s\S]*({_BREACH_CUE}))(?=[\s\S]*(media|press|state|residents|jurisdiction))"), _re(_BA),
    ),
    DeadlineFact(
        "breach_ba_notice", "45 CFR 164.410",
        "in no case later than 60 calendar days after discovery of a breach",
        "A business associate must notify the covered entity of a breach of unsecured PHI without unreasonable delay "
        "and in no case later than 60 calendar days after discovery (45 CFR 164.410(b)).",
        _re(rf"(?=[\s\S]*{_BREACH})(?=[\s\S]*({_BREACH_CUE}))(?=[\s\S]*({_BA}))"),
    ),
)
_PEOPLE_RE = re.compile(
    r"\b(\d[\d,]*)\s+(?:[\w-]+\s+){0,2}?(?:patients?|individuals?|people|persons?|members?|customers?|residents?|records?)\b", re.I
)


def breach_size_note(query, source_ids) -> str:
    """Computed 500-individual comparison for the HHS notice when the query gives a head-count."""
    try:
        if "45 CFR 164.408" not in {str(s) for s in source_ids or []}:
            return ""
        m = _PEOPLE_RE.search(str(query or ""))
        if not m:
            return ""
        n = int(m.group(1).replace(",", ""))
        if n >= 500:
            media = ""
            if "45 CFR 164.406" in {str(x) for x in source_ids or []}:
                media = (" If more than 500 of them live in one State or jurisdiction, prominent media outlets serving it "
                         "must also be told (45 CFR 164.406).")
            return (f"For the breach of {n:,} individuals: {n:,} is 500 or more individuals, so HHS must be notified "
                    "contemporaneously with the individual notice (45 CFR 164.408(b)), not on the year-end schedule." + media)
        return (f"For the breach of {n:,} individuals: {n:,} is fewer than 500 individuals, so HHS notice is due not later than 60 days after the end of the "
                "calendar year in which the breach was discovered (45 CFR 164.408(c)); individuals are still notified "
                "within 60 calendar days of discovery.")
    except Exception:
        return ""


STRUCTURING_RE = _re(
    r"structur|smurf|\bsplit(s|ting)?\b.{0,40}(deposit|cash|amount|transaction|payment|it up|up over)"
    r"|(break|breaking|broke)\s+(it|the (cash|money|deposit|amount))?\s*up|just (under|below)\b|stay(s|ing)? (under|below)"
    r"|(dodge|evad|avoid|skirt|get around)\w*.{0,40}(report|ctr|threshold|10,?000)"
    r"|(separate|different|consecutive) days.{0,80}(deposit|cash|transaction)|(deposit|cash|transaction).{0,80}(separate|different|consecutive) days"
)


def structuring_cue(query) -> bool:
    """Whether the query describes (or asks about) splitting cash to avoid reporting."""
    return bool(STRUCTURING_RE.search(str(query or "")))


# BSA record retention (GitHub #53): the five-year period is stated once, in 1010.430(d), not in the individual
# recordkeeping sections (1020.410/1010.410), which the answer used to cite for it.
_RETENTION_CUE = r"how (?:long|many years)|retention|for how long|\byears?\b"
RETENTION_FACTS = (
    DeadlineFact(
        "bsa_retention", "31 CFR 1010.430",
        "shall be retained for a period of five years",
        "Records a financial institution must keep under the Bank Secrecy Act regulations must be retained for five "
        "years (31 CFR 1010.430(d)). The five-year period is stated there, not in the individual recordkeeping "
        "sections such as 31 CFR 1020.410 or 1010.410; a copy of each CTR filed is likewise kept five years "
        "(31 CFR 1010.306(a)(2)).",
        _re(rf"(?=[\s\S]*({_RETENTION_CUE}))(?=[\s\S]*record|[\s\S]*\breport)"),
        _re(r"patient|\bphi\b|hipaa|health|\bfda\b|electronic signature|\bsox\b|sarbanes|audit work|auditor"),
    ),
)
_HEALTH_CTX = r"patient|\bphi\b|\behr\b|hipaa|health|\bhhs\b|covered entit|business associate|breach|incident"
RETENTION_FACTS += (
    DeadlineFact(
        "hipaa_retention", "45 CFR 164.530",
        "for six years from the date of its creation",
        "HIPAA documentation (policies, and the records of required notices, breach risk assessments and breach "
        "burden-of-proof documentation) must be retained for six years from the date it was created or last in "
        "effect, whichever is later (45 CFR 164.530(j)(2)). That is the record-keeping period; the 60-day figures in "
        "45 CFR 164.404/164.408 are notification deadlines, not retention periods.",
        _re(rf"(?=[\s\S]*({_RETENTION_CUE}))(?=[\s\S]*({_HEALTH_CTX}))(?=[\s\S]*(?:\bkeep|\bkept|retain|retention|\bstor(?:e|ing)|archiv|maintain))"),
    ),
)
# "How long do we keep X" asks for a retention PERIOD. The deadline cue "how long" also matches it, so without this
# check a retention follow-up about SARs or a breach was handed the SAR 30-day / breach 60-day deadline (GitHub #61/#64).
_KEEP_VERB = re.compile(r"\b(?:keep|kept|keeping|retain\w*|retention|store[ds]?|storing|archiv\w*|hold(?:ing)? on(?:to| to)|preserv\w*|stay on file|maintain\w*)\b", re.I)
_STRONG_DEADLINE = re.compile(
    r"deadline|due date|by when|time ?limit|how soon|how (?:quickly|fast)|within how|\bfile\b|"
    r"\bfiling\b(?!\s+(?:records?|documents?|documentation|copies))|\bnotif(?:y|ied|ying)\b|"
    r"\bsubmit|\breport (?:it|them|this|within)", re.I)


def retention_question(query, asked=None, fact_kind=None) -> bool:
    """True when the question asks how long records are kept, not when something is due. `asked` is the user's own
    words when `query` is an agent-resolved rewrite of them (a follow-up resolved by the Planner can pick up "file"
    / "filing" as a time anchor, "how long to keep CTRs after filing"): the user's own question being a retention
    question settles it (GitHub #64). `fact_kind` is the Planner's schema field, already validated against the
    user's own words (subtask_schema.validated_fact_kind): when present it replaces the regex decision. Never raises."""
    if fact_kind in ("retention", "deadline", "threshold"):
        return fact_kind == "retention"
    try:
        for q in (query, asked):
            q = str(q or "")
            if _KEEP_VERB.search(q) and re.search(_RETENTION_CUE, q, re.I) and not _STRONG_DEADLINE.search(q):
                return True
    except Exception:
        pass
    return False


HIPAA_RETENTION_QUERY = "a covered entity must retain the documentation required for six years from the date of its creation or the date when it last was in effect, whichever is later"


def hipaa_retention_query(query, asked=None, fact_kind=None) -> str:
    """A standalone search for the HIPAA documentation-retention rule (45 CFR 164.530(j)) when a health/breach
    question asks how long records are kept; '' otherwise. A breach-flavoured retention question otherwise
    embeds nearest the breach-notification sections and never retrieves it (GitHub #61). Never raises."""
    try:
        q = str(query or "")
        if retention_question(q, asked, fact_kind) and re.search(_HEALTH_CTX, q, re.I):
            return HIPAA_RETENTION_QUERY
    except Exception:
        pass
    return ""


HIPAA_ACCESS_TIMING_QUERY = "timely action by the covered entity: must act on an individual's request for access to a copy of protected health information no later than 30 days after receipt of the request, with one 30-day extension, and may charge a reasonable cost-based fee"
_ACCESS_CUE = re.compile(
    r"(?:\b(?:cop(?:y|ies)|access|obtain|chart|records?|phi|health information)\b[\s\S]{0,60}\b(?:patient|individual|member)s?\b"
    r"|\b(?:patient|individual|member)s?\b[\s\S]{0,60}\b(?:cop(?:y|ies)|access|obtain|chart|records?|phi|health information)\b"
    r"|right of access|\bcopy of (?:their|his|her|the) (?:online )?(?:chart|records?|health)\b)", re.I)
_REQUEST_WORD = re.compile(r"\bcop(?:y|ies)\b|\baccess|\bobtain|\brequest|\bchart|\bprovid|\bgive\b|\bhand(?:ing)? over|\brelease", re.I)
_NOT_ACCESS = re.compile(r"\bbreach|\bincident|\bnotif|\bsubpoena|\bcourt|\bamend|\baccounting of|\bretention|\bretain", re.I)
_TIMING_ASK = re.compile(_DEADLINE_CUE + r"|\bhow (?:long|soon|quickly)\b|\bturnaround\b|\brespond\b|\bresponse time\b", re.I)


def hipaa_access_timing_query(query, asked=None, fact_kind=None) -> str:
    """A standalone search for the patient right-of-access response time (45 CFR 164.524(b)(2), 30 days) when a
    health question asks how long a provider has to hand over a patient's records (GitHub #125). The section's best
    single chunk for such a question is the fee paragraph (c)(4), so the 30-day paragraph never reached the model.
    The Planner's validated `fact_kind` "deadline" settles that the user wants a time limit, else a timing-word
    regex; the access wording and a health word are still required. Never raises."""
    try:
        q = str(query or "")
        if fact_kind in ("retention", "threshold", "security_rule", "legal_process", "law_enforcement"):
            return ""
        asks_time = fact_kind == "deadline" or any(_TIMING_ASK.search(str(t or "")) for t in (q, asked))
        if asks_time and _ACCESS_CUE.search(q) and _REQUEST_WORD.search(q) and not _NOT_ACCESS.search(q) and re.search(_HEALTH_CTX, q, re.I) and not retention_question(q, asked, fact_kind):
            return HIPAA_ACCESS_TIMING_QUERY
    except Exception:
        pass
    return ""


CTR_DEADLINE_QUERY = "a report shall be filed by the financial institution within 15 days following the day on which the reportable transaction occurred"
CTR_THRESHOLD_QUERY = "financial institution shall file a report of each deposit, withdrawal or exchange of currency involving a transaction in currency of more than $10,000"
THRESHOLD_ASK = re.compile(r"\bthreshold|\bdollar (?:amount|figure|limit|value)|\bhow much\b|\bcut-?off\b|\bminimum\b|\btrigger", re.I)
RETENTION_QUERY = "all records required to be retained by this chapter shall be retained for a period of five years, nature of records and retention period"
_CTR_WORD = re.compile(r"\bctrs?\b|currency (?:transaction )?reports?", re.I)
_DEADLINE_ASK = re.compile(_DEADLINE_CUE, re.I)
_RETENTION_ASK = re.compile(rf"(?:{_RETENTION_CUE}).*\brecords?\b|\brecords?\b.*(?:{_RETENTION_CUE})", re.I | re.S)
# GitHub #113: "how long do we hold onto the paperwork for a wire" / "how many years must we preserve our BSA
# documentation" never say "records", so the retention search never ran. Another record noun counts only together
# with a keep-type verb, so "how many years of documents did the audit cover" is not read as a retention question.
_RECORD_NOUN = re.compile(r"\b(?:paperwork|documentation|documents?|files?|copies|copy)\b", re.I)


def bsa_extra_query(query, asked=None, fact_kind=None) -> str:
    """A standalone search for a CTR filing-deadline or BSA record-retention question ('' otherwise): the
    deadline text (1010.306) and the retention text (1010.430) embed nowhere near a question worded
    "how long do we have to file a currency transaction report" (GitHub #53). Never raises."""
    try:
        q = str(query or "")
        keep = retention_question(q, asked, fact_kind)  # "how long do we keep CTRs" is not a CTR filing-deadline question (#64)
        if not keep and _CTR_WORD.search(q) and _DEADLINE_ASK.search(q):
            return CTR_DEADLINE_QUERY
        if not keep and _CTR_WORD.search(q) and (THRESHOLD_ASK.search(q) or fact_kind == "threshold"):
            return CTR_THRESHOLD_QUERY  # GitHub #128: "look up the CTR threshold" often retrieves 1010.310/1020.310 but not 1010.311's $10,000
        if not keep and cash_over_ctr(q) and _REPORT_ASK.search(q):  # "$18,000 in cash, when must we report it?" never says CTR
            return CTR_DEADLINE_QUERY
        if fact_kind == "retention" and not RETENTION_FACTS[0].not_applies.search(q):
            return RETENTION_QUERY  # GitHub #113: the Planner's validated retention field (evidence quote checked) decides
        if _RETENTION_ASK.search(q) and not RETENTION_FACTS[0].not_applies.search(q):
            return RETENTION_QUERY  # keyword backstop
        if (re.search(_RETENTION_CUE, q, re.I) and _RECORD_NOUN.search(q) and _KEEP_VERB.search(q)
                and not _STRONG_DEADLINE.search(q) and not RETENTION_FACTS[0].not_applies.search(q)):
            return RETENTION_QUERY
    except Exception:
        pass
    return ""


_NOT_CASH = re.compile(r"\b(?:not|no|without|instead of|rather than|isn'?t|wasn'?t)\s+(?:any\s+)?(?:cash|currency)\b", re.I)
_REPORT_ASK = re.compile(rf"{_DEADLINE_CUE}|\breport|\bfile\b|\bfiling|what (?:do|must|should)|(?:have|need|required) to\b|obligations?", re.I)


def cash_over_ctr(query) -> bool:
    """True when the query mentions cash/currency (not "not cash") and a dollar amount above the $10,000 CTR line.
    Never raises."""
    try:
        q = _NOT_CASH.sub(" ", str(query or ""))
        return bool(re.search(r"\bcash\b|\bcurrency\b", q, re.I)) and any(a > 10_000 for a in extract_amounts(q))
    except Exception:
        return False


def deadline_facts(query, source_ids, asked=None, fact_kind=None) -> list:
    """Filing-deadline statements for SAR/CTR questions, only when the section was retrieved."""
    try:
        q, ids = str(query or ""), {str(s) for s in (source_ids or [])}
        pool = RETENTION_FACTS if retention_question(q, asked, fact_kind) else DEADLINE_FACTS + BREACH_FACTS + RETENTION_FACTS
        out = [f.statement for f in pool
               if f.section in ids and not (f.not_applies and f.not_applies.search(q))
               and (f.applies.search(q) or (f.concept == "ctr_deadline" and cash_over_ctr(q)))]
        size = breach_size_note(q, ids) if any(f.concept == "breach_hhs_notice" and f.statement in out for f in BREACH_FACTS) else ""
        return out + ([size] if size else [])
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


# --- post-answer contradiction check (GitHub #40) ------------------------------------------------------------
_NO_DOLLAR_RE = re.compile(
    r"\bno (?:specific |set |fixed |minimum |particular )*(?:dollar|monetary)(?: amount| threshold| minimum| floor| figure)?"
    r"|\bno (?:specific |set |fixed |particular )*(?:dollar |monetary )?(?:threshold|minimum|floor)\b"
    r"|(?:isn't|is not|not) a real (?:filing )?(?:requirement|threshold)|regardless of (?:the )?(?:dollar )?amount",
    re.I,
)
_SHORT_OF = r"(?:fall(?:s|ing)? short of|below|under|less than|(?:does|do|did) not (?:meet|reach|exceed|satisfy)|(?:not|never) (?:meets?|reach(?:es)?|exceeds?|satisf(?:y|ies)))"


def contradiction_notes(answer, query, source_ids) -> list:
    """Verified sentences for a threshold fact the answer contradicts: it says the rule has no dollar amount, or
    that an amount the code computed as MEETING the threshold falls short of it. Never raises."""
    try:
        q, ids, text = str(query or ""), {str(s) for s in (source_ids or [])}, str(answer or "")
        amounts, multi, notes = extract_amounts(q), multi_amounts(q), []
        for f in THRESHOLD_FACTS:
            if not _applicable(f, q, ids):
                continue
            fig = re.escape(f"${f.amount:,.0f}")
            checked = [sum(multi)] if (f.concept == "sar_dollar_minimum" and len(multi) > 1) else amounts
            met = [a for a in checked if meets(a, f.op, f.amount)]
            says_none = _NO_DOLLAR_RE.search(text)
            says_short = bool(met) and re.search(rf"{_SHORT_OF}[^.]{{0,60}}{fig}|{fig}[^.]{{0,60}}{_SHORT_OF}", text, re.I)
            if says_none and (met or not amounts) or says_short:
                best = max(met) if met else None
                notes.append(
                    f"Correction (checked against {f.section}): {f.subject} is {_OPS[f.op]} {_money(f.amount)}"
                    + (f", and {_money(best)} {'is' if best != f.amount else 'is exactly'} {'over' if best > f.amount else 'at'} it, so the threshold IS met." if met else ".")
                    + (" Whether to file also turns on the facts and circumstances, not the amount alone." if f.concept == "sar_dollar_minimum" else "")
                )
        return notes
    except Exception:
        return []


_FIGURE_WORDS = {"five": "(?:5|five)", "six": "(?:6|six)"}


def missing_deadline_notes(answer, query, source_ids, asked=None, fact_kind=None) -> list:
    """Verified deadline statements (SAR 30 days, CTR 15 days, HIPAA breach 60 days) for a deadline question
    whose answer never states the figure. Never raises."""
    try:
        text, notes = str(answer or ""), []
        facts = deadline_facts(query, source_ids, asked, fact_kind)
        for f in DEADLINE_FACTS + BREACH_FACTS + RETENTION_FACTS:
            m = re.search(r"\d+|" + "|".join(_FIGURE_WORDS), f.quote)
            if not m or re.search(rf"\b{_FIGURE_WORDS.get(m.group(0), m.group(0))}\b", text):
                continue
            if f.statement in facts:
                notes.append(f"Deadline (checked against {f.section}): {f.statement}")
        # The HHS rule has no digit to look for: when the head-count is 500+, make sure the answer says HHS is told
        # at the same time as the individuals (45 CFR 164.408(b)).
        size = next((x for x in facts if x.startswith("For the breach of") and "500 or more" in x), "")
        if size and not re.search(r"contemporaneous|same time|simultaneous|concurrent", text, re.I):
            notes.append(f"Deadline (checked against 45 CFR 164.408): {size}")
        return notes
    except Exception:
        return []


# --- post-answer citation / timing fixes (GitHub #53) ----------------------------------------------------------
_SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
_CITE_NUM = re.compile(r"\b(\d{1,2}) CFR (?:§ ?)?(\d+\.\d+[A-Za-z0-9]*)")
_HHS_RE = re.compile(r"\bHHS\b|\bSecretary\b|Department of Health", re.I)
_IMMEDIATELY_RE = re.compile(r"\bimmediate(?:ly)?\b|\bright away\b", re.I)
_DEADLINE_SUBJECT = {"sar_deadline": re.compile(r"\bsars?\b|suspicious", re.I), "ctr_deadline": re.compile(r"\bctrs?\b|currency transaction", re.I)}


def fix_hhs_immediately(answer, query, source_ids) -> str:
    """Replace a sentence that says HHS must be told "immediately" with the verified 164.408 rule (it is
    contemporaneous with the individual notice for 500+, year-end for fewer; never "immediately").
    Only when 164.408 was retrieved. Unchanged otherwise. Never raises."""
    try:
        ids = {str(s) for s in source_ids or []}
        if "45 CFR 164.408" not in ids:
            return answer
        sentences = _SENTENCES.split(str(answer or ""))
        bad = [s for s in sentences if _HHS_RE.search(s) and _IMMEDIATELY_RE.search(s)]
        if not bad:
            return answer
        fact = next(f.statement for f in BREACH_FACTS if f.concept == "breach_hhs_notice")
        fixed, done = [], False
        for s in sentences:
            if s in bad:
                if not done:
                    fixed.append(breach_size_note(query, ids) or fact)
                    done = True
                continue
            fixed.append(s)
        return " ".join(fixed)
    except Exception:
        return answer


def fix_misattributed_deadlines(answer, evidence) -> str:
    """Point a "15 days"/"30 days" filing-deadline sentence at the section that states it. A sentence giving a
    CTR/SAR deadline but citing only a retrieved section whose text states no such period (the CTR 15 days
    cited to 1010.311, which has no deadline; it is in 1010.306) gets the right section number. Only when the
    stating section was retrieved and is not already cited in that sentence. Never raises."""
    try:
        from claim_guards import durations

        texts = {str(e["source_id"]): str(e.get("text", "")) for e in evidence or []}
        out = []
        for sentence in _SENTENCES.split(str(answer or "")):
            for f in DEADLINE_FACTS:
                m = re.search(r"\d+", f.quote)
                period = (int(m.group(0)), "day") if m else None
                if not period or f.section not in texts or period not in durations(sentence):
                    continue
                if not _DEADLINE_SUBJECT[f.concept].search(sentence):
                    continue
                number = f.section.split()[-1]
                if re.search(rf"(?<![\w.]){re.escape(number)}(?!\w)", sentence):
                    continue  # the right section is already cited
                for title, num in _CITE_NUM.findall(sentence):
                    sid = f"{title} CFR {num}"
                    if sid in texts and sid != f.section and period not in durations(texts[sid]):
                        sentence = re.sub(rf"(?<![\w.]){re.escape(num)}(?!\w)", number, sentence)
            out.append(sentence)
        return " ".join(out)
    except Exception:
        return answer


# Narrower than _SHORT_OF: no bare "under"/"below"/"less than", which are ordinary prepositions ("under 31 CFR 1020.410").
_NOT_MET = r"(?:fall(?:s|ing)? short of|(?:does|do|did) not (?:meet|reach|exceed|satisfy|trigger)|(?:not|never) (?:meets?|reach(?:es)?|exceeds?|satisf(?:y|ies)))"


def strip_contradicted_sentences(answer, query, source_ids) -> str:
    """Drop sentences that say a figure falls short of a threshold the code computed it MEETS (GitHub #53: "exactly
    $5,000 does not meet the SAR minimum" next to the appended correction). Only when every amount in the
    query meets the threshold, so a legitimate "the $4,000 deposit alone is below $5,000" is never removed.
    Unchanged if nothing matches or nothing would be left. Never raises."""
    try:
        q, ids, text = str(query or ""), {str(s) for s in (source_ids or [])}, str(answer or "")
        amounts, multi, bad = extract_amounts(q), multi_amounts(q), []
        for f in THRESHOLD_FACTS:
            if not _applicable(f, q, ids):
                continue
            checked = [sum(multi)] if (f.concept == "sar_dollar_minimum" and len(multi) > 1) else amounts
            if not checked or not all(meets(a, f.op, f.amount) for a in checked):
                continue
            fig = re.escape(f"${f.amount:,.0f}")
            bad.append(re.compile(rf"{_NOT_MET}[^.]{{0,60}}{fig}|{fig}[^.]{{0,60}}{_NOT_MET}", re.I))
        sentences = _SENTENCES.split(text)
        kept = [s for s in sentences if not any(p.search(s) for p in bad)]
        return " ".join(kept) if kept and len(kept) < len(sentences) else answer
    except Exception:
        return answer
