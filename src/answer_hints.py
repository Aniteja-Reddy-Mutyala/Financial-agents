"""Deterministic, cheap helpers that give the answer LLM verified facts.

Nova Micro (the default model) mis-compares numbers ("$10,500 is below
$10,000") and sometimes attributes a requirement to the wrong section.
Prompt wording alone did not fix that, so `answer_hints()` computes two
kinds of hints from the query and from which sections were actually
retrieved, and `summarizer_node` appends them to the intent description
(no change to the Bedrock/Groq `.summarize()` interface):

* `amount_fact` - extracts dollar amounts from the query and states, for
  the intents with a well-known threshold, whether each is above it. Pure
  arithmetic, so the model never has to compare numbers itself.
* `domain_notes` - a short list of narrowly keyed clarifications (SAR
  confidentiality, where the AML-program CDD minimum lives, which HIPAA
  section governs subpoenas). Each is emitted ONLY when its query pattern
  matches AND the section it points to is among the retrieved excerpts, so
  a note can never introduce a citation the model was not shown.

These are hand-written and deliberately small; they do not generalize to
other questions. Never raises.
"""

import re

_AMOUNT_RE = re.compile(
    r"\$\s*(\d[\d,]*(?:\.\d+)?)\s*(k|thousand|million|m)?\b"
    r"|\b(\d[\d,]*(?:\.\d+)?)\s*(k|thousand|million)?\s+dollars\b",
    re.IGNORECASE,
)
_MULT = {"k": 1_000, "thousand": 1_000, "m": 1_000_000, "million": 1_000_000}

# intent -> (threshold, "more" = strictly more than / "atleast" = >=, citation, rule wording)
_THRESHOLDS = {
    "ctr_filing": (10_000, "more", "31 CFR 1010.311", 'currency transactions of "more than $10,000"'),
    "sar_filing": (5_000, "atleast", "31 CFR 1020.320", 'transactions of "at least $5,000"'),
}
# Funds-transfer recordkeeping threshold (31 CFR 1020.410(a)): $3,000 or more.
_FUNDS_TRANSFER_RE = re.compile(r"\bwire|funds transfer|payment order", re.IGNORECASE)
_INTERNATIONAL_RE = re.compile(r"international|foreign|outside the (u\.?s|united states)|abroad|cross-border", re.IGNORECASE)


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


def _money(value: float) -> str:
    return f"${value:,.0f}" if value == int(value) else f"${value:,.2f}"


def _threshold_for(query, intent_label):
    if intent_label in _THRESHOLDS:
        return _THRESHOLDS[intent_label]
    if (
        intent_label == "recordkeeping"
        and _FUNDS_TRANSFER_RE.search(query)
        and not _INTERNATIONAL_RE.search(query)
    ):
        return (3_000, "atleast", "31 CFR 1020.410", 'funds transfers "of $3,000 or more"')
    return None


def amount_fact(query, intent_label):
    """A computed 'amount vs threshold' statement, or None."""
    threshold = _threshold_for(str(query or ""), intent_label)
    amounts = extract_amounts(query)
    if not threshold or not amounts:
        return None
    limit, mode, cite, wording = threshold
    parts = []
    for a in amounts[:4]:
        if a == limit:
            exact = f"{_money(a)} is exactly {_money(limit)}"
            parts.append(
                exact + (", which is NOT more than it, so the threshold is NOT exceeded."
                         if mode == "more" else ", which meets it (\"or more\" includes the exact amount).")
            )
        elif a > limit:
            parts.append(f"{_money(a)} is MORE than {_money(limit)}, so the threshold IS met/exceeded.")
        else:
            parts.append(f"{_money(a)} is LESS than {_money(limit)}, so the threshold is NOT met.")
    return (
        f"Computed amount check (verified arithmetic, trust it over your own comparison): {cite} covers "
        f"{wording}. " + " ".join(parts)
    )


def _ids_contain(source_ids, fragment) -> bool:
    return any(fragment in sid for sid in source_ids)


def domain_notes(query, source_ids) -> list:
    """Clarifications keyed on the query AND on the section being retrieved."""
    q = str(query or "").lower()
    ids = [str(s) for s in (source_ids or [])]
    notes = []
    if (
        re.search(r"\bsars?\b|suspicious activity report", q)
        and re.search(r"shar|disclos|tell|reveal|correspondent|notify", q)
        and _ids_contain(ids, "1020.320")
    ):
        notes.append(
            "A SAR, and any information that would reveal its existence, is confidential: a bank may not "
            "disclose it (31 CFR 1020.320(e)), apart from the narrow exceptions in (e)(1)(ii) such as "
            "disclosure to FinCEN, law enforcement or the bank's regulator. The voluntary information-sharing "
            "safe harbor (31 CFR 1010.540) covers sharing information about possible money laundering or "
            "terrorist activity among financial institutions that filed notice with FinCEN; it is not a safe "
            "harbor for disclosing a SAR or its existence. Underlying transaction facts may be shared; the "
            "SAR itself may not."
        )
    if (
        "customer due diligence" in q
        and re.search(r"aml program|anti-money laundering program", q)
        and _ids_contain(ids, "1020.210")
    ):
        notes.append(
            "The minimum customer-due-diligence element of a bank's AML program is 31 CFR 1020.210(a)(2)(v): "
            "risk-based procedures for ongoing customer due diligence (understand the nature and purpose of "
            "customer relationships to build a risk profile; ongoing monitoring to report suspicious "
            "transactions and update customer information, including beneficial owners of legal entity "
            "customers). 31 CFR 1010.620 is only the due diligence program for private banking accounts; do "
            "not attribute the general CDD minimums to it."
        )
    if "subpoena" in q and _ids_contain(ids, "164.512"):
        notes.append(
            "The rule for disclosing PHI in response to a subpoena, discovery request or other lawful process "
            "is 45 CFR 164.512(e) (judicial and administrative proceedings) - cite 164.512(e), not 164.520 "
            "(notice of privacy practices) or 164.509. Under 164.512(e)(1) the covered entity may disclose "
            "(i) in response to a court order, only what the order expressly authorizes, or (ii) in response to "
            "a subpoena WITHOUT a court order only if it receives satisfactory assurance from the requesting "
            "party that the individual was given notice of the request (164.512(e)(1)(iii)) or that a qualified "
            "protective order was sought (164.512(e)(1)(iv)-(v)). So the notice duty sits with the requesting "
            "party's assurance; the covered entity must obtain that assurance (or an order) before disclosing."
        )
    return notes


def answer_hints(query, intent_label, source_ids) -> str:
    """All hints joined as one block ('' when there are none). Never raises."""
    try:
        parts = []
        fact = amount_fact(query, intent_label)
        if fact:
            parts.append(fact)
        parts.extend(f"Clarification: {n}" for n in domain_notes(query, source_ids))
        return "\n".join(parts)
    except Exception:  # hints are an optional extra; never break an answer
        return ""
