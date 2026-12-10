"""Answer-LLM hints: code-computed threshold facts + a few keyed notes.

`answer_hints()` is appended to the intent description by `summarizer_node`
(no change to the Bedrock/Groq `.summarize()` interface). It has two parts:

* Dollar thresholds - delegated to `threshold_facts.py` (generic, typed
  table, comparison computed in code; replaced the old hand-keyed
  `amount_fact`, GitHub #16/#17).
* `domain_notes` - three narrowly keyed clarifications (SAR
  confidentiality, where the AML-program CDD minimum lives, which HIPAA
  section governs subpoenas). NOT generalised: they are non-numeric, the
  generic mechanism does not cover them, and they stay only because issue #16
  measured them helping (re-measured on origin/main, eval/answer_notes_heldout.json,
  3 reps: note-firing queries 39/45 with vs 31/45 without; a generic per-excerpt
  paragraph pointer reached 33/45 and was reverted). Do not add more. Each is emitted
  ONLY when its query pattern matches AND the section it points to is among
  the retrieved excerpts. Never raises.
"""

import re

from regime_scope import mixed_note, regime_note
from threshold_facts import threshold_block


# Frameworks the 4-domain KB does not cover (label, pattern). Used for a deterministic scope
# notice in agents.py and a hint so the model does not describe them from memory (GitHub #35).
OUT_OF_SCOPE = (
    ("GDPR", r"\bgdpr\b|general data protection regulation"),
    ("CCPA/CPRA", r"\bccpa\b|\bcpra\b"),
    ("SOC 2", r"\bsoc ?2\b"),
    ("PCI DSS", r"\bpci[- ]?dss\b"),
    ("ISO 27001", r"\biso[- ]?27001\b"),
    ("MiFID", r"\bmifid\b"),
    ("Basel", r"\bbasel\b"),
)


def out_of_scope_labels(query) -> list:
    q = str(query or "")
    return [label for label, pat in OUT_OF_SCOPE if re.search(pat, q, re.I)]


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
    labels = out_of_scope_labels(query)
    if labels:
        notes.append(
            f"{', '.join(labels)} is NOT covered by the regulatory excerpts. Do not state its requirements from memory; "
            "answer only what the excerpts support and do not present an excerpt about a different regime as if it were that one."
        )
    return notes


def answer_hints(query, intent_label, source_ids, asked=None, fact_kind=None, regime=None) -> str:
    """All hints joined as one block ('' when there are none). Never raises."""
    try:
        parts = []
        block = threshold_block(query, source_ids, asked, fact_kind)  # generic, code-computed (threshold_facts.py)
        if block:
            parts.append(block)
        parts.extend(f"Clarification: {n}" for n in domain_notes(query, source_ids))
        note = mixed_note(query) or regime_note(query, regime)  # spans several regimes (GitHub #53) / names one (GitHub #41)
        if note:
            parts.append(f"Clarification: {note}")
        return "\n".join(parts)
    except Exception:  # hints are an optional extra; never break an answer
        return ""
