"""Explicit-regime anchoring for the compliance agent (GitHub #41).

The knowledge base spans four regimes that share vocabulary ("records", "reports",
"retain", "certify"). The small intent classifier and the dense retriever then bleed
across them: a question that says "SOX" was classified `recordkeeping`, padded with
"BSA recordkeeping requirements" and answered from 31 CFR. When the user NAMES exactly
one regime, that is a stronger signal than either model, so it is applied in code:

* `query_regime()` - the one regime the query names, or None (none or several named).
* `anchor_intent()` - replaces a classifier label from a different regime.
* `filter_hits()` - keeps only evidence from the named regime's CFR title.
* `regime_note()` - tells the answer model to say so when the excerpts do not address
  the point, instead of borrowing another regime's rule.
* `not_covered_reply()` - static honest answer when nothing in that regime matches.

Pure functions, never raise.
"""

import re

REGIMES = {
    "sox": {
        "label": "SOX (Sarbanes-Oxley)",
        "gap_prone": True,  # five hand-picked sections: questions often fall outside them
        "prefix": "17 CFR",
        "intent": "sox_internal_controls",
        "pattern": re.compile(r"\bsox\b|sarbanes|\bsection (?:302|404)\b|\bsox ?(?:302|404)\b", re.I),
    },
    "hipaa": {
        "label": "HIPAA",
        "prefix": "45 CFR",
        "intent": "hipaa_privacy_security",
        "pattern": re.compile(r"\bhipaa\b|\bephi\b|\bphi\b|protected health information", re.I),
    },
    "fda": {
        "label": "FDA Part 11",
        "prefix": "21 CFR",
        "intent": "fda_e_records",
        "pattern": re.compile(r"\bfda\b|part 11\b|21 cfr", re.I),
    },
    "bsa": {
        "label": "BSA/AML",
        "prefix": "31 CFR",
        "intent": None,  # several BSA intents; the classifier's own BSA label is kept
        "pattern": re.compile(r"\bbsa\b|\baml\b|\bsars?\b|\bctrs?\b|fincen|suspicious activity|money laundering|currency transaction", re.I),
    },
}

_BSA_INTENTS = {"sar_filing", "ctr_filing", "recordkeeping", "aml_program", "info_sharing"}
_INTENT_REGIME = {i: "bsa" for i in _BSA_INTENTS} | {r["intent"]: k for k, r in REGIMES.items() if r["intent"]}


def query_regime(query):
    """The single regime the query explicitly names ('sox'/'hipaa'/'fda'/'bsa'), else None."""
    try:
        named = [k for k, r in REGIMES.items() if r["pattern"].search(str(query or ""))]
        return named[0] if len(named) == 1 else None
    except Exception:
        return None


def anchor_intent(regime, label):
    """Intent label to use: the classifier's, unless it belongs to a different regime than the one named."""
    try:
        if regime and _INTENT_REGIME.get(label) != regime and REGIMES[regime]["intent"]:
            return REGIMES[regime]["intent"]
    except Exception:
        pass
    return label


def filter_hits(regime, hits):
    """Evidence from the named regime's CFR title only (all hits when no regime is named)."""
    try:
        if not regime:
            return list(hits)
        prefix = REGIMES[regime]["prefix"]
        return [h for h in hits if str(h.get("source_id", "")).startswith(prefix)]
    except Exception:
        return list(hits)


# Statute section numbers never appear in the CFR text, so "SOX 404" embeds nowhere near the rule that
# implements it (and lands on the 302 certifications instead). Typed table: statute section -> the CFR
# concept to search standalone, plus the mapping handed to the answer model.
STATUTE_ALIASES = (
    (
        "sox",
        re.compile(r"\b404\b"),
        "management's annual report on internal control over financial reporting, assessment of effectiveness, material weakness",
        "SOX Section 404 (management's assessment of internal control over financial reporting) is implemented by "
        "17 CFR 229.308 (Item 308) and 17 CFR 240.13a-15. The CEO/CFO certifications in 17 CFR 240.13a-14 and "
        "240.15d-14 are Section 302, a different requirement: do not describe them as Section 404.",
    ),
    (
        "sox",
        re.compile(r"\b302\b"),
        "certification of disclosure in annual and quarterly reports by the principal executive and principal financial officers",
        "SOX Section 302 (CEO/CFO certification of periodic reports) is implemented by 17 CFR 240.13a-14 and "
        "240.15d-14; management's internal-control report (Section 404) is 17 CFR 229.308 and 240.13a-15.",
    ),
)


def statute_alias(query):
    """(standalone retrieval query, answer note) for a named statute section, else None."""
    try:
        regime = query_regime(query)
        for reg, pat, search, note in STATUTE_ALIASES:
            if regime == reg and pat.search(str(query or "")):
                return search, note
    except Exception:
        pass
    return None


def regime_note(query):
    """Hint for the answer model when the query names one regime ('' otherwise)."""
    regime = query_regime(query)
    if not regime or not REGIMES[regime].get("gap_prone"):
        # Measured (GitHub #40/#41 slice): telling the model to admit gaps made it hedge single-number BSA/HIPAA answers.
        return ""
    r = REGIMES[regime]
    alias = statute_alias(query)
    return (
        f"The question is about {r['label']}; the excerpts are limited to {r['prefix']}. If they do not "
        "actually address the specific point asked, say plainly that this knowledge base does not cover that "
        "point. Do not fill the gap with a rule from a different regime or from memory, and do not name any "
        "section or Part that is not shown in the excerpts." + (f" {alias[1]}" if alias else "")
    )


def not_covered_reply(regime):
    r = REGIMES[regime]
    return (
        f"I couldn't find anything in this assistant's knowledge base for {r['label']} ({r['prefix']}) that "
        "answers this, so I'm not going to answer it from another regime's rules or from memory. "
        "The knowledge base only holds selected sections, so this may simply not be covered. "
        "Please route it to a human compliance officer or check the primary source."
    )
