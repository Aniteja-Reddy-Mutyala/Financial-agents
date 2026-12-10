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

from threshold_facts import CTR_DEADLINE_QUERY, HEALTH_DATA, INCIDENT

REGIMES = {
    "sox": {
        "label": "SOX (Sarbanes-Oxley)",
        "gap_prone": True,  # a few hand-picked sections: questions often fall outside them
        "prefix": "17 CFR",
        "also": ("29 CFR 1980",),  # DOL/OSHA procedures implementing SOX 806 whistleblower protection
        "intent": "sox_internal_controls",
        "pattern": re.compile(r"\bsox\b|sarbanes|\bsection (?:302|404|802|806)\b|\bsox ?(?:302|404|802|806)\b", re.I),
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


def implied_regime(hits, min_score):
    """GitHub #41: the gap-prone regime (SOX) a question belongs to although it never names it.

    The evidence is the typed field: the single best raw-query section is a SOX section (17 CFR / 29 CFR 1980)
    scoring at least `min_score`. Measured offline: top-1 is SOX for 70/70 SOX questions (30 written for this,
    40 templated) and for 0 of 292 non-SOX ones. Only gap-prone regimes qualify (a handful of sections, so the
    other regimes' rules bleed in); BSA/HIPAA/FDA keep their classifier label. Never raises."""
    try:
        top = hits[0]
        for key, r in REGIMES.items():
            if r.get("gap_prone") and float(top["score"]) >= min_score and str(top["source_id"]).startswith((r["prefix"],) + tuple(r.get("also", ()))):
                return key
    except Exception:
        pass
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
        prefixes = (REGIMES[regime]["prefix"],) + tuple(REGIMES[regime].get("also", ()))
        return [h for h in hits if str(h.get("source_id", "")).startswith(prefixes)]
    except Exception:
        return list(hits)


# Statute section numbers never appear in the CFR text, so "SOX 404" embeds nowhere near the rule that
# implements it (and lands on the 302 certifications instead). Typed table: statute section -> the CFR
# concept to search standalone, plus the mapping handed to the answer model.
STATUTE_ALIASES = (
    (
        "sox",
        re.compile(r"\b806\b|whistle-?blow|retaliat", re.I),
        "procedures for handling retaliation complaints under section 806 of the Sarbanes-Oxley Act: employee protection, "
        "prohibited acts, filing a complaint with OSHA within 180 days",
        "SOX Section 806 (whistleblower protection) is implemented by the Department of Labor's procedures in 29 CFR part "
        "1980 (29 CFR 1980.100, .102, .103, .114). Cite only the 29 CFR 1980 sections shown in the excerpts; the statute "
        "itself is 18 U.S.C. 1514A and is not in the knowledge base.",
    ),
    (
        "sox",
        re.compile(r"destroy|destruction|shred|obstruct|conceal|falsif|alter(?:ing|ed|s)? (?:records|documents)", re.I),
        "retention of audit and review records, workpapers, seven years after the accountant concludes the audit or review",
        "Criminal liability for destroying, altering or falsifying records to obstruct an investigation is SOX Section 802, "
        "codified at 18 U.S.C. 1519 and 1520. That statute is not in the knowledge base, so the excerpts do not say what the "
        "penalty is: say so, and give no penalty. 29 CFR part 1980 is about retaliation against employees who report "
        "fraud, not about destroying records: do not cite it for this. The only related excerpt is the SEC's auditor "
        "record-retention rule, 17 CFR 210.2-06.",
    ),
    (
        "sox",
        re.compile(r"\b802\b|work-?papers?|retention|retain", re.I),
        "retention of audit and review records, workpapers, seven years after the accountant concludes the audit or review",
        "SOX Section 802 is codified in the criminal code (18 U.S.C. 1519 and 1520), which is not in the knowledge base. The "
        "only retention rule in the excerpts is the SEC's auditor record-retention rule, 17 CFR 210.2-06 (audit and review "
        "records, workpapers); it binds the independent accountant (auditor), not the public company. If the question asks how "
        "long a company must keep its own accounting records, emails or other business records, the excerpts do not "
        "address that: say so plainly and do not apply the auditor's period to the company. Do not describe criminal "
        "penalties or any other period that is not shown in the excerpts.",
    ),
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


def statute_alias(query, regime=None):
    """(standalone retrieval query, answer note) for a named statute section, else None.
    `regime` = the regime already decided for this question (named or implied); default: the one the query names."""
    try:
        regime = regime or query_regime(query)
        for reg, pat, search, note in STATUTE_ALIASES:
            if regime == reg and pat.search(str(query or "")):
                return search, note
    except Exception:
        pass
    return None


def regime_note(query, regime=None):
    """Hint for the answer model when the query names (or, via `regime`, retrieval implied) one regime ('' otherwise)."""
    regime = regime or query_regime(query)
    if not regime or not REGIMES[regime].get("gap_prone"):
        # Measured (GitHub #40/#41 slice): telling the model to admit gaps made it hedge single-number BSA/HIPAA answers.
        return ""
    r = REGIMES[regime]
    alias = statute_alias(query, regime)
    return (
        f"The question is about {r['label']}; the excerpts are limited to {' and '.join((r['prefix'],) + tuple(r.get('also', ())))}. If they do not "
        "actually address the specific point asked, say plainly that this knowledge base does not cover that "
        "point. Do not fill the gap with a rule from a different regime or from memory, and do not name any "
        "section or Part that is not shown in the excerpts." + (f" {alias[1]}" if alias else "")
    )


# A question can span two regimes without naming either ("a 700-record breach plus $12,000 cash deposits",
# GitHub #53). One search then fills every slot from the louder regime (HIPAA hits, no CTR), and the model
# applies one regime's numbers to the other's facts. Content cues find the regimes; each gets its own
# standalone search, restricted to its CFR title. Looser than `pattern` above on purpose: it only decides
# whether to split the search, never filters or overrides anything.
_CONTENT_CUES = {
    "hipaa": re.compile(r"\bhipaa\b|\bephi\b|\bphi\b|protected health|health information|\bpatients?\b|medical records?|\bbreach", re.I),
    "bsa": re.compile(
        r"\bbsa\b|\baml\b|\bsars?\b|\bctrs?\b|fincen|suspicious|laundering|currency|\bcash\b|deposits?\b|structuring|wire transfers?", re.I
    ),
    "fda": re.compile(r"\bfda\b|part 11\b|21 cfr|electronic signatures?", re.I),
    "sox": re.compile(r"\bsox\b|sarbanes|internal control over financial|\bsection (?:302|404)\b", re.I),
}
_MIXED_ORDER = ("hipaa", "bsa", "fda", "sox")


def mixed_regimes(query):
    """The regimes (2 or more) a query is about, by content cues; [] for a single-regime or no-regime query."""
    try:
        found = [k for k in _MIXED_ORDER if _CONTENT_CUES[k].search(str(query or "")) or (k == "hipaa" and breach_cue(query))]
        return found if len(found) >= 2 else []
    except Exception:
        return []


def names_a_regime(query):
    """True when the query names, or by content cue is about, any of the four covered regimes."""
    try:
        q = str(query or "")
        return any(r["pattern"].search(q) for r in REGIMES.values()) or any(c.search(q) for c in _CONTENT_CUES.values()) or breach_cue(q)
    except Exception:
        return True  # fail open: answer normally


def breach_cue(query):
    """True when the query describes a privacy incident involving health data (so breach notification applies)."""
    try:
        q = str(query or "")
        return bool(re.search(INCIDENT, q, re.I) and re.search(HEALTH_DATA, q, re.I))
    except Exception:
        return False


_BREACH_NOTICE_SECTIONS = ("45 CFR 164.404", "45 CFR 164.406", "45 CFR 164.408", "45 CFR 164.410")


def legal_breach_only(query):
    """True when "breach" appears only in the legal sense (breach of contract / of the BAA / of duty) and nothing
    describes a privacy incident, so the breach-notification sections are not about this question."""
    try:
        q = str(query or "")
        return bool(re.search(r"\bbreach(?:es|ed)?\b", q, re.I) and not re.search(INCIDENT, q, re.I))
    except Exception:
        return False


def drop_breach_notice_hits(query, hits):
    """Remove 164.404/.406/.408/.410 hits for a legal-sense-breach question (they matched on the word alone)."""
    try:
        if not legal_breach_only(query):
            return hits
        return [h for h in hits if str(h.get("source_id")) not in _BREACH_NOTICE_SECTIONS]
    except Exception:
        return hits


BREACH_Q = "breach of unsecured protected health information: notification to individuals, to the Secretary (HHS) and to the media"
_CTR_Q = "currency transaction report for a transaction in currency of more than $10,000, filed within 15 days"
_SAR_Q = "suspicious activity report filing requirement and deadline for a bank"
_CASH_RE = re.compile(r"currency|\bcash\b|deposits?\b|\bctrs?\b", re.I)
_SAR_RE = re.compile(r"\bsars?\b|suspicious|structuring|wire", re.I)


def mixed_sub_queries(query):
    """[(standalone search text, CFR prefix, slots)] for a multi-regime query ([] when it is not one)."""
    try:
        q, out = str(query or ""), []
        for regime in mixed_regimes(q):
            prefix = REGIMES[regime]["prefix"]
            if regime == "hipaa" and breach_cue(q):
                out.append((BREACH_Q, prefix, 3))
            elif regime == "bsa" and (_CASH_RE.search(q) or _SAR_RE.search(q)):
                if _CASH_RE.search(q):
                    out.append((_CTR_Q, prefix, 2 if not _SAR_RE.search(q) else 1))
                    out.append((CTR_DEADLINE_QUERY, prefix, 2 if not _SAR_RE.search(q) else 1))  # 1010.306 states the 15 days
                if _SAR_RE.search(q):
                    out.append((_SAR_Q, prefix, 2))
            else:
                out.append((q, prefix, 3))
        return out
    except Exception:
        return []


def mixed_note(query):
    """Hint for the answer model when the query spans several regimes ('' otherwise)."""
    regimes = mixed_regimes(query)
    if not regimes:
        return ""
    labels = " and ".join(REGIMES[r]["label"] for r in regimes)
    return (
        f"The question spans {labels}. Answer each part separately under its own regime, using only that regime's "
        "excerpts: a count of records or patients is not a dollar amount, and a dollar amount is not a count of "
        "individuals. Do not cite one regime's section for another regime's rule."
    )


def not_covered_reply(regime):
    r = REGIMES[regime]
    return (
        f"I couldn't find anything in this assistant's knowledge base for {r['label']} ({r['prefix']}) that "
        "answers this, so I'm not going to answer it from another regime's rules or from memory. "
        "The knowledge base only holds selected sections, so this may simply not be covered. "
        "Please route it to a human compliance officer or check the primary source."
    )
