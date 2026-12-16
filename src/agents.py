"""Multi-agent compliance pipeline built on LangGraph.

Mirrors the Orchestrator / Planner / Verifier / Summarizer agent roles and
the LangGraph-based multi-agent orchestration described in the original
Northern Trust project, at a scale that runs locally against a small
regulatory knowledge base and a cheap Amazon Bedrock model.

Graph shape:

    classify_intent -> plan -> retrieve -> verify --[grounded]--> summarize -> END
                                                  \\--[not grounded]--> escalate -> END

The conditional edge out of `verify` is the "error recovery" behavior from
the resume: when retrieval doesn't clear the confidence bar, the graph
routes to `escalate` instead of letting an LLM guess — but `escalate` is
not a static message: it calls the LLM too, just never with any retrieved
evidence (see escalate_node), so it can be genuinely conversational for a
greeting or an honest "I don't have grounded evidence for that" for a real
but uncovered compliance question, without ever being able to hallucinate
a citation (there's structurally nothing for it to cite from).
"""
import os
import re
from types import SimpleNamespace
from typing import List, Optional, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import default_llm as _default_llm
from answer_hints import answer_hints as _answer_hints
from answer_hints import out_of_scope_labels as _out_of_scope_labels
from threshold_facts import (hipaa_access_timing_query, MULTI_TXN_PAD, MULTI_TXN_QUERY, bsa_extra_query, contradiction_notes, fix_hhs_immediately,
                             fix_misattributed_deadlines, hipaa_retention_query, missing_deadline_notes, multi_amounts, strip_contradicted_sentences,
                             structuring_cue)
from agent_common import get_langfuse_handler as _get_langfuse_handler
from agent_common import log_step as _log
from agent_common import traced_invocation as _traced_invocation
from bedrock_embeddings import BedrockEmbeddingUnavailable
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from claim_guards import ASKS_DURATION, strip_unretrieved_citations, unsupported_durations
from classifier import IntentClassifier
from regime_scope import BREACH_Q, REGIMES, anchor_intent, breach_cue, drop_breach_notice_hits, filter_hits, implied_regime, mixed_regimes, mixed_sub_queries, names_a_regime, not_covered_reply, query_regime, statute_alias
from groq_llm import GroqSummarizer, GroqUnavailable
from openai_llm import OpenAISummarizer, OpenAIUnavailable
from anthropic_llm import AnthropicSummarizer, AnthropicUnavailable
from retriever import Retriever
from structuring_guard import ensure_structuring_warning, forced_hits, structuring_intent
from structuring_intent import check_structuring

Summarizer = Union[BedrockSummarizer, GroqSummarizer, OpenAISummarizer, AnthropicSummarizer]
SummarizerUnavailable = (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable)

# _default_llm and _log are re-exported from agent_common.py (shared
# across every agent in this repo — see that module's docstring and
# CLAUDE.md's "Target end product") under their original names here so
# nothing importing from `agents` has to change.

# Intents broad enough to cover several distinct sub-topics under one
# fixed description — padding the retrieval query with that description
# skews retrieval toward whichever sub-topic the description's wording
# happens to lexically/semantically favor, regardless of what the user
# actually asked. Measured (GitHub issue #1): fda_e_records's description
# ("FDA electronic records and electronic signature requirements") kept
# pulling in signature-focused sections even for a direct "audit trail"
# question, so 21 CFR 11.10 (the section that actually covers audit
# trails) never made the top 5 — the LLM then answered confidently from
# the wrong evidence. hipaa_privacy_security (102 sections) has the same
# shape of problem, likely worse. See planner_node.
NO_PAD_INTENTS = {"fda_e_records", "hipaa_privacy_security"}

# Soft retrieval bias per classified intent (see retriever.Retriever.search):
# source_id prefixes whose sections get a small ranking boost. Without it,
# FDA queries mostly retrieved 31/45 CFR sections because 21 CFR Part 11 is
# only 10 of the 215 sections. Soft, so a misclassified intent can't hide a
# clearly better match, and scores/MIN_SCORE are unaffected.
INTENT_DOMAIN_PREFIXES = {
    "sar_filing": ("31 CFR",),
    "ctr_filing": ("31 CFR",),
    "recordkeeping": ("31 CFR",),
    "aml_program": ("31 CFR",),
    "info_sharing": ("31 CFR",),
    "fda_e_records": ("21 CFR 11.",),
    "hipaa_privacy_security": ("45 CFR",),
    "sox_internal_controls": ("17 CFR", "29 CFR 1980"),
}
# 1010.330/.331 apply to non-bank trades/businesses and court clerks (Form
# 8300), not banks, but outrank the bank CTR/SAR sections on "cash over
# $10,000" wording. Demoted for BSA bank intents unless the query is
# plainly about that non-bank scenario.
NONBANK_SECTIONS = ("31 CFR 1010.330", "31 CFR 1010.331")
NONBANK_QUERY_RE = re.compile(r"trade or business|8300|bail|clerk|non-?bank|nonfinancial", re.I)
BANK_BSA_INTENTS = {"sar_filing", "ctr_filing", "recordkeeping", "aml_program", "info_sharing"}

# Tuned for dense Bedrock Titan-embedding cosine similarity, NOT the old
# TF-IDF cosine scale (was 0.08). Measured against the real built index:
# genuinely relevant queries scored 0.37-0.70 top-hit; genuinely off-topic
# queries ("what's the best pizza topping in Chicago", "capital of
# France", etc.) scored 0.13-0.16 — dense embeddings have a much higher
# noise floor than TF-IDF, where near-zero meant near-zero. 0.25 sits with
# real margin on both sides of that measured gap. If you change
# retriever.py's similarity metric again, re-measure and recalibrate this
# the same way — see bedrock-rag-retrieval skill.
MIN_SCORE = 0.25


class ComplianceState(TypedDict, total=False):
    query: str
    intent: dict
    regime: Optional[str]
    regime_dropped: int
    fact_kind: str  # the Planner's validated retention/deadline/threshold schema field (single source of truth when present)
    bsa_topic: str  # the Planner's validated "sar_filing"/"info_sharing" tag (GitHub #25); may override the classifier
    needs_context: str  # the Planner's validated "no": the message is self-contained, skip the clarify check (GitHub #14)
    earlier_note: str  # GitHub #124: orchestrator-built note carrying the previous turn's figures into a follow-up
    asked: str  # the user's own question when `query` is an orchestrator-resolved rewrite of it (single-subtask plans only)
    structuring_flag: bool  # the model-based intent check said YES (src/structuring_intent.py); regex guard is separate
    plan: dict
    evidence: list
    verification: dict
    answer: str
    trace: List[str]


def _unique_evidence(state: ComplianceState):
    citations = state["verification"]["citations"]
    seen = set()
    out = []
    for hit in state["evidence"]:
        if hit["source_id"] not in citations or hit["source_id"] in seen:
            continue
        seen.add(hit["source_id"])
        out.append(hit)
    return out


# --- Node functions -------------------------------------------------------


# A bare thank-you / acknowledgement / goodbye. Deterministic (no retrieval, no LLM): it is
# neither an error nor a compliance question (GitHub #35). Whole message only, so "thanks, but
# what about CTRs?" still goes through the pipeline.
ACK_RE = re.compile(
    r"^\W*(?:(?:ok(?:ay)?|great|cool|perfect|awesome|nice|got it|understood|makes sense|fair enough|sounds good|alright|right)\W+)*"
    r"(?:(?:thanks?|thank you|thx|ty|cheers|much appreciated|appreciate it|bye|goodbye|see you|that helps|that('s| is) (helpful|great|all))"
    r"(?:\W+(?:so|a lot|very|much|you|that|this|it|for (?:the )?(?:help|that|everything)|helps|helpful|great|all|again|appreciate it|appreciated|more))*"
    r"|ok(?:ay)?|got it|understood|makes sense|sounds good|alright)\W*$",
    re.I,
)
ACK_REPLY = "You're welcome! Ask me anytime about BSA/AML, FDA Part 11, HIPAA or SOX requirements."

# Frameworks/topics outside the 4-domain knowledge base. Mentioned -> a deterministic scope
# notice is prepended to the answer, so out-of-corpus claims are never presented as grounded.
OFFTOPIC_RE = re.compile(r"\b(recipes?|lasagna|cook(?:ing)?|poems?|jokes?|weather|horoscope|movie recommendations?)\b", re.I)


def scope_notice(query: str) -> str:
    labels = _out_of_scope_labels(query)
    if OFFTOPIC_RE.search(query):
        labels = labels + ["the non-compliance part of your request"]
    if not labels:
        return ""
    return (
        f"Note: not covered by this assistant's knowledge base (BSA/AML, FDA Part 11, HIPAA, SOX): {'; '.join(labels)}. "
        "It is not answered here; nothing below should be read as covering it."
    )


# GitHub #30: the agent only ever sees the single latest message, so an answer must never claim the user
# said or supplied something they did not ("the passages you provided", "the other records you
# mentioned"). Code guarantee on top of the prompt instruction: neutralise those phrases unless the
# user's own query contains the same kind of claim.
_CLAIM_VERB = r"(?:mentioned|said|stated|noted|described|brought up|referred to|asked about|talked about|told me)"
_CLAIM_TAIL = r"(?: earlier| before| above| previously)?"
_PROVIDED_RE = re.compile(
    r"\b(?:the )?(?:passages?|excerpts?|texts?|documents?|materials?|sections?|information|records?|context)"
    r"(?: that| which)? you(?:'ve| have)? (?:provided|gave|given|shared|supplied|sent|attached|pasted)\b",
    re.I,
)
_AS_YOU_RE = re.compile(rf"\bas you(?:'ve| have)? {_CLAIM_VERB}{_CLAIM_TAIL},?\s*", re.I)
_OTHER_RE = re.compile(rf"\bthe other ((?:\w+ ){{0,2}}?\w+) (?:that |which |what )?you(?:'ve| have)? {_CLAIM_VERB}{_CLAIM_TAIL}", re.I)
_YOU_MENTIONED_RE = re.compile(rf",? (?:that |which |what )?you(?:'ve| have)? {_CLAIM_VERB}{_CLAIM_TAIL}", re.I)
_QUERY_CLAIM_RE = re.compile(r"\b(?:mentioned|provided|earlier|above|previous(?:ly)?|attached|pasted|i said|i told)\b", re.I)


def strip_invented_context(query: str, answer: str) -> str:
    """Remove "you mentioned"/"you provided"-style claims the query does not support. Never raises."""
    try:
        if not answer or _QUERY_CLAIM_RE.search(query or ""):
            return answer
        out = _PROVIDED_RE.sub("the retrieved regulatory excerpts", answer)
        out = _AS_YOU_RE.sub("", out)
        out = _OTHER_RE.sub(r"other \1", out)
        return _YOU_MENTIONED_RE.sub("", out)
    except Exception:
        return answer


# GitHub #30: a short pronoun-only follow-up ("how long do we need to keep them") has no domain signal;
# retrieval would default to whatever the class prior favours (BSA). Ask instead of guessing.
_PRONOUN_RE = re.compile(r"\b(?:them|those|these|it|that one|the same|that|this|they|their)\b", re.I)
_DOMAIN_WORD_RE = re.compile(
    r"\b(?:sars?|ctrs?|bsa|aml|hipaa|phi|fda|sox|sarbanes|bank|banks|patient|patients|cash|currency|transactions?|deposits?|"
    r"audits?|auditors?|accountants?|work-?papers?|signatures?|electronic|records?|reports?|reporting|filing|filings|files?|disclos\w*|privacy|security|"
    r"controls?|regulations?|cfr|laundering|suspicious|fincen|part 11|compliance|gdpr|ccpa)\b|\d",
    re.I,
)
CLARIFY_REPLY = (
    "I only see your latest message, so I'm not sure what \"{what}\" refers to. Which regulation or topic do you "
    "mean (BSA/AML, FDA Part 11, HIPAA or SOX), and which records or requirement? Please restate it in one sentence."
)


def is_context_free_followup(query: str) -> bool:
    q = (query or "").strip()
    return bool(q) and len(q.split()) <= 12 and bool(_PRONOUN_RE.search(q)) and not _DOMAIN_WORD_RE.search(q)


ACCESS_LOG_RE = re.compile(
    r"(?:\blog\b|\blogs\b|logging|audit (?:trail|log)s?|access (?:log|record|history)s?|track(?:ing)?|who (?:accessed|viewed|opened|looked))"
    r".{0,80}(?:patient|phi|ephi|health (?:record|information)|medical record)"
    r"|(?:patient|phi|ephi|health (?:record|information)|medical record).{0,80}(?:access (?:log|history)s?|audit (?:trail|log)s?|who (?:accessed|viewed|opened|looked))",
    re.I,
)
ACCESS_LOG_QUERY = "audit controls: hardware, software and procedural mechanisms that record and examine activity in information systems that contain or use electronic protected health information"


# GitHub #14: "how must a hospital protect electronic patient records" embeds nearest 164.530 (Privacy Rule safeguards),
# 164.105 or 164.306, not the three Security Rule standards (164.308/.310/.312): the KB text never says "ePHI", and
# the Security Rule is split across five sections. A question that is about PROTECTING health data held ELECTRONICALLY
# (all three kinds of word present, none of the privacy-rule words) also searches the Security Rule's own wording.
_SEC_PROTECT_RE = re.compile(r"safeguard|protect|secur(?:e|es|ed|ing|ity)\b|\bguard|\bcontrols?\b|confidentiality, integrity", re.I)
_SEC_ELECTRONIC_RE = re.compile(r"\bephi\b|electronic|\bcomputers?\b|digital|online|\bcloud\b|\behr\b|database|\bservers?\b|network|stored electronically", re.I)
_SEC_HEALTH_RE = re.compile(r"\bephi\b|\bphi\b|patient|health|medical|hipaa", re.I)
_SEC_PRIVACY_RE = re.compile(r"breach|notif|disclos|subpoena|authoriz|consent|retention|retain|how long|right to|request", re.I)
# One search per Security Rule standard family; each contributes its single best section (164.308 / .310 / .312).
SECURITY_RULE_QUERIES = (
    "administrative safeguards for electronic protected health information: security management process, risk analysis, workforce security, contingency plan",
    "physical safeguards for electronic protected health information: facility access controls, workstation use and security, device and media controls",
    "technical safeguards for electronic protected health information: access control, audit controls, integrity, person or entity authentication, transmission security",
)


def security_rule_cue(query: str) -> bool:
    q = query or ""
    return bool(
        _SEC_PROTECT_RE.search(q) and _SEC_ELECTRONIC_RE.search(q) and _SEC_HEALTH_RE.search(q)
        and not _SEC_PRIVACY_RE.search(q)
    )


# GitHub #15: 45 CFR 164.512 is ~100 chunks; a question about answering a subpoena / court order / discovery request
# for health records embeds nearest 164.520 (notice of privacy practices) or 160.520/160.314 (HHS enforcement hearings
# and subpoenas), so 164.512 -- the section that states the conditions -- never reaches the answer. A question that
# names LEGAL PROCESS and PATIENT DATA also searches 164.512(e)'s own wording.
_LEGAL_PROCESS_RE = re.compile(
    r"subpoena|discovery request|court[- ]order|ordered us|judge|lawsuit|litigant|litigation|judicial|grand jury"
    r"|legal process|administrative (?:demand|request|proceeding)|opposing counsel|plaintiff|\battorney",
    re.I,
)
_LEGAL_HEALTH_RE = re.compile(r"\bphi\b|\bephi\b|patient|health|medical|treatment|therapy|hipaa|\bchart\b|\bmember", re.I)
LEGAL_PROCESS_QUERY = (
    "disclosures for judicial and administrative proceedings: protected health information in response to a court "
    "order, subpoena, discovery request or other lawful process, satisfactory assurance of notice to the individual "
    "or a qualified protective order"
)


def legal_process_cue(query: str) -> bool:
    q = query or ""
    return bool(_LEGAL_PROCESS_RE.search(q) and _LEGAL_HEALTH_RE.search(q))


# A mis-tag guard (can only turn the schema field OFF): bank/customer/financial wording with no health word.
_SEC_BANK_RE = re.compile(r"\bbank|banking|\bcustomers?\b|financial|\bfinra\b|\bsec filings?\b|\bcash\b|\bsars?\b|\bctrs?\b", re.I)


def security_rule_kind(state) -> bool:
    """GitHub #14: the Planner's validated `fact_kind` is "security_rule" (evidence quote already checked against the
    user's words by the orchestrator) and the query names no other regime. Overrides a wrong classifier label (an
    "electronic claims data ... ransomware" question comes out as FDA e-records). Never raises."""
    try:
        q = state.get("query", "")
        if _SEC_BANK_RE.search(q) and not _SEC_HEALTH_RE.search(q):
            return False  # a bank/customer/financial question with no health word is never the HIPAA Security Rule
        return state.get("fact_kind") == "security_rule" and query_regime(q) in (None, "hipaa") and not mixed_regimes(q)
    except Exception:
        return False


# GitHub #15 mis-tag guard (can only turn the schema field OFF): bank/AML/audit/FDA wording with no health word.
_LEGAL_NONHEALTH_RE = re.compile(_SEC_BANK_RE.pattern + r"|\bfincen\b|\baml\b|bank secrecy|broker|\bauditors?\b|\bsox\b|\bfda\b|batch records?", re.I)


def _hipaa_fact_kind(state, kind) -> bool:
    try:
        q = state.get("query", "")
        if _LEGAL_NONHEALTH_RE.search(q) and not _LEGAL_HEALTH_RE.search(q):
            return False
        return state.get("fact_kind") == kind and query_regime(q) in (None, "hipaa") and not mixed_regimes(q)
    except Exception:
        return False


def legal_process_kind(state) -> bool:
    """GitHub #15: the Planner's validated `fact_kind` is "legal_process" (evidence quote already checked against the
    user's words by the orchestrator), the query names no other regime and is not mixed, and it is not bank/AML/audit
    wording without a health word. Overrides a wrong classifier label ("a discovery request for a member's claims
    history" comes out as a SAR question). Never raises."""
    return _hipaa_fact_kind(state, "legal_process")


# GitHub #113: a police / sheriff / FBI request for patient data (45 CFR 164.512(f)) is not legal process and often says
# only "our records" (the classifier then says BSA recordkeeping and the question is padded with BSA wording) or "the
# police" (BSA information sharing). The Planner's validated `law_enforcement` kind anchors the question to HIPAA, the
# same override `legal_process` gets, and adds NO extra search: a standalone 164.512(f)-worded search was tried and
# dropped (its 0.8+ self-similarity wins the per-section merge and its wording picks the wrong evidence paragraphs).
def law_enforcement_kind(state) -> bool:
    """GitHub #113: the Planner's validated `fact_kind` is "law_enforcement" (same checks as legal_process_kind)."""
    return _hipaa_fact_kind(state, "law_enforcement")


# GitHub #25: which classifier labels the Planner's validated bsa_topic may replace. The small classifier swaps
# sar_filing/info_sharing on filing-mechanics questions that never say "SAR" and also pulls some to ctr/recordkeeping/
# aml_program; a plan tagged by the Planner with an evidence quote is the better judge of those two topics.
BSA_TOPIC_OVERRIDABLE = BANK_BSA_INTENTS


def bsa_topic_intent(label: str, topic, regime=None) -> str:
    """The intent label after the Planner's validated `bsa_topic` ("sar_filing"/"info_sharing", evidence quote already
    checked against the user's words): the topic replaces the classifier's label only when that label is another bank
    BSA intent and the query names no OTHER regulation's regime (SOX/HIPAA/FDA; naming BSA/AML/SAR/FinCEN is fine, it
    is the topic's own regime). Anything else keeps `label`. Never raises."""
    try:
        if topic in ("sar_filing", "info_sharing") and regime in (None, "bsa") and label in BSA_TOPIC_OVERRIDABLE:
            return topic
    except Exception:
        pass
    return label


def classify_intent_node(state: ComplianceState, *, intent_clf: IntentClassifier) -> dict:
    intent = intent_clf.predict(state["query"])
    trace = _log(state, "Orchestrator", f"classified intent -> {intent['intent']}")
    # GitHub #41: a query that names exactly one regime ("... under SOX") must not be padded/boosted
    # toward another regime's sections because the small classifier guessed a different one.
    regime = None if mixed_regimes(state["query"]) else query_regime(state["query"])  # a two-regime question is split, not anchored (#53)
    if security_rule_kind(state):
        regime = "hipaa"  # GitHub #14: the Planner's validated schema field says this is the HIPAA Security Rule
    elif legal_process_kind(state) or law_enforcement_kind(state):
        regime = "hipaa"  # GitHub #15 / #113: ... or a disclosure in response to legal process (45 CFR 164.512(e))
    topic_label = bsa_topic_intent(intent["intent"], state.get("bsa_topic"), regime)
    if topic_label != intent["intent"]:
        trace = _log({"trace": trace}, "Orchestrator", f"planner bsa_topic={topic_label}; intent {intent['intent']} -> {topic_label}")
        intent = {**intent, "intent": topic_label, "description": IntentClassifier.describe(topic_label), "has_signal": True}
    label = anchor_intent(regime, intent["intent"])
    if label != intent["intent"]:
        trace = _log({"trace": trace}, "Orchestrator", f"query names {REGIMES[regime]['label']}; intent {intent['intent']} -> {label}")
        intent = {**intent, "intent": label, "description": IntentClassifier.describe(label), "has_signal": True}
    return {"intent": intent, "regime": regime, "trace": trace}


def planner_node(state: ComplianceState) -> dict:
    intent = state["intent"]["intent"]
    top_k = 4 if intent == "aml_program" else 3
    if intent in NO_PAD_INTENTS:
        # This intent's one fixed description can't represent all of its
        # sub-topics well (see NO_PAD_INTENTS above) — pad with nothing
        # and let the raw query alone drive retrieval, same as the
        # has_signal=False path below.
        query = state["query"]
    elif state["intent"]["has_signal"]:
        query = f"{state['query']} {state['intent']['description']}"
    else:
        # The classifier shared zero training vocabulary with this query —
        # its intent guess is statistical noise (pure class-prior
        # intercepts), not a real classification. Padding the retrieval
        # query with a noise-driven description would inflate the score
        # for whatever domain the model happened to guess, regardless of
        # the query's actual topic — this was the real, measured mechanism
        # behind the "known rough edge" in edit-compliance-graph. Search
        # the user's own words only instead; dense embeddings are often
        # enough to ground a genuinely on-topic query without any padding
        # crutch (measured: 5 of 6 deliberately vague-but-legitimate test
        # queries already cleared MIN_SCORE on the raw query alone).
        query = state["query"]
    extra, pillars = "", ()
    if multi_amounts(state["query"]):
        # The intent description alone retrieves only the SAR/CTR rule: pad the query with the
        # aggregation rule and search the structuring rule standalone, with two more slots.
        query, extra, top_k = f"{query} {MULTI_TXN_PAD}", MULTI_TXN_QUERY, top_k + 2
    elif structuring_cue(state["query"]) or structuring_intent(state["query"]) or state.get("structuring_flag"):
        # A vague "splits it up to dodge that, is it illegal?" embeds nowhere near 1010.314 (GitHub #36):
        # search the structuring rule standalone too, with two more slots. No padding of the main query.
        extra, top_k = MULTI_TXN_QUERY, top_k + 2
    elif statute_alias(state["query"]):
        # GitHub #41: "SOX section 404" embeds nowhere near 17 CFR 229.308/240.13a-15 (statute numbers are not in the
        # CFR text): search the implementing rule's own wording standalone too, with two more slots.
        extra, top_k = statute_alias(state["query"])[0], top_k + 2
    elif ACCESS_LOG_RE.search(state["query"]):
        # GitHub #14: "a log of who accessed patient records" embeds nearest the privacy-rule access sections,
        # not 164.312(b) audit controls: search that standalone too, with two more slots.
        extra, top_k = ACCESS_LOG_QUERY, top_k + 2
    elif (intent == "hipaa_privacy_security" or state.get("regime") == "hipaa") and (security_rule_cue(state["query"]) or security_rule_kind(state)) and not mixed_regimes(state["query"]):
        # GitHub #14: protecting ELECTRONIC health data embeds nearest the Privacy Rule's safeguards (164.530) and
        # the Security Rule's scope/definition sections, not 164.308/.310/.312: search the Security Rule's wording too.
        pillars, top_k = SECURITY_RULE_QUERIES, top_k + 2

    elif law_enforcement_kind(state):
        pass  # GitHub #113: the validated kind already anchored the question to HIPAA (classify_intent_node); no extra search
    elif (intent == "hipaa_privacy_security" or state.get("regime") == "hipaa") and (legal_process_cue(state["query"]) or legal_process_kind(state)) and not mixed_regimes(state["query"]):
        # GitHub #15: a subpoena / court order / discovery request for patient records embeds nearest 164.520 and
        # 160.520/.314, not 164.512(e): search that rule's own wording standalone too.
        extra, top_k = LEGAL_PROCESS_QUERY, top_k + 2
    elif hipaa_retention_query(state["query"], state.get("asked"), state.get("fact_kind")) and not mixed_regimes(state["query"]):
        # GitHub #61: "how long do we keep the breach records" embeds nearest the breach-notification sections (and
        # the breach search below would crowd out the retention rule): search the HIPAA retention rule standalone.
        extra, top_k = hipaa_retention_query(state["query"], state.get("asked"), state.get("fact_kind")), top_k + 2
    elif hipaa_access_timing_query(state["query"], state.get("asked"), state.get("fact_kind")) and not mixed_regimes(state["query"]):
        # GitHub #125: "how long do they have to give it to us and can they charge" about a patient's copy of their
        # records: the 164.524 chunk that best matches is the fee paragraph, not (b)(2)'s 30 days; search the timing rule.
        extra, top_k = hipaa_access_timing_query(state["query"], state.get("asked"), state.get("fact_kind")), top_k + 2
    elif breach_cue(state["query"]) and not mixed_regimes(state["query"]):
        # GitHub #53: "who do we have to tell about 900 patients' records?" embeds nearest 164.404/.410/.406 and
        # misses 164.408 (the HHS notice): search the breach-notification rules standalone too.
        extra = BREACH_Q
    elif intent in BANK_BSA_INTENTS and bsa_extra_query(state["query"], state.get("asked"), state.get("fact_kind")):
        # GitHub #53: "how long to file a currency transaction report" / "how long keep funds-transfer records" embed
        # nowhere near the text that states the period (1010.306(a)(1), 1010.430(d)): search it standalone too.
        extra, top_k = bsa_extra_query(state["query"], state.get("asked"), state.get("fact_kind")), top_k + 2
    prefer, demote = (), ()
    if state["intent"]["has_signal"]:
        prefer = INTENT_DOMAIN_PREFIXES.get(intent, ())
        if intent in BANK_BSA_INTENTS and not NONBANK_QUERY_RE.search(state["query"]):
            demote = NONBANK_SECTIONS
    sub_queries = mixed_sub_queries(state["query"])
    if sub_queries and (multi_amounts(state["query"]) or structuring_cue(state["query"]) or structuring_intent(state["query"]) or state.get("structuring_flag")):
        sub_queries.append((MULTI_TXN_QUERY, "31 CFR", 2))  # repeated just-under-threshold cash in a multi-regime question (#53)
    plan = {"retrieval_query": query, "top_k": top_k, "prefer": prefer, "demote": demote, "extra_query": extra,
            "pillar_queries": pillars, "sub_queries": sub_queries}
    trace = _log(
        state,
        "Planner",
        f"retrieval_query='{query}', top_k={top_k}, "
        f"has_signal={state['intent']['has_signal']}",
    )
    return {"plan": plan, "trace": trace}


def retriever_node(state: ComplianceState, *, retriever: Retriever) -> dict:
    out = _retrieve(state, retriever=retriever)
    # GitHub #62: a just-under-$10k + avoid-the-report question always carries 31 CFR 1010.314 / 1010.311,
    # straight from the KB (works even when the embedder is down).
    extra = forced_hits(state["query"], [h["source_id"] for h in out.get("evidence", [])], force=bool(state.get("structuring_flag")))
    if extra:
        out = {**out, "evidence": list(out.get("evidence", [])) + extra,
               "trace": _log({"trace": out["trace"]}, "Retriever", f"structuring guard: added {[h['source_id'] for h in extra]}")}
    return out


def _retrieve(state: ComplianceState, *, retriever: Retriever) -> dict:
    top_k = state["plan"]["top_k"]
    retrieval_query = state["plan"]["retrieval_query"]
    bias = {"prefer": state["plan"].get("prefer", ()), "demote": state["plan"].get("demote", ())}
    regime = state.get("regime")
    sub_queries = state["plan"].get("sub_queries") or []
    if sub_queries:
        # GitHub #53: a question spanning two regimes gets one search per regime, each restricted to its CFR title.
        try:
            hits, seen = [], set()
            for text, prefix, slots in sub_queries:
                demote = NONBANK_SECTIONS if prefix == "31 CFR" and not NONBANK_QUERY_RE.search(state["query"]) else ()
                kept = [h for h in retriever.search(text, top_k=slots * 3, prefer=(prefix,), demote=demote)
                        if h["source_id"].startswith(prefix) and h["source_id"] not in seen]
                for hit in kept[:slots]:
                    seen.add(hit["source_id"])
                    hits.append(hit)
        except BedrockEmbeddingUnavailable as exc:
            trace = _log(state, "Retriever", f"embedding unavailable, no evidence retrieved: {exc}")
            return {"evidence": [], "trace": trace}
        trace = _log(state, "Retriever", f"multi-regime query: {len(hits)} sections from {len({p for _, p, _ in sub_queries})} regimes")
        return {"evidence": hits, "regime_dropped": 0, "trace": trace}
    if regime:
        top_k *= 2  # the filter below drops other regimes' hits; keep the final cut at the planned size
    try:
        raw_hits = retriever.search(state["query"], top_k=top_k, **bias)
        implied = None if regime or mixed_regimes(state["query"]) else implied_regime(raw_hits, MIN_SCORE)
        if implied:
            # GitHub #41: no regime named, but the best raw match is a SOX section: treat it as a SOX question (anchor
            # the label, drop other regimes' sections, honest not-covered note) instead of padding it with whatever
            # BSA label the small classifier guessed.
            label = anchor_intent(implied, state["intent"]["intent"])
            plan = {**state["plan"], "retrieval_query": f"{state['query']} {IntentClassifier.describe(label)}", "prefer": tuple(REGIMES[implied].get("also", ())) + (REGIMES[implied]["prefix"],), "demote": (),
                    "extra_query": (statute_alias(state["query"], implied) or ("",))[0], "top_k": top_k}
            out = _retrieve({**state, "regime": implied, "plan": plan}, retriever=retriever)
            out["regime"] = implied
            out["intent"] = {**state["intent"], "intent": label, "description": IntentClassifier.describe(label), "has_signal": True}
            out["trace"] = _log({"trace": out["trace"]}, "Retriever", f"best match is a {REGIMES[implied]['label']} section; treated as a {REGIMES[implied]['label']} question")
            return out
        extra = state["plan"].get("extra_query")
        extra_hits = retriever.search(extra, top_k=top_k, **bias) if extra else []
        for pq in state["plan"].get("pillar_queries") or ():  # GitHub #14: the best section of each Security Rule standard family
            extra_hits += retriever.search(pq, top_k=1, **bias)
        if retrieval_query == state["query"] and not extra and not state["plan"].get("pillar_queries"):
            # planner_node already decided not to pad (has_signal=False) —
            # searching the identical string again would just repeat the same
            # real, billed embedding call for no new information.
            hits = raw_hits
        else:
            # Search both the raw user query and the Planner's intent-augmented
            # query, then merge by best score per section. Searching the
            # augmented query alone let a wrong/low-confidence intent
            # classification pad the evidence with a section from the wrong
            # regulatory domain purely because the (possibly wrong) intent's
            # description text matches it — see the edit-compliance-graph
            # skill's "known rough edge." Merging in the raw query means a
            # section that genuinely matches what the user actually asked
            # still competes for and usually wins the top slots, even when the
            # intent classifier guessed wrong (but still had real signal).
            planned_hits = retriever.search(retrieval_query, top_k=top_k, **bias) if retrieval_query != state["query"] else []
            best_by_source = {}
            for hit in raw_hits + planned_hits + extra_hits:
                existing = best_by_source.get(hit["source_id"])
                if existing is None or hit["score"] > existing["score"]:
                    best_by_source[hit["source_id"]] = hit
            hits = sorted(best_by_source.values(), key=lambda h: h["score"], reverse=True)[:top_k]
    except BedrockEmbeddingUnavailable as exc:
        # embed_query already retried (see bedrock_embeddings.py) before
        # raising this — treat exhausted retries as "no evidence found"
        # rather than letting it crash the graph, so the same provider
        # outage that fails the embedding call still ends in an answer
        # (verifier_node sees zero hits -> ungrounded -> escalate_node's
        # LLM-or-static fallback), not a traceback.
        trace = _log(state, "Retriever", f"embedding unavailable, no evidence retrieved: {exc}")
        return {"evidence": [], "trace": trace}
    dropped = 0
    if regime:
        kept = filter_hits(regime, hits)
        dropped = len(hits) - len(kept)
        hits = kept[: state["plan"]["top_k"]]
    hits = drop_breach_notice_hits(state["query"], hits)  # "breach of contract" is not a privacy breach
    trace = _log(state, "Retriever", f"found {len(hits)} relevant regulatory sections")
    return {"evidence": hits, "regime_dropped": dropped, "trace": trace}


def verifier_node(state: ComplianceState) -> dict:
    strong = [h for h in state["evidence"] if h["score"] >= MIN_SCORE]
    grounded = len(strong) > 0
    seen, citations = set(), []
    for h in strong:
        if h["source_id"] not in seen:
            seen.add(h["source_id"])
            citations.append(h["source_id"])
    verification = {
        "grounded": grounded,
        "citations": citations,
        "reason": (
            "sufficient regulatory evidence retrieved"
            if grounded
            else "no evidence cleared the confidence threshold — escalate to human compliance officer"
        ),
    }
    trace = _log(state, "ComplianceVerifier", f"grounded={grounded}, citations={citations}")
    return {"verification": verification, "trace": trace}


def route_after_classify(state: ComplianceState) -> str:
    q = state["query"].strip()
    if ACK_RE.match(q):
        return "chitchat"
    if _out_of_scope_labels(q) and not names_a_regime(q):
        return "out_of_scope"  # GitHub #35: only a framework this KB does not cover is named: no retrieval, no BSA answer
    # GitHub #14: "a risk analysis for our health IT systems" has "IT" (the technology) read as a pronoun and no
    # domain word, so it was sent back for clarification; a validated security_rule tag says it is a real question.
    if state.get("needs_context") == "no":
        return "plan"  # the Planner's validated typed field says the message names its own subject
    return "clarify" if is_context_free_followup(q) and not security_rule_kind(state) else "plan"


def out_of_scope_node(state: ComplianceState) -> dict:
    trace = _log(state, "Orchestrator", "question is only about a framework outside the knowledge base -> static scope reply, no retrieval, no LLM call")
    answer = ("I don't have grounded regulatory evidence for this. If you have a BSA/AML, FDA Part 11, HIPAA or SOX question, "
              "please ask it on its own; otherwise recommend routing this to a human compliance officer.")
    return {
        "answer": _with_notice(state, answer),
        "evidence": [],
        "verification": {"grounded": False, "citations": [], "reason": "out-of-scope framework"},
        "trace": trace,
    }


def structuring_check_node(state: ComplianceState, *, llm) -> dict:
    """GitHub #62: model-based second signal for the structuring guard. Runs between classify and plan, only for
    queries the regex guard did not flag, that pass the cheap topic gate, and only when enabled (default: measured
    models only, see structuring_intent.enabled). Never raises; any failure leaves the regex guard's verdict."""
    res = check_structuring(llm, state["query"])
    if not res.called:
        return {"structuring_flag": False}
    note = "YES -> structuring guard forced" if res.flag else ("NO" if not res.failed else f"unusable ({res.detail}); regex verdict kept")
    return {"structuring_flag": res.flag, "trace": _log(state, "StructuringCheck", f"intent check {note}")}


def clarify_node(state: ComplianceState) -> dict:
    trace = _log(state, "Orchestrator", "context-free follow-up, no domain signal -> clarification question, no retrieval")
    return {
        "answer": CLARIFY_REPLY.format(what=state["query"].strip()),
        "evidence": [],
        "verification": {"grounded": False, "citations": [], "reason": "needs clarification"},
        "trace": trace,
    }


def chitchat_node(state: ComplianceState) -> dict:
    trace = _log(state, "Orchestrator", "acknowledgement/thanks -> static reply, no retrieval")
    return {"answer": ACK_REPLY, "evidence": [], "verification": {"grounded": False, "citations": [], "reason": "chitchat"}, "trace": trace}


def route_after_verify(state: ComplianceState) -> str:
    return "summarize" if state["verification"]["grounded"] else "escalate"


def _template_draft(state: ComplianceState, evidence) -> str:
    lines = [
        f"Query intent: {state['intent']['description']} "
        f"(confidence {state['intent']['confidence']:.0%})",
        "",
        "Relevant regulatory text:",
    ]
    for hit in evidence:
        lines.append(f"\n• {hit['source_id']} — {hit['title']}")
        lines.append(f"  \"{hit['text'][:300].rstrip()}...\"")
    lines.append(f"\nCitations: {', '.join(state['verification']['citations'])}")
    return "\n".join(lines)


def _cited_in_answer(answer: str, citations: List[str]) -> List[str]:
    """Subset of `citations` whose section number the answer text actually
    mentions (e.g. "1010.311" for "31 CFR 1010.311"). Boundaries keep
    "11.10" from matching inside "11.100". Judge triage found ~42% of the
    old footer's citations were retrieved but never used in the answer.
    """
    used = []
    for source_id in citations:
        number = source_id.split()[-1]
        if re.search(rf"(?<![\w.]){re.escape(number)}(?!\w|-\d)", answer):
            used.append(source_id)
    return used


def _with_notice(state: ComplianceState, answer: str) -> str:
    notice = scope_notice(state["query"])
    answer = strip_invented_context(state["query"], answer)
    return f"{notice}\n\n{answer}" if notice else answer


DURATION_NOT_STATED = (
    "I couldn't find a specific time period for this in the retrieved regulatory excerpts, so I'm not going to state "
    "one from memory. The knowledge base only holds selected sections, so it may simply not be covered; please route "
    "it to a human compliance officer or check the primary source."
)


def summarizer_node(state: ComplianceState, *, llm: Summarizer) -> dict:
    evidence = _unique_evidence(state)
    # Deterministic amount-vs-threshold fact + section clarifications, passed
    # via the intent description so the .summarize() interface is unchanged.
    hints = _answer_hints(state["query"], state["intent"].get("intent"), [e["source_id"] for e in evidence], state.get("asked"), state.get("fact_kind"), state.get("regime"))
    intent_description = state["intent"]["description"] + (f"\n{hints}" if hints else "")
    if state.get("earlier_note"):
        intent_description += f"\n{state['earlier_note']}"
    try:
        llm_answer = llm.summarize(
            query=state["query"],
            intent_description=intent_description,
            evidence=evidence,
        )
        trace = _log(state, "Summarizer", f"generated via {llm.model_id}")
        retrieved = state["verification"]["citations"]
        # Footer lists only what the answer references; if none match (the
        # model cited loosely), keep the full retrieved list. The template
        # fallback below always lists everything, since it quotes it all.
        # GitHub #41: drop sentences naming a CFR section/Part that was never retrieved (invented citation).
        llm_answer = strip_unretrieved_citations(llm_answer, retrieved, f"{hints}\n{state['query']}")  # sections the user named count too
        ids = [e["source_id"] for e in evidence]
        if ASKS_DURATION.search(state["query"]) and unsupported_durations(
            llm_answer, [e["text"] for e in evidence], f"{hints}\n{state['query']}"  # the user's own periods ("over 3 days") are not invented
        ):
            # GitHub #41: a "how long" answer whose time period appears in no excerpt is invented: say so instead.
            trace = _log({"trace": trace}, "Summarizer", "answer stated a time period absent from every excerpt; replaced")
            return {"answer": _with_notice(state, DURATION_NOT_STATED), "trace": trace}
        # GitHub #40: an answer that contradicts a code-verified dollar threshold gets the verified sentence appended.
        llm_answer = fix_hhs_immediately(llm_answer, state["query"], ids)  # GitHub #53
        llm_answer = fix_misattributed_deadlines(llm_answer, evidence)
        notes = contradiction_notes(llm_answer, state["query"], ids) + missing_deadline_notes(llm_answer, state["query"], ids, state.get("asked"), state.get("fact_kind"))
        if notes:
            llm_answer = strip_contradicted_sentences(llm_answer, state["query"], ids)
        if notes:
            llm_answer = llm_answer + "\n\n" + " ".join(notes)
        llm_answer = ensure_structuring_warning(state["query"], llm_answer, force=bool(state.get("structuring_flag")))  # GitHub #62
        cited = _cited_in_answer(llm_answer, retrieved) or retrieved
        answer = _with_notice(state, f"{llm_answer}\n\nCitations: {', '.join(cited)}")
        verification = {**state["verification"], "citations": cited, "retrieved_citations": retrieved}
        return {"answer": answer, "verification": verification, "trace": trace}
    except SummarizerUnavailable as exc:
        trace = _log(state, "Summarizer", f"LLM unavailable ({exc}); using template fallback")
        answer = _with_notice(state, ensure_structuring_warning(state["query"], _template_draft(state, evidence), force=bool(state.get("structuring_flag"))))  # GitHub #62
    return {"answer": answer, "trace": trace}


def escalate_node(state: ComplianceState, *, llm: Summarizer) -> dict:
    """Reached whenever retrieval did NOT ground the query — covers both a
    genuine greeting/small-talk aside and a real compliance question we
    just have no grounded evidence for, with one LLM call that decides the
    tone (see llm_prompts.py's UNGROUNDED_SYSTEM_PROMPT). Deliberately
    never given any retrieved evidence (there isn't any — that's exactly
    why we're here), so it cannot cite a hallucinated regulation no matter
    what it says; that's a structural guarantee, not a prompt instruction
    the model could ignore. See edit-compliance-graph for why this
    replaced a separate classifier-based chitchat detector.
    """
    if scope_notice(state["query"]):
        # GitHub #35: out-of-scope framework (GDPR, SOC 2, ...) or off-topic ask with no grounded evidence:
        # never let the LLM answer from memory; the scope notice (added by _with_notice) plus a static line.
        trace = _log(state, "Summarizer", "out-of-scope topic in ungrounded query; static reply, no LLM call")
        answer = ("I don't have grounded regulatory evidence for the rest of this request. If part of it is a "
                  "BSA/AML, FDA Part 11, HIPAA or SOX question, please ask that on its own; otherwise "
                  "recommend routing it to a human compliance officer.")
        return {"answer": _with_notice(state, answer), "trace": trace}
    if state.get("regime") and state.get("regime_dropped"):
        # GitHub #41: the query named one regime, nothing from it matched and other regimes' sections were
        # dropped: say so; never answer from another regime (no LLM call).
        trace = _log(state, "Summarizer", f"named regime {state['regime']} not covered by retrieved evidence; static reply, no LLM call")
        return {"answer": _with_notice(state, not_covered_reply(state["regime"])), "trace": trace}
    try:
        llm_answer = llm.respond_ungrounded(state["query"])
        trace = _log(state, "Summarizer", f"generated ungrounded reply via {llm.model_id}")
        answer = llm_answer
    except SummarizerUnavailable as exc:
        trace = _log(state, "Summarizer", f"LLM unavailable ({exc}); using static escalation fallback")
        answer = (
            f"Query intent: {state['intent']['description']} "
            f"(confidence {state['intent']['confidence']:.0%})\n\n"
            "⚠️ Could not confidently ground this answer in the regulatory "
            "knowledge base. Recommend routing to a human compliance officer."
        )
    return {"answer": _with_notice(state, ensure_structuring_warning(state["query"], answer, force=bool(state.get("structuring_flag")))), "trace": trace}  # GitHub #62


# --- Graph assembly ---------------------------------------------------------


ANSWER_THINKING_OFF_MODELS = ("claude-haiku-5-5",)


def answer_reasoning_effort(model_id=None):
    """off|low|medium|high for the compliance ANSWER call, from
    COMPLIANCE_ANSWER_REASONING_EFFORT. "default" or unrecognised = leave the
    llm alone (None). Unset: "off" for Haiku 5.5 only. Why: with no thinking
    parameter Haiku 5.5 runs adaptive thinking at medium, thinking tokens count
    against max_tokens (1200), and long evidence prompts hit the cap before the
    answer was finished on 3 of 12 queries (docs/REASONING_LEVELS_REPORT.md,
    section 10); off had 0 of 12 and ~2.3x lower latency."""
    raw = os.environ.get("COMPLIANCE_ANSWER_REASONING_EFFORT", "").strip().lower()
    if raw in ("off", "low", "medium", "high"):
        return raw
    if raw:
        return None
    return "off" if model_id in ANSWER_THINKING_OFF_MODELS else None


def _answer_llm(llm):
    """The llm the summarize node uses. For an AnthropicSummarizer that needs a
    different reasoning level, a private copy (the shared one is never mutated,
    so the structuring check keeps its measured request) that SHARES the
    original's usage_totals so cost accounting stays whole. Anything else is
    returned unchanged."""
    effort = answer_reasoning_effort(getattr(llm, "model_id", None))
    if effort and isinstance(llm, AnthropicSummarizer) and llm.reasoning_effort != effort:
        copy = AnthropicSummarizer(model_id=llm.model_id, api_key=llm.api_key, reasoning_effort=effort)
        copy.usage_totals = llm.usage_totals
        return copy
    return llm


class ComplianceAgentGraph:
    """Builds and runs the LangGraph compliance pipeline."""

    def __init__(self, llm: Optional[Summarizer] = None, retriever: Optional[Retriever] = None):
        self.intent_clf = IntentClassifier()
        self.retriever = retriever or Retriever.build()
        self.llm = llm or _default_llm()
        self.answer_llm = _answer_llm(self.llm)
        self.langfuse_handler = _get_langfuse_handler()
        self.app = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(ComplianceState)
        graph.add_node("classify_intent", lambda s: classify_intent_node(s, intent_clf=self.intent_clf))
        graph.add_node("chitchat", chitchat_node)
        graph.add_node("clarify", clarify_node)
        graph.add_node("structuring_check", lambda s: structuring_check_node(s, llm=self.llm))
        graph.add_node("plan", planner_node)
        graph.add_node("retrieve", lambda s: retriever_node(s, retriever=self.retriever))
        graph.add_node("verify", verifier_node)
        graph.add_node("summarize", lambda s: summarizer_node(s, llm=self.answer_llm))
        graph.add_node("escalate", lambda s: escalate_node(s, llm=self.llm))

        graph.set_entry_point("classify_intent")
        graph.add_conditional_edges("classify_intent", route_after_classify, {"plan": "structuring_check", "chitchat": "chitchat", "clarify": "clarify", "out_of_scope": "out_of_scope"})
        graph.add_edge("structuring_check", "plan")
        graph.add_edge("chitchat", END)
        graph.add_edge("clarify", END)
        graph.add_node("out_of_scope", out_of_scope_node)
        graph.add_edge("out_of_scope", END)
        graph.add_edge("plan", "retrieve")
        graph.add_edge("retrieve", "verify")
        graph.add_conditional_edges(
            "verify", route_after_verify, {"summarize": "summarize", "escalate": "escalate"}
        )
        graph.add_edge("summarize", END)
        graph.add_edge("escalate", END)
        return graph.compile()

    def handle(self, query: str, user_question: Optional[str] = None, fact_kind: Optional[str] = None,
               needs_context: Optional[str] = None, bsa_topic: Optional[str] = None,
               earlier_note: Optional[str] = None) -> SimpleNamespace:
        """`user_question`: the user's own words when `query` is the orchestrator's resolved rewrite of a follow-up;
        used only to decide retention-vs-deadline (GitHub #64), never for retrieval or the prompt.
        `fact_kind`: the Planner's schema field ("retention"/"deadline"/"threshold"), already validated against the user's
        words by the orchestrator; when given it replaces that regex decision. Anything else is ignored."""
        with _traced_invocation(
            self.langfuse_handler, "ComplianceAgentGraph", ["compliance"], {"query": query}
        ) as (config, set_answer):
            init = {"query": query, "trace": []}
            if user_question and user_question != query:
                init["asked"] = str(user_question)
            if fact_kind in ("retention", "deadline", "threshold", "security_rule", "legal_process", "law_enforcement"):
                init["fact_kind"] = fact_kind
            if bsa_topic in ("sar_filing", "info_sharing"):  # GitHub #25: validated by the orchestrator
                init["bsa_topic"] = bsa_topic
            if earlier_note:  # built in code by the orchestrator from the previous turn; only shown to the summarizer
                init["earlier_note"] = str(earlier_note)[:600]
            if needs_context == "no":  # only the safe direction is accepted (it can only skip the clarify route)
                init["needs_context"] = "no"
            final_state = self.app.invoke(init, config=config)
            set_answer(final_state.get("answer"))
        return SimpleNamespace(**final_state)


# Backward-compatible alias used by demo.py
OrchestratorAgent = ComplianceAgentGraph


if __name__ == "__main__":
    orch = ComplianceAgentGraph()
    result = orch.handle("do we need to file a SAR for a structured cash deposit pattern")
    print("\n".join(result.trace))
    print("\n--- ANSWER ---\n")
    print(result.answer)
