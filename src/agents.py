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
import re
from types import SimpleNamespace
from typing import List, Optional, TypedDict, Union

from langgraph.graph import END, StateGraph

from agent_common import default_llm as _default_llm
from answer_hints import answer_hints as _answer_hints
from answer_hints import out_of_scope_labels as _out_of_scope_labels
from threshold_facts import MULTI_TXN_PAD, MULTI_TXN_QUERY, multi_amounts, structuring_cue
from agent_common import get_langfuse_handler as _get_langfuse_handler
from agent_common import log_step as _log
from agent_common import traced_invocation as _traced_invocation
from bedrock_embeddings import BedrockEmbeddingUnavailable
from bedrock_llm import BedrockSummarizer, BedrockUnavailable
from classifier import IntentClassifier
from groq_llm import GroqSummarizer, GroqUnavailable
from retriever import Retriever

Summarizer = Union[BedrockSummarizer, GroqSummarizer]
SummarizerUnavailable = (BedrockUnavailable, GroqUnavailable)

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
    "sox_internal_controls": ("17 CFR",),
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


def classify_intent_node(state: ComplianceState, *, intent_clf: IntentClassifier) -> dict:
    intent = intent_clf.predict(state["query"])
    trace = _log(state, "Orchestrator", f"classified intent -> {intent['intent']}")
    return {"intent": intent, "trace": trace}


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
    extra = ""
    if multi_amounts(state["query"]):
        # The intent description alone retrieves only the SAR/CTR rule: pad the query with the
        # aggregation rule and search the structuring rule standalone, with two more slots.
        query, extra, top_k = f"{query} {MULTI_TXN_PAD}", MULTI_TXN_QUERY, top_k + 2
    elif structuring_cue(state["query"]):
        # A vague "splits it up to dodge that, is it illegal?" embeds nowhere near 1010.314 (GitHub #36):
        # search the structuring rule standalone too, with two more slots. No padding of the main query.
        extra, top_k = MULTI_TXN_QUERY, top_k + 2
    prefer, demote = (), ()
    if state["intent"]["has_signal"]:
        prefer = INTENT_DOMAIN_PREFIXES.get(intent, ())
        if intent in BANK_BSA_INTENTS and not NONBANK_QUERY_RE.search(state["query"]):
            demote = NONBANK_SECTIONS
    plan = {"retrieval_query": query, "top_k": top_k, "prefer": prefer, "demote": demote, "extra_query": extra}
    trace = _log(
        state,
        "Planner",
        f"retrieval_query='{query}', top_k={top_k}, "
        f"has_signal={state['intent']['has_signal']}",
    )
    return {"plan": plan, "trace": trace}


def retriever_node(state: ComplianceState, *, retriever: Retriever) -> dict:
    top_k = state["plan"]["top_k"]
    retrieval_query = state["plan"]["retrieval_query"]
    bias = {"prefer": state["plan"].get("prefer", ()), "demote": state["plan"].get("demote", ())}
    try:
        raw_hits = retriever.search(state["query"], top_k=top_k, **bias)
        extra = state["plan"].get("extra_query")
        extra_hits = retriever.search(extra, top_k=top_k, **bias) if extra else []
        if retrieval_query == state["query"] and not extra:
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
    trace = _log(state, "Retriever", f"found {len(hits)} relevant regulatory sections")
    return {"evidence": hits, "trace": trace}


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
    return "chitchat" if ACK_RE.match(state["query"].strip()) else "plan"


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
    return f"{notice}\n\n{answer}" if notice else answer


def summarizer_node(state: ComplianceState, *, llm: Summarizer) -> dict:
    evidence = _unique_evidence(state)
    # Deterministic amount-vs-threshold fact + section clarifications, passed
    # via the intent description so the .summarize() interface is unchanged.
    hints = _answer_hints(state["query"], state["intent"].get("intent"), [e["source_id"] for e in evidence])
    intent_description = state["intent"]["description"] + (f"\n{hints}" if hints else "")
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
        cited = _cited_in_answer(llm_answer, retrieved) or retrieved
        answer = _with_notice(state, f"{llm_answer}\n\nCitations: {', '.join(cited)}")
        verification = {**state["verification"], "citations": cited, "retrieved_citations": retrieved}
        return {"answer": answer, "verification": verification, "trace": trace}
    except SummarizerUnavailable as exc:
        trace = _log(state, "Summarizer", f"LLM unavailable ({exc}); using template fallback")
        answer = _with_notice(state, _template_draft(state, evidence))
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
    return {"answer": _with_notice(state, answer), "trace": trace}


# --- Graph assembly ---------------------------------------------------------


class ComplianceAgentGraph:
    """Builds and runs the LangGraph compliance pipeline."""

    def __init__(self, llm: Optional[Summarizer] = None, retriever: Optional[Retriever] = None):
        self.intent_clf = IntentClassifier()
        self.retriever = retriever or Retriever.build()
        self.llm = llm or _default_llm()
        self.langfuse_handler = _get_langfuse_handler()
        self.app = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(ComplianceState)
        graph.add_node("classify_intent", lambda s: classify_intent_node(s, intent_clf=self.intent_clf))
        graph.add_node("chitchat", chitchat_node)
        graph.add_node("plan", planner_node)
        graph.add_node("retrieve", lambda s: retriever_node(s, retriever=self.retriever))
        graph.add_node("verify", verifier_node)
        graph.add_node("summarize", lambda s: summarizer_node(s, llm=self.llm))
        graph.add_node("escalate", lambda s: escalate_node(s, llm=self.llm))

        graph.set_entry_point("classify_intent")
        graph.add_conditional_edges("classify_intent", route_after_classify, {"plan": "plan", "chitchat": "chitchat"})
        graph.add_edge("chitchat", END)
        graph.add_edge("plan", "retrieve")
        graph.add_edge("retrieve", "verify")
        graph.add_conditional_edges(
            "verify", route_after_verify, {"summarize": "summarize", "escalate": "escalate"}
        )
        graph.add_edge("summarize", END)
        graph.add_edge("escalate", END)
        return graph.compile()

    def handle(self, query: str) -> SimpleNamespace:
        with _traced_invocation(
            self.langfuse_handler, "ComplianceAgentGraph", ["compliance"], {"query": query}
        ) as (config, set_answer):
            final_state = self.app.invoke({"query": query, "trace": []}, config=config)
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
