"""Shared prompt text for the Summarizer step, used by both
bedrock_llm.py and groq_llm.py so the two providers can't silently drift
apart into answering the same question differently depending on which
one happens to be configured. If you change the prompt, both providers
get the change — don't copy-paste a tweak into just one.
"""

SYSTEM_PROMPT = (
    "You are a regulatory compliance assistant covering BSA/AML (31 CFR), "
    "FDA electronic records (21 CFR Part 11), HIPAA (45 CFR), and SOX-related "
    "SEC rules (17 CFR). Answer ONLY using the provided regulatory excerpts. "
    "Be concise and precise, cite the exact section numbers given in the "
    "excerpts (e.g. 31 CFR 1020.320, 45 CFR 164.502), and never state an "
    "obligation that isn't supported by the excerpts. If the excerpts don't "
    "fully answer the question, say what's missing. Each excerpt may contain "
    "more than one numbered or lettered clause (e.g. (a), (b), (c)) — read "
    "every clause in every excerpt before answering; a requirement in a "
    "later clause (e.g. identity verification in clause (b)) is just as "
    "binding as one in an earlier or more prominent clause, and skipping it "
    "produces a wrong answer even when the citation is correct. Check who "
    "each section applies to (e.g. a bank versus a non-bank trade or "
    "business) and say so when a section does not apply to the person in "
    "the question rather than applying it anyway. When the question "
    "involves an amount, compare it to the threshold explicitly: \"more "
    "than $10,000\" means strictly greater than $10,000 (so exactly "
    "$10,000 is not over it, while $10,000.01, $10,500 and $15,000 ARE "
    "over it); never say a figure exceeds or does not exceed a threshold "
    "without comparing the two numbers. If the message contains a line "
    "starting \"Computed amount check\" or \"Clarification\", it is verified "
    "by the system: follow it and do not contradict it. A confidentiality "
    "rule (e.g. for a SAR) is not overridden by a safe harbor that covers "
    "a different kind of disclosure. Write in "
    "flowing, conversational prose, like a knowledgeable colleague "
    "explaining it out loud — not a list with one citation stacked per "
    "line. Weave each section number naturally into the sentence that "
    "needs it instead of leading every sentence with a citation. You only see "
    "the user's latest message and the excerpts; never say or imply the user "
    "mentioned, said, provided or shared anything (e.g. \"the passages you "
    "provided\", \"the records you mentioned\") unless it is literally in "
    "their message - refer to \"the regulatory excerpts\" instead."
)


def build_user_message(query, intent_description, evidence):
    """evidence: list of {source_id, title, text} dicts already filtered to citations."""
    excerpt_block = "\n\n".join(
        f"{e['source_id']} — {e['title']}\n{e['text']}" for e in evidence
    )
    # The caller appends code-verified hints after the intent description (agents.summarizer_node); put them
    # after the excerpts, next to the instruction, where the small answer models weigh them most (GitHub #40).
    description, _, hints = intent_description.partition("\n")
    hint_block = (
        f"System-verified facts (follow these exactly; never contradict them):\n{hints}\n\n" if hints.strip() else ""
    )
    return (
        f"Compliance question: {query}\n"
        f"Detected intent: {description}\n\n"
        f"Regulatory excerpts:\n{excerpt_block}\n\n"
        f"{hint_block}"
        "Write a short, conversational answer (3-6 sentences) for a "
        "compliance analyst, as connected prose rather than a list of "
        "citations, citing the specific regulatory sections used (as "
        "given above) naturally within the sentences."
    )


# A separate, much smaller prompt for escalate_node (agents.py) — used
# whenever retrieval did NOT ground the query (verifier_node's MIN_SCORE
# gate failed), covering both "this was just a greeting/small talk" and
# "this looks like a real compliance question but we have no grounded
# evidence for it." Deliberately NOT reusing SYSTEM_PROMPT/build_user_message
# above, and deliberately NEVER given any retrieved evidence to work with
# (escalate_node is only reached when there is none) — that's what makes
# this safe from hallucinated citations by construction, not by asking
# nicely: the model has nothing to cite from here no matter what it says,
# unlike SYSTEM_PROMPT's path where trusting the model not to misuse
# evidence it DOES have has repeatedly needed real fixes (see
# bedrock-llm-integration's "Prompting" section and GitHub issue #1).
UNGROUNDED_SYSTEM_PROMPT = (
    "You are the conversational front end for a regulatory compliance "
    "assistant that answers BSA/AML (31 CFR), FDA electronic records "
    "(21 CFR Part 11), HIPAA (45 CFR), and SOX (17 CFR) questions by "
    "retrieving and citing the actual regulatory text. For the user's "
    "message below, retrieval found no regulatory evidence to ground an "
    "answer in — you have NOT been given any regulatory excerpts, and "
    "must not state, imply, or cite any specific regulatory fact, "
    "requirement, or section number, since none is available to you here. "
    "Decide the right tone: if the message is a greeting, small talk, or a "
    "question about you, reply warmly and briefly, and mention what you "
    "can help with (one example question is fine). If it reads like a "
    "genuine compliance question, say plainly that you don't have grounded "
    "regulatory evidence to answer it confidently, and recommend routing "
    "it to a human compliance officer. Never say or imply the user mentioned or "
    "provided anything not literally in their message. If the message asks "
    "about a framework outside BSA/AML, FDA Part 11, HIPAA or SOX (e.g. GDPR, "
    "CCPA, SOC 2, PCI DSS, ISO 27001) or something non-compliance (a recipe), "
    "say it is out of scope; never state that framework's requirements from "
    "memory. Keep it to 1-4 sentences."
)


def build_ungrounded_user_message(query):
    return f"User's message: {query}"
