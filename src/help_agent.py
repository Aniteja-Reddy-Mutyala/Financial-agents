"""Help agent: answers "how do I use X / what can the Y agent do" questions.

Read-only and not a LangGraph pipeline (one retrieve step + one optional LLM
call is too small to earn a graph). Retrieval is over the separate how-to
corpus in data/help/ (help_index.py), never the regulatory index. Same entry
shape as every agent: `.handle(query) -> SimpleNamespace(answer, trace, status)`.

Failure policy (never raises): index missing/stale/embedder down, or nothing
scoring above MIN_SCORE -> STATIC_HELP built from this file; LLM down or empty
reply -> the retrieved doc text verbatim.
"""
from types import SimpleNamespace

from agent_common import STATUS_OK
from agent_common import default_llm as _default_llm  # noqa: F401  (re-export, same convention as other agents)
from agent_common import log_step as _log
from anthropic_llm import AnthropicUnavailable
from bedrock_llm import BedrockUnavailable
from groq_llm import GroqUnavailable
from help_index import HelpIndex, HelpIndexUnavailable
from openai_llm import OpenAIUnavailable

ChatterUnavailable = (BedrockUnavailable, GroqUnavailable, OpenAIUnavailable, AnthropicUnavailable)

# Cosine floor on a doc, calibrated on real Titan scores (20 how-to queries:
# rank-1 scores 0.18-0.85, lowest "how can I check if I'm free at a certain
# time?" 0.176; 8 non-help queries 0.12-0.51). The scores do NOT separate
# how-to from action/regulatory queries (an action request can score 0.5), so
# routing is the planner's job; this floor only keeps near-orthogonal
# gibberish from being answered with an unrelated doc.
MIN_SCORE = 0.15
TOP_K = 2

# One line + one example per agent: the offline fallback, and the test-enforced
# roster of what exists. Keep in sync with planner_agent.DEFAULT_AVAILABLE_AGENTS.
AGENT_BLURBS = {
    "compliance": ("answers BSA/AML, FDA e-records, HIPAA and SOX regulatory questions", "What is the CTR threshold for a cash deposit?"),
    "research": ("researches a topic on the open web and writes a sourced report", "Research recent FinCEN guidance on crypto mixers, with sources"),
    "calendar": ("books meetings, checks availability and lists events", "Book a 30 minute meeting with Jane next Tuesday at 2pm"),
    "email": ("sends, searches and lists email", "Send Jane an email about the Q3 numbers"),
    "case": ("opens, updates, searches and lists compliance cases", "Open a high priority BSA case for structuring on account 1234"),
    "notification": ("notifies a compliance officer and acknowledges or lists notifications", "Notify the compliance officer about the structuring pattern on case 1, it's urgent"),
    "document": ("submits FDA/HIPAA records and access logs for review and signs them off", "Submit the HIPAA access log for Q3 for review"),
}

STATIC_HELP = (
    "Here is what this assistant can do. Just type a request in plain language:\n"
    + "\n".join(f"  - {name.capitalize()}: {what}, e.g. '{example}'." for name, (what, example) in AGENT_BLURBS.items())
    + "\nThe calendar, email, case, notification and document agents are local simulations: "
    "nothing is really sent, filed or delivered. Ask 'how do I use the <name> agent?' for details."
)

HELP_SYSTEM_PROMPT = (
    "You answer questions about how to use an assistant made of several agents. "
    "Use ONLY the help documents provided; never invent features, commands or "
    "limits that are not in them. Explain briefly (a short paragraph plus up to "
    "three example requests the user can copy, taken from the documents), and "
    "mention any limit that matters, such as an agent being a local simulation. "
    "Do not perform the action the user asks about, and do not answer regulatory "
    "questions. If the documents do not answer the question, say so and point to "
    "what they do cover. Plain text, no markdown headings."
)


def build_help_message(query: str, hits: list) -> str:
    docs = "\n\n".join(f"[{h['title']}]\n{h['text']}" for h in hits)
    return f"Help documents:\n{docs}\n\nUser question: {query}\n\nAnswer the question from the documents."


class HelpAgent:
    def __init__(self, llm=None, index=None):
        self.llm = llm
        self.index = index if index is not None else HelpIndex()

    def _llm(self):
        if self.llm is None:
            self.llm = _default_llm()
        return self.llm

    def handle(self, query: str, read_only: bool = False, **_ignored) -> SimpleNamespace:
        state = {"trace": []}

        def done(answer, note):
            return SimpleNamespace(answer=answer, status=STATUS_OK, trace=_log(state, "HelpAgent", note))

        try:
            hits = self.index.search(query, top_k=TOP_K)
        except HelpIndexUnavailable as exc:
            return done(STATIC_HELP, f"help index unavailable ({exc}) - static fallback")
        except Exception as exc:  # noqa: BLE001 - entry points never raise
            return done(STATIC_HELP, f"help retrieval failed ({type(exc).__name__}) - static fallback")
        hits = [h for h in hits if h["score"] >= MIN_SCORE]
        if not hits:
            return done(STATIC_HELP, f"no help doc scored >= {MIN_SCORE} - static overview")
        state["trace"] = _log(state, "HelpAgent", "retrieved: " + ", ".join(f"{h['source_id']} ({h['score']:.2f})" for h in hits))
        try:
            reply = self._llm().chat(HELP_SYSTEM_PROMPT, build_help_message(query, hits))
        except ChatterUnavailable as exc:
            reply = None
            note = f"LLM unavailable ({exc}) - answering with the retrieved doc"
        except Exception as exc:  # noqa: BLE001
            reply = None
            note = f"LLM failed ({type(exc).__name__}) - answering with the retrieved doc"
        else:
            note = "answered from retrieved help docs"
            if not (reply or "").strip():
                reply, note = None, "LLM returned an empty reply - answering with the retrieved doc"
        if reply is None:
            return done(f"{hits[0]['title']}\n\n{hits[0]['text']}", note)
        return done(reply.strip(), note)


if __name__ == "__main__":
    import sys

    result = HelpAgent().handle(" ".join(sys.argv[1:]) or "how do I open a case?")
    print("\n".join(result.trace), "\n\n", result.answer)
