"""Shared prompt text for the top-level Verifier agent
(verifier_agent.py). Mirrors orchestrator_prompts.py's shape (one
*_SYSTEM_PROMPT constant + one build_*_message function for the one
LLM call this agent makes). Uses BedrockSummarizer/GroqSummarizer's
generic .chat() method, same as orchestrator_prompts.py/
research_prompts.py.
"""


VERIFIER_SYSTEM_PROMPT = (
    "You review a plan produced by a planner agent before it is "
    "executed. The plan is a list of 'agent_name: subtask text' lines, "
    "each assigning a piece of the user's request to one specialized "
    "agent. Judge only whether the plan is a sensible decomposition of "
    "the request: does each line route to an agent capable of handling "
    "its subtask, does the plan cover what the user actually asked for "
    "without missing an obvious piece, and does it avoid routing to an "
    "agent that has nothing to do with its assigned subtask. Looking up "
    "the status of a document review (pending, approved, rejected, "
    "awaiting sign-off) is a valid document task. If a recent "
    "conversation is shown, the user's request may be a follow-up whose "
    "references (\"that one\", \"it\") the plan resolved from it; judge the "
    "plan against the request in that context. Reject a plan that "
    "silently drops a distinct part of a multi-part request. Do not "
    "judge writing style or phrasing.\n\n"
    "Respond in exactly one of these two formats, nothing else:\n"
    "VALID\n\n"
    "or\n\n"
    "INVALID\n"
    "Feedback: <one or two concrete sentences the planner can act on to "
    "fix the plan>"
)


def build_verifier_message(query: str, subtasks: list, available_agents, history=None) -> str:
    from orchestrator_prompts import format_history

    convo = format_history(history)
    convo_text = f"Recent conversation (oldest first):\n{convo}\n\n" if convo else ""
    plan_text = "\n".join(f"{s['agent']}: {s['task']}" for s in subtasks)
    agents_text = ", ".join(sorted(available_agents))
    return (
        f"{convo_text}User's original request: {query}\n\n"
        f"Available agents: {agents_text}\n\n"
        f"Proposed plan:\n{plan_text}\n\n"
        "Review this plan and respond in the required format."
    )
