import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
OUT = "/Users/anirudh/Desktop/northern-trust-compliance-agent/docs/img/"
NAVY, TEAL, ORANGE, RED, GREY, LIGHT = "#1F3A5F", "#2A9D8F", "#E9A23B", "#D1495B", "#8D99AE", "#EEF2F7"

def box(ax, x, y, w, h, text, fc=LIGHT, ec=NAVY, tc="black", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, color=tc, weight="bold" if bold else "normal")

def arrow(ax, p, q, color=NAVY, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, color=color, lw=1.5, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))

# 1 Architecture
fig, ax = plt.subplots(figsize=(9, 5.4)); ax.set_xlim(0, 10); ax.set_ylim(-0.4, 6); ax.axis("off")
box(ax, 0.2, 2.5, 1.3, 1, "User query\n(Streamlit / CLI)", fc="white")
box(ax, 2.2, 2.5, 1.6, 1, "Orchestrator", fc=NAVY, tc="white", bold=True)
box(ax, 4.3, 3.9, 2.0, 0.8, "Planner\n(split into subtasks)", fc="#DDEBF7")
box(ax, 4.3, 1.3, 2.0, 0.8, "Verifier\n(check the plan)", fc="#DDEBF7")
arrow(ax, (1.5, 3.0), (2.2, 3.0)); arrow(ax, (3.8, 3.3), (4.3, 4.2)); arrow(ax, (5.3, 3.9), (5.3, 2.1))
arrow(ax, (4.3, 1.7), (3.4, 2.5), color=RED, ls="--"); ax.text(3.35, 1.85, "reject +\nfeedback\n(max 2 retries)", fontsize=7.5, color=RED, ha="right")
ax.text(5.45, 3.0, "plan", fontsize=8, color=NAVY)
agents = ["Compliance\n(RAG)", "Research\n(web)", "Calendar", "Email", "Case", "Notification", "Document"]
for i, a in enumerate(agents):
    y = 5.0 - i*0.72
    box(ax, 7.6, y-0.28, 1.5, 0.58, a, fc="#E3F4F1", ec=TEAL, fs=8)
    arrow(ax, (6.0, 1.7), (7.6, y), color=TEAL) if False else None
arrow(ax, (6.3, 1.9), (7.5, 3.0), color=TEAL); ax.text(6.7, 1.75, "approved plan:\ndispatch", fontsize=8, color=TEAL)
box(ax, 4.3, 0.0, 2.0, 0.6, "Compose final\nanswer", fc="#FFF3DC", ec=ORANGE, fs=8)
arrow(ax, (8.0, 0.4), (6.3, 0.3), color=ORANGE); ax.text(7.15, 0.0, "agent answers", fontsize=8, color=ORANGE, ha="center")
ax.text(5, 5.75, "Multi-agent architecture: plan -> verify -> dispatch -> compose", ha="center", fontsize=12, weight="bold", color=NAVY)
ax.text(0.2, 0.9, "Final-answer LLM: Bedrock or Groq\nRetrieval: Bedrock Titan embeddings (always)", fontsize=8, color=GREY)
fig.savefig(OUT + "01_architecture.png", dpi=170, bbox_inches="tight"); plt.close()

# 2 RAG quality
fig, axs = plt.subplots(1, 2, figsize=(9, 3.9))
ax = axs[0]
labs = ["Citation domain\ncorrect", "Intent\naccuracy", "Answer\nactually correct"]; vals = [99.9, 80.3, 64.9]
b = ax.bar(labs, vals, color=[TEAL, ORANGE, RED])
for r, v in zip(b, vals): ax.text(r.get_x()+r.get_width()/2, v+1.5, f"{v}%", ha="center", fontsize=9, weight="bold")
ax.set_ylim(0, 112); ax.set_title("Looks right vs. is right", fontsize=11, color=NAVY, weight="bold")
ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=8)
ax = axs[1]
import numpy as np
x = np.arange(2); w = 0.36
before, after = [46, 30], [76.7, 78.9]
b1 = ax.bar(x-w/2, before, w, label="Before fixes", color=GREY); b2 = ax.bar(x+w/2, after, w, label="After fixes", color=TEAL)
for bars in (b1, b2):
    for r in bars: ax.text(r.get_x()+r.get_width()/2, r.get_height()+1.5, f"{r.get_height():g}%", ha="center", fontsize=9, weight="bold")
ax.set_xticks(x); ax.set_xticklabels(["FDA", "HIPAA"]); ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=8)
ax.set_title("Answer correctness after retrieval fixes", fontsize=11, color=NAVY, weight="bold"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT + "02_rag_quality.png", dpi=170); plt.close()

# 3 Root-cause chain
fig, ax = plt.subplots(figsize=(9, 3.4)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.4); ax.axis("off")
steps = [("1. Chunk cut\nmid-sentence", "Sentence-boundary\nchunking"), ("2. Intent padding\nskews retrieval", "NO_PAD_INTENTS"),
         ("3. Needed clause\nin neighbour chunk", "Bounded neighbour\nexpansion (max 2)"), ("4. LLM ignores\nevidence it was given", "STILL OPEN")]
for i, (p, f) in enumerate(steps):
    x = 0.1 + i*2.5
    box(ax, x, 1.8, 2.1, 0.95, p, fc="#FBE3E6", ec=RED, fs=9)
    box(ax, x, 0.5, 2.1, 0.85, f, fc="#E3F4F1" if i < 3 else "#FFF3DC", ec=TEAL if i < 3 else ORANGE, fs=9, bold=(i == 3))
    arrow(ax, (x+1.05, 1.8), (x+1.05, 1.35), color=GREY)
    if i < 3: arrow(ax, (x+2.1, 2.27), (x+2.5, 2.27), color=RED)
ax.text(5, 3.2, "Four stacked root causes behind 'right citation, wrong answer'", ha="center", fontsize=11, weight="bold", color=NAVY)
fig.savefig(OUT + "03_rag_root_causes.png", dpi=170, bbox_inches="tight"); plt.close()

# 4 Fail-open flow
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, title, good in ((axs[0], "Before (issue #9)", False), (axs[1], "After (fix)", True)):
    ax.set_xlim(0, 5); ax.set_ylim(0, 6); ax.axis("off"); ax.set_title(title, fontsize=11, weight="bold", color=RED if not good else TEAL)
    box(ax, 1, 5, 3, 0.7, 'Input: "!!!"', fc="white", fs=9)
    box(ax, 1, 3.7, 3, 0.8, "Verifier rejects the plan\n(after 2 retries)" if not good else 'Planner outputs\n"none: not a request"', fs=8.5)
    arrow(ax, (2.5, 5), (2.5, 4.5))
    if not good:
        box(ax, 1, 2.2, 3, 0.8, "Retries exhausted:\nFAIL OPEN -> dispatch", fc="#FBE3E6", ec=RED, fs=8.5)
        box(ax, 1, 0.5, 3, 0.9, "Billed Bedrock embedding\n+ ungrounded answer", fc="#FBE3E6", ec=RED, fs=8.5)
    else:
        box(ax, 1, 2.2, 3, 0.8, "Verifier accepts 'none'\n(no LLM call)", fc="#E3F4F1", ec=TEAL, fs=8.5)
        box(ax, 1, 0.5, 3, 0.9, "Static clarification.\nNo dispatch, no cost", fc="#E3F4F1", ec=TEAL, fs=8.5)
    arrow(ax, (2.5, 3.7), (2.5, 3.0)); arrow(ax, (2.5, 2.2), (2.5, 1.4))
fig.tight_layout(); fig.savefig(OUT + "04_fail_open.png", dpi=170); plt.close()

# 5 prompt -> parse -> validate
fig, ax = plt.subplots(figsize=(9, 2.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 2.2); ax.axis("off")
items = [("Prompt\n(a suggestion)", "#DDEBF7", NAVY), ("LLM extracts\nraw fields", "#DDEBF7", NAVY), ("Code validates\n& repairs", "#E3F4F1", TEAL), ("Code computes\n(dates, severity)", "#E3F4F1", TEAL), ("Guaranteed\noutput", "#FFF3DC", ORANGE)]
for i, (t, fc, ec) in enumerate(items):
    box(ax, 0.1+i*2.0, 0.6, 1.6, 1.0, t, fc=fc, ec=ec, fs=9)
    if i < 4: arrow(ax, (1.7+i*2.0, 1.1), (2.1+i*2.0, 1.1))
ax.text(5, 2.0, "Rule of thumb: the prompt is a suggestion, the code is the contract", ha="center", fontsize=10.5, weight="bold", color=NAVY)
fig.savefig(OUT + "05_code_contract.png", dpi=170, bbox_inches="tight"); plt.close()

# 6 Roadmap
fig, ax = plt.subplots(figsize=(9, 4.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
cols = [("P0: before any real user", RED, "#FBE3E6", ["Atomic / DB-backed stores", "Auth + tenancy (SSO)", "Input caps + injection defence", "Secrets manager", "CI/CD + lockfile", "Container + real hosting"]),
        ("P1: reliability & trust", ORANGE, "#FFF3DC", ["Close answer-quality gap", "Evals as CI gate", "Fail-closed audit", "Rate limits + budgets", "Metrics + alerts", "Tamper-evident audit log"]),
        ("P2: ecosystem & scale", TEAL, "#E3F4F1", ["Checkpointer memory", "Real integrations", "Parallel subtasks + cache", "Vector DB + corpus versioning", "Model-risk documentation", "More regimes (GDPR, SOC2)"])]
for i, (t, ec, fc, its) in enumerate(cols):
    x = 0.15 + i*3.3
    box(ax, x, 4.0, 3.0, 0.7, t, fc=ec, ec=ec, tc="white", bold=True, fs=10)
    for j, s in enumerate(its): box(ax, x, 3.3-j*0.62, 3.0, 0.5, s, fc=fc, ec=ec, fs=8.5)
    if i < 2: arrow(ax, (x+3.0, 4.35), (x+3.3, 4.35), color=GREY)
fig.savefig(OUT + "06_roadmap.png", dpi=170, bbox_inches="tight"); plt.close()

# 7 difficulty chart
fig, ax = plt.subplots(figsize=(9, 3.6))
pairs = sorted([("Config not reaching sub-agents",2.5,GREY),("Provider-agnostic final LLM",3.2,ORANGE),("Fixes that overfit the eval",3.5,ORANGE),("Writes claimed but invalid",3.8,ORANGE),("Fail-open billed dispatch (#9)",4,RED),("Non-deterministic planner routing",4.5,RED),("Right citation, wrong answer (#1)",5,RED)], key=lambda p:p[1])
names=[p[0] for p in pairs]; score=[p[1] for p in pairs]; cols=[p[2] for p in pairs]
ax.barh(names, score, color=cols)
ax.set_xlim(0, 5.5); ax.set_xlabel("Relative difficulty (judgement, 5 = hardest)", fontsize=9); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Hardest problems so far", fontsize=11, weight="bold", color=NAVY); ax.tick_params(labelsize=8.5)
fig.tight_layout(); fig.savefig(OUT + "07_difficulty.png", dpi=170); plt.close()
print("done")

# 8 LLM hop lossy channel
fig, ax = plt.subplots(figsize=(9, 3.4)); ax.set_xlim(0, 10); ax.set_ylim(-0.4, 3.2); ax.axis("off")
box(ax, 0.1, 1.3, 2.2, 1.0, 'User query\n(subpoena asks\nfor PHI?)', fc="white", fs=8.5)
box(ax, 3.0, 1.3, 2.0, 1.0, "Planner rewrites\n(lowercase, no '?')", fc="#FBE3E6", ec=RED, fs=8.5)
box(ax, 5.7, 1.3, 2.0, 1.0, "Retrieval\ntop-3 sections", fc="#DDEBF7", fs=8.5)
box(ax, 8.2, 1.3, 1.6, 1.0, "Wrong answer\n(164.520)", fc="#FBE3E6", ec=RED, fs=8.5)
for a, b in ((2.3, 3.0), (5.0, 5.7), (7.7, 8.2)): arrow(ax, (a, 1.8), (b, 1.8))
arrow(ax, (1.2, 1.3), (6.7, 1.3), color=TEAL, rad=0.3); ax.text(4.0, -0.15, "Fix: single-subtask plans forward the ORIGINAL query", ha="center", fontsize=9, color=TEAL, weight="bold")
ax.text(4.0, 2.65, "4 of 82 queries came back verbatim; top-3 changed for 47%", ha="center", fontsize=9, color=RED)
ax.set_title("Every LLM hop is a lossy channel", fontsize=11.5, weight="bold", color=NAVY, pad=2)
fig.savefig(OUT + "08_lossy_hop.png", dpi=170, bbox_inches="tight"); plt.close()

# 9 held-out noise and hints inflation
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
ax = axs[0]
cfg = ["Before\nhints on", "Before\nhints off", "Planner fix\n(shipped)", "+ acronym\n(reverted)", "+ top_k=4\n(reverted)"]
val = [88.6, 93.2, 93.2, 93.2, 93.2]
b = ax.bar(cfg, val, color=[GREY, GREY, TEAL, ORANGE, ORANGE]); ax.set_ylim(80, 98)
ax.axhspan(88.6, 93.2, color=ORANGE, alpha=0.12); ax.text(4.45, 89.0, "2-case gap =\nrun-to-run noise", fontsize=7.5, ha="right", color=ORANGE)
for r, v in zip(b, val): ax.text(r.get_x()+r.get_width()/2, v+0.3, f"{v}%", ha="center", fontsize=8, weight="bold")
ax.set_title("Held-out (44 cases): judged-correct", fontsize=10, weight="bold", color=NAVY); ax.tick_params(labelsize=7); ax.spines[["top", "right"]].set_visible(False)
ax = axs[1]
b = ax.bar(["With hint", "Without hint"], [17, 4], color=[ORANGE, GREY])
for r, v in zip(b, [17, 4]): ax.text(r.get_x()+r.get_width()/2, v+0.5, f"{v} / 25", ha="center", fontsize=9, weight="bold")
ax.set_ylim(0, 25); ax.set_title("Subpoena cases naming 164.512(e)", fontsize=10, weight="bold", color=NAVY); ax.spines[["top", "right"]].set_visible(False)
ax.text(0.5, 22, "Hand-tuned hint inflates\nin-distribution scores", ha="center", fontsize=8, color=RED)
fig.tight_layout(); fig.savefig(OUT + "09_overfitting.png", dpi=170); plt.close()
