#!/usr/bin/env python3
"""PreToolUse hook for the daily-learnings subagent: refuse any write to Claude
memory or CLAUDE.md files. Exit 2 blocks the tool call (stderr is shown to the
agent). Reads stay allowed. The Bash check is best-effort (pattern based)."""
import json, os, re, sys

HOME = os.path.expanduser("~")

def protected(path: str) -> bool:
    p = os.path.realpath(os.path.expanduser(path))
    if os.path.basename(p) == "CLAUDE.md":
        return True
    if p.startswith(os.path.join(HOME, ".claude", "projects") + os.sep) and (os.sep + "memory" + os.sep) in p + os.sep:
        return True
    return False

WRITE_TOKENS = re.compile(
    r"(>|\btee\b|\brm\b|\bmv\b|\bcp\b|\bsed\s+-i|\bperl\s+-i|\btruncate\b|\bdd\b|\binstall\b|\bln\b|\bchmod\b|"
    r"\bwrite|open\(|\bsponge\b|\bed\b)")
MENTIONS = re.compile(r"(CLAUDE\.md|\.claude/projects/[^ ]*/memory|/memory/|MEMORY\.md)")

def block(reason: str):
    print(f"BLOCKED: {reason} The daily-learnings agent may read memory but never change it. "
          "Suggest a 'Memory candidate' line in the daily file instead.", file=sys.stderr)
    sys.exit(2)

try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(0)  # unreadable input: do not interfere

tool = data.get("tool_name", "")
inp = data.get("tool_input", {}) or {}

if tool in ("Write", "Edit", "NotebookEdit"):
    path = inp.get("file_path") or inp.get("notebook_path") or ""
    if path and protected(path):
        block(f"{tool} to a memory/CLAUDE.md file ({path}).")
elif tool == "Bash":
    cmd = inp.get("command", "")
    cleaned = re.sub(r"\d*>&\d+|\d*>\s*/dev/null", "", cmd)
    if MENTIONS.search(cleaned) and WRITE_TOKENS.search(cleaned):
        block("a Bash command that mentions memory/CLAUDE.md and looks like a write.")
sys.exit(0)
