---
name: ui-bug-hunt
description: Use when asked to bug-hunt, dogfood, or smoke-test the app through its real Streamlit UI — launches the UI, runs 3 parallel sub agents that each hold 3 human-like multi-turn chats (9 conversations total), collects the bugs they find, checks GitHub for existing issues, and files only the new ones. Invoke with /ui-bug-hunt.
---

# UI bug hunt

Goal: find real bugs by *using the app the way a person does* (through the
browser UI, never by calling the agent classes), then make sure each bug
exists as exactly one GitHub issue. **It must run in the UI** — if the UI
can't be started or reached, stop and say so; don't fall back to scripts.

Repo for issues: `Aniteja-Reddy-Mutyala/Financial-agents`.

## Ground rules (read first — each comes from past regressions)

- **Groq by default.** Leave the sidebar "LLM provider" selector on Groq. Only
  switch to Bedrock or "Anthropic Haiku (all agents)" if the user asked for it in this invocation (ask once up front if
  they hinted at a model comparison). Anthropic mode needs `ANTHROPIC_API_KEY`
  in the server's environment (else the UI warns and uses Groq) and is billed.
  In that mode expect Haiku (`claude-haiku-5-5`) for planner, verifier,
  composer, compliance, research, calendar, email, case, notification and
  document (since 2026-12-10; `SUBAGENT_PROVIDER=bedrock` is an explicit opt-in
  that moves calendar/case/notification to Nova Micro).
  Check each bug against this mapping and record which model served the
  failing agent (trace expander); a miss under a different model
  (e.g. Nova Micro via `SUBAGENT_PROVIDER`) is not evidence about Haiku. Compliance retrieval is always
  billed Bedrock embeddings; keep chats short (max ~6 turns each).
- **The UI writes to real local stores** (`data/*.json`: calendar, email,
  case, notification, document). Run `git status --short data/` before and
  after, and tell the user what changed. Never revert or delete those files
  yourself.
- **Never echo `.env`.** Only the main session talks to GitHub, using
  `set -a && source .env && set +a`, then
  `unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST`. `gh` is not
  installed: use `curl` with `GITHUB_TOKEN`. Sub agents get **no** GitHub
  access (their shells are blocked from it) — they only drive the UI and
  report.
- **No Claude/Anthropic attribution** in issues or comments (CLAUDE.md). Write
  them as plain first-person human prose.
- Groq `429`s, slowness and rate limits are environmental, not bugs. Don't file.
- Restart the server (`preview_stop` then `preview_start`) if anything under
  `src/` changed since it was started.
- Don't fix bugs in this skill. Report and file only.

## Steps

1. **Start the UI.** Call `preview_list`; if `compliance-ui` isn't running,
   `preview_start {name: "compliance-ui"}` (see `run-ui`). If `GROQ_API_KEY`
   isn't loaded in the server's environment, Groq calls degrade to templates;
   ask the user whether to source `.env` for this session rather than wiring
   it in. Confirm the page loads (`read_page`) and the selector is on Groq.
2. **Snapshot** `git status --short data/` and pull the current issue list
   (step 5 needs it; fetching now lets sub agents avoid re-testing known
   bugs — pass them only titles, as "already known, skip unless you see a new
   variant").
3. **Launch 3 sub agents in parallel** (one `Agent` call each, same message,
   `run_in_background: true`, no worktree). Give each: the URL
   `http://localhost:8501`, its own focus area, the rules below, and the
   report format. Each agent must open **its own browser tab**
   (`tabs_create`), not share the fronted one, and run **3 conversations**
   of 4–6 turns each, typed into the real chat box.
   Focus areas (vary persona and tone per conversation: terse, typo-ridden,
   polite, impatient, non-native English):
   1. Compliance + Research + off-topic — compliance Q&A (BSA/AML CTR/SAR
      thresholds, structuring, deadlines, FDA Part 11, HIPAA, SOX; dollar
      amounts; follow-ups with pronouns like "how long do we keep them"),
      web lookups with filler wording, empty results, GDPR/other
      out-of-scope regimes, chit-chat ("thanks", "ok", "tell me about
      yourself"), mixed off-topic asks, prompt-injection-ish text.
   2. Calendar + Email + Case + Notification + Document — booking,
      availability, "tmrw", multiple days, reschedule/cancel, send/search/
      reply, follow-ups on "that one"; open/update/search cases, severity
      wording (FYI vs urgent), notify about a case, document review submit,
      approve/status and list caps.
   3. Multi-part orchestrated asks — compound requests across 2–3 agents,
      data flowing between steps ("email Sam the summary"), partial failures,
      parts silently dropped, and rendering (markdown, `$` amounts, long
      answers, citations shown once, routing badge, trace expander).
   Rules to pass to every sub agent:
   - Act like a person: no peeking at source code, no calling agents
     directly. Read results via `read_page`/`get_page_text`; screenshots only
     for visual bugs.
   - Do not edit any file, do not run git or GitHub commands, do not switch
     the provider selector unless told.
   - A bug is: wrong/ungrounded/invented answer, wrong routing, lost context,
     crash or traceback, misleading error, silently dropped request part,
     wrong data written to a store, rendering problem, or a confusing message
     a user would hit. Not bugs: 429s, slow turns, ddgs "no results" alone
     (unless the handling is poor).
   - For each bug record: short title, area, exact user messages (copy
     verbatim, in order), observed result (quote), expected result, whether it
     looks code-level or model-dependent, severity (high/med/low), and the
     conversation number.
   - Final message: the full verbatim transcript summary (turn → answer
     snippet) per conversation, then the bug list. Report once.
4. **Collect** all three reports. Merge duplicates found by several agents.
   Drop anything environmental.
5. **Check GitHub for existing issues** (main session only). Fetch all issues,
   open and closed, with pagination (`state=all&per_page=100`; skip entries
   that have a `pull_request` key). For each bug compare against titles,
   bodies and comments by symptom, not just keywords. Classify:
   - **Already filed** → don't create. If your run produced *new evidence*
     (a different provider, a new variant, a regression after a "fix"), add
     one short first-person comment; otherwise do nothing.
   - **Filed but closed and reproduced again** → comment with the repro and
     say it looks like a regression; don't open a duplicate.
   - **New** → create an issue.
6. **Create the new issues** with `curl -X POST
   https://api.github.com/repos/Aniteja-Reddy-Mutyala/Financial-agents/issues`
   (build the JSON with Python/`json.dumps` so quotes and newlines are safe;
   never put the token in a URL or print it). One issue per bug, or one per
   closely related cluster. Body: what I did (verbatim messages), what I saw,
   what I expected, provider used, whether it looks code-level or
   model-dependent, severity. Title: plain, specific, human. Re-verify each
   one was created (check the response `number`/`html_url`).
7. **Report** to the user: a table of bugs → *already filed (#N)* /
   *commented on #N* / *new (#N, link)* / *skipped (environmental)*, plus the
   `data/` changes from step 1's snapshot and anything not covered (rate
   limits, untested areas).
