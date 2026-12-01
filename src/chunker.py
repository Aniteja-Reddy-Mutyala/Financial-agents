"""Structure-aware chunking of CFR sections.

A section record from parse_ecfr.py carries `paragraphs`: one entry per
eCFR <P>, each with the paragraph markers/captions it starts with
(`marks`, e.g. [["e", "Standard: Disclosures for judicial and
administrative proceedings"], ["1", "Permitted disclosures"]]). This module
packs those paragraphs into chunks along paragraph boundaries and gives every
chunk a heading breadcrumb ("45 CFR 164.512 — <title> — (e) Standard: ... >
(1) Permitted disclosures"), which is prepended to the text that gets
embedded and shown to the LLM. Generic: no domain/section-specific logic.

Limits (see README): captions exist only where the CFR XML italicizes them
(e.g. "(e) Standard: ..."), so deep paragraphs such as "(i)"/"(ii)" appear in
a breadcrumb as bare markers; paragraph nesting is inferred from marker
shape ((a) -> (1) -> (i) -> (A) -> (1)), with (i)/(v)/(x) disambiguated
letter-vs-roman by sequence.
"""
import re

MAX_WORDS = 150  # pack whole paragraphs until adding one would exceed this
MIN_WORDS = 50  # don't break at a top-level paragraph before this many words
SPLIT_WORDS = 120  # window for a single paragraph longer than MAX_WORDS
SPLIT_OVERLAP = 30
MAX_CAPTION_WORDS = 15  # longer italic text is a phrase, not a caption

_ROMAN_RE = re.compile(r"^(?=[ivxlc])(x{0,3})(ix|iv|v?i{0,3})$")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.;:])\s+")

# nesting depth by marker kind: (a)=0, (1)=1, (i)=2, (A)=3, (1) under (A)=4
_LETTER, _DIGIT, _ROMAN, _UPPER, _DIGIT2 = range(5)


def _is_roman(marker, last_at_level):
    """Roman numeral vs. letter for a lowercase marker. i/v/x are ambiguous:
    (i) follows (h) as a letter else starts a roman list; (v)/(x) are roman
    only right after (iv)/(ix)."""
    if marker.isupper() or not _ROMAN_RE.match(marker):
        return False
    if marker == "i":
        return last_at_level.get(_LETTER) != "h"
    if marker == "v":
        return last_at_level.get(_ROMAN) == "iv"
    if marker == "x":
        return last_at_level.get(_ROMAN) == "ix"
    return True


def _level(marker, stack):
    last = {lvl: m for lvl, m, _ in stack}
    if marker.isdigit():
        under_upper = _UPPER in last
        # a "(1)" under an (A) item is depth 4, but a "(2)" after (A)'s
        # siblings is the next depth-1 paragraph — decided by continuity
        if under_upper and (
            (_DIGIT2 not in last and marker == "1")
            or (_DIGIT2 in last and last[_DIGIT2].isdigit() and int(marker) == int(last[_DIGIT2]) + 1)
        ):
            return _DIGIT2
        return _DIGIT
    if marker.isupper():
        return _UPPER
    return _ROMAN if _is_roman(marker, last) else _LETTER


def paragraph_paths(paragraphs):
    """For each paragraph, (first_level, path): `first_level` is the depth of
    its first marker (9 if unmarked) and `path` the nesting path
    [(marker, caption), ...] in force after its markers. Unmarked paragraphs
    inherit the previous path (continuations/intros)."""
    stack = []  # [(level, marker, caption)]
    out = []
    for para in paragraphs:
        first_level = 9
        for marker, caption in para.get("marks", []):
            lvl = _level(marker, stack)
            first_level = min(first_level, lvl)
            stack = [s for s in stack if s[0] < lvl]
            if len(caption.split()) > MAX_CAPTION_WORDS:
                caption = ""
            stack.append((lvl, marker, caption))
        out.append((first_level, [(m, c) for _, m, c in stack]))
    return out


def _fmt_path(path):
    return " > ".join(f"({m}) {c}".rstrip() for m, c in path)


def _common_prefix(paths):
    prefix = []
    for items in zip(*paths):
        if all(i[0] == items[0][0] for i in items):
            prefix.append(items[0])
        else:
            break
    return prefix


def _split_long(text, size=SPLIT_WORDS, overlap=SPLIT_OVERLAP):
    """Sentence-aware windows for one paragraph longer than MAX_WORDS."""
    sents = [s for s in _SENTENCE_BOUNDARY_RE.split(text.strip()) if s]
    sw = [s.split() for s in sents]
    n, i = len(sents), 0
    while i < n:
        start, cur, cur_len = i, [], 0
        while i < n and (cur_len == 0 or cur_len + len(sw[i]) <= size):
            cur.append(sents[i])
            cur_len += len(sw[i])
            i += 1
        yield " ".join(cur)
        if i >= n:
            break
        ow, back, j = 0, 0, i - 1
        while j > start and ow < overlap:
            ow += len(sw[j])
            back += 1
            j -= 1
        i -= back


def structure_chunks(record):
    """Yield (heading, text) for each chunk of a section record that has
    `paragraphs`. heading = "<id> — <title>[ — <breadcrumb>]"."""
    paras = record["paragraphs"]
    paths = paragraph_paths(paras)
    title = re.sub(r"^§\s*[\d.]+\s*", "", record["title"]).rstrip(" .")  # "§ 164.512 Foo." -> "Foo"
    base = f"{record['id']} — {title}"
    cur = []  # [(text, path)]
    cur_words = 0

    def heading(items):
        # shared nesting path of the chunk's paragraphs; if they share none
        # (small paragraphs from different top-level items), the first one's
        first = items[0][1]
        path = _common_prefix([p for _, p in items]) or first
        # a captionless "(a)" directly followed by "(1) Standard: Access
        # control" in the first paragraph: keep the first paragraph's
        # captioned continuation so the breadcrumb names the standard
        for m, c in first[len(path):]:
            if not c:
                break
            path = path + [(m, c)]
        crumb = _fmt_path(path)
        return f"{base} — {crumb}" if crumb else base

    def flush():
        nonlocal cur, cur_words
        if cur:
            yield heading(cur), " ".join(t for t, _ in cur)
        cur, cur_words = [], 0

    for para, (first_level, path) in zip(paras, paths):
        text, words = para["text"], len(para["text"].split())
        if words > MAX_WORDS:
            yield from flush()
            for piece in _split_long(text):
                yield heading([(piece, path)]), piece
            continue
        if cur and (
            cur_words + words > MAX_WORDS
            or first_level == _LETTER  # (a), (b)... always start a new chunk
            or (first_level == _DIGIT and cur_words >= MIN_WORDS)
        ):
            yield from flush()
        cur.append((text, path))
        cur_words += words
    yield from flush()
