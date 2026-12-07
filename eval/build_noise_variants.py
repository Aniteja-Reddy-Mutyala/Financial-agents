"""Build eval/routing_noise_variants.json: one deterministic noisy variant
per query of the frozen realistic and fresh routing sets.

Offline, no network, no LLM. Labels (accepted/expected/stratum) are copied
from the source untouched; only `query` changes. Numbers, case ids, dates
and email addresses are never modified. Queries of 3 words or fewer are
kept as-is with noise_kind 'none'.

Run: python3 eval/build_noise_variants.py
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
SEED = 1234
SOURCES = ["routing_realistic_set.json", "routing_fresh_set.json"]
OUT_NAME = "routing_noise_variants.json"
KINDS = ["typo", "swap", "dropdouble", "lower_nopunct", "voice", "whitespace", "heavy"]
MIN_WORDS = 4  # queries with <= 3 words are left alone

ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
NEIGHBOURS = {}
for r, row in enumerate(ROWS):
    for c, ch in enumerate(row):
        n = []
        if c > 0:
            n.append(row[c - 1])
        if c < len(row) - 1:
            n.append(row[c + 1])
        for rr in (r - 1, r + 1):
            if 0 <= rr < len(ROWS):
                for cc in (c, c + 1 if rr < r else c - 1):
                    if 0 <= cc < len(ROWS[rr]):
                        n.append(ROWS[rr][cc])
        NEIGHBOURS[ch] = sorted(set(n))

FILLERS = ["um", "uh", "so um", "uh okay", "um so", "okay so"]
MONTHS_DAYS = {
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "january", "february", "march", "april", "june", "july", "august", "september", "october",
    "november", "december", "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}
PUNCT = ",.;:!?\"'()"


def is_protected(tok: str) -> bool:
    """Tokens that must never be touched: anything with a digit (numbers,
    case ids, dates, times), an @ (email), a slash/URL, or a month/weekday."""
    if any(ch.isdigit() for ch in tok) or "@" in tok or "/" in tok or "://" in tok:
        return True
    return tok.strip(PUNCT + "-").lower() in MONTHS_DAYS


def _tokens(q: str):
    return q.split(" ")


def _editable_positions(toks):
    """(token_index, char_index) of alphabetic chars in unprotected tokens."""
    out = []
    for i, t in enumerate(toks):
        if is_protected(t):
            continue
        out += [(i, j) for j, ch in enumerate(t) if ch.isalpha() and ch.isascii()]
    return out


def apply_typos(q, rng, n=None):
    toks = _tokens(q)
    pos = _editable_positions(toks)
    if not pos:
        return q
    n = n or rng.randint(1, 3)
    for i, j in rng.sample(pos, min(n, len(pos))):
        t = toks[i]
        ch = t[j]
        nb = NEIGHBOURS.get(ch.lower())
        if not nb:
            continue
        new = rng.choice(nb)
        toks[i] = t[:j] + (new.upper() if ch.isupper() else new) + t[j + 1:]
    return " ".join(toks)


def apply_swap(q, rng):
    toks = _tokens(q)
    cands = []
    for i, t in enumerate(toks):
        if is_protected(t):
            continue
        for j in range(len(t) - 1):
            if t[j].isalpha() and t[j + 1].isalpha() and t[j].lower() != t[j + 1].lower():
                cands.append((i, j))
    if not cands:
        return q
    i, j = rng.choice(cands)
    t = toks[i]
    toks[i] = t[:j] + t[j + 1] + t[j] + t[j + 2:]
    return " ".join(toks)


def apply_dropdouble(q, rng):
    toks = _tokens(q)
    cands = [(i, j) for i, j in _editable_positions(toks) if len(toks[i]) >= 4]
    if not cands:
        return q
    for _ in range(rng.randint(1, 2)):
        i, j = rng.choice(cands)
        t = toks[i]
        if j >= len(t):
            continue
        toks[i] = t[:j] + t[j] + t[j:] if rng.random() < 0.5 else t[:j] + t[j + 1:]
    return " ".join(toks)


def apply_lower_nopunct(q, rng=None):
    out = []
    for t in _tokens(q):
        if is_protected(t):
            out.append(t)
        else:
            out.append("".join(ch for ch in t.lower() if ch not in PUNCT))
    return " ".join(x for x in out if x != "")


def apply_voice(q, rng):
    toks = _tokens(apply_lower_nopunct(q))
    cands = [i for i, t in enumerate(toks) if not is_protected(t) and t.isalpha() and len(t) <= 8]
    if cands:
        i = rng.choice(cands)
        toks.insert(i, toks[i])
    return rng.choice(FILLERS) + " " + " ".join(toks)


def apply_whitespace(q, rng):
    toks = _tokens(q)
    for _ in range(rng.randint(2, 4)):
        i = rng.randrange(len(toks))
        toks[i] = toks[i] + " " * rng.randint(1, 3)
    out = " ".join(toks)
    if rng.random() < 0.5:
        out = " " * rng.randint(1, 2) + out
    return out


def apply_heavy(q, rng):
    q = apply_lower_nopunct(q)
    q = apply_typos(q, rng, rng.randint(2, 3))
    q = apply_swap(q, rng)
    q = apply_dropdouble(q, rng)
    return apply_whitespace(q, rng)


FUNCS = {
    "typo": apply_typos,
    "swap": apply_swap,
    "dropdouble": apply_dropdouble,
    "lower_nopunct": lambda q, rng: apply_lower_nopunct(q),
    "voice": apply_voice,
    "whitespace": apply_whitespace,
    "heavy": apply_heavy,
}


def noisify(query, kind, rng, retries=30):
    """Return (variant, kind_used); variant always differs from query unless
    nothing worked, in which case (query, 'none')."""
    order = [kind] + [k for k in KINDS if k != kind]
    for k in order:
        for _ in range(retries if k == kind else 5):
            v = FUNCS[k](query, rng)
            if v != query:
                return v, k
    return query, "none"


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(eval_dir: Path = EVAL_DIR) -> dict:
    items, fps = [], {}
    idx = 0
    for fname in SOURCES:
        path = eval_dir / fname
        fps[fname] = fingerprint(path)
        for src in json.loads(path.read_text())["items"]:
            q = src["query"]
            rng = random.Random(f"{SEED}:{fname}:{src['id']}")
            if len(q.split()) < MIN_WORDS:
                variant, used = q, "none"
            else:
                variant, used = noisify(q, KINDS[idx % len(KINDS)], rng)
                idx += 1
            item = {k: v for k, v in src.items() if k != "query"}
            item.update(
                id=f"n_{src['id']}", query=variant, source_id=src["id"],
                source_file=fname, noise_kind=used,
            )
            items.append(item)
    items_hash = hashlib.sha256(
        json.dumps(items, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    counts = {}
    for it in items:
        counts[it["noise_kind"]] = counts.get(it["noise_kind"], 0) + 1
    meta = {
        "generator": "eval/build_noise_variants.py",
        "seed": SEED, "n": len(items), "noise_kind_counts": counts,
        "items_sha256": items_hash, "source_sha256": fps,
        "note": "Labels (accepted/expected/stratum) copied unchanged from the source items; only the query text is perturbed. Digits, emails, dates, month/weekday names untouched; queries of <=3 words kept as noise_kind 'none'.",
    }
    return {"meta": meta, "items": items}


if __name__ == "__main__":
    out = build()
    (EVAL_DIR / OUT_NAME).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out["meta"]["noise_kind_counts"], indent=1))
    print("wrote", EVAL_DIR / OUT_NAME, file=sys.stderr)
