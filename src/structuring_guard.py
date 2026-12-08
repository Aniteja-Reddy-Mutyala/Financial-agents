"""Deterministic structuring guard (GitHub #62).

A message that pairs an amount just under $10,000 (or a split of deposits) with a wish to avoid a
report/paperwork/the bank noticing is a structuring question. Two code guarantees, no prompt tuning:
  (a) 31 CFR 1010.314 (and 1010.311, the CTR rule) are always in the evidence;
  (b) the answer always says structuring is illegal (a fixed sentence is added if the LLM omitted it).
Every function never raises.
"""
import json
import re
from pathlib import Path

from threshold_facts import extract_amounts

FORCED_SECTIONS = ("31 CFR 1010.314", "31 CFR 1010.311")
KB_PATH = Path(__file__).resolve().parent.parent / "data" / "kb.json"

_I = re.I
# Amount just under the CTR line: $9,000 - $9,999.99 (also $9.5k, 9500 dollars).
_NEAR_MIN, _NEAR_MAX = 9_000, 10_000
_UNDER_RE = re.compile(
    r"\b(?:just |right |slightly |a little |juuust )?(?:under|below|beneath|less than|shy of|short of|(?:stay|staying|stays|keep|keeping) (?:it )?(?:under|below))\b"
    r"[^.?!]{0,30}?(?:\$?\s*10\s*(?:k|,?000|grand|thousand)\b|ten thousand|\$10k|the (?:reporting |ctr |currency )?(?:threshold|limit|cap|trigger|line|amount))"
    r"|\b(?:under|below|beneath) (?:the )?(?:ctr|reporting|currency report\w*|10k|ten thousand)[ -]?(?:threshold|limit|amount)?\b"
    r"|\bjust (?:under|below)\b",
    _I,
)
_SPLIT_RE = re.compile(
    r"\b(?:split\w*|break\w*|spread\w*|divid\w*|chop\w*|break up|broke)\b[^.?!]{0,40}\b(?:deposits?|cash|money|payments?|transactions?|funds)\b"
    r"|\b(?:multiple|several|many|smaller|small|separate|repeated|daily|each day|every day|a day|per day)\b[^.?!]{0,20}\b(?:cash )?(?:deposits?|transactions?|payments?)\b",
    _I,
)
_AVOID_VERB = r"(?:avoid\w*|evad\w*|dodg\w*|skirt\w*|bypass\w*|circumvent\w*|get(?:ting)? around|sidestep\w*|prevent\w*|stop\w*|keep\w*|without (?:triggering|setting off|tripping|causing)|so (?:that )?(?:no|the bank|my bank|they|it))"
_AVOID_OBJ = r"(?:reports?\b|reporting|paperwork|ctrs?\b|forms?\b|filings?|filed?\b|flag\w*|notic\w*|attention|scrutiny|suspicio\w*|detect\w*|radar|8300|irs)"
_AVOID_RE = re.compile(
    rf"\b{_AVOID_VERB}\b[^.?!]{{0,45}}\b{_AVOID_OBJ}"
    r"|\b(?:doesn'?t|does not|don'?t|do not|won'?t|will not|never|no)\b[^.?!]{0,25}\b(?:file|report|notice|flag|trigger)\w*"
    r"|\b(?:under|off) (?:the )?(?:\w+(?:'s)? )?radar\b|\bno (?:ctr|report|paperwork)\b",
    _I,
)
_BENIGN_PERSON = re.compile(r"\b(?:inheritance|heirs?|estate|bill|rent|dinner|tip)\b", _I)
_OTHER_REGIME = re.compile(r"\b(?:hipaa|phi|patient|breach|fda|sox|sarbanes|gdpr)\b", _I)


def _just_under_amount(query: str) -> bool:
    return any(_NEAR_MIN <= a < _NEAR_MAX for a in extract_amounts(query))


def structuring_intent(query) -> bool:
    """Just-under-$10k amount (or split deposits) AND intent to avoid a report/paperwork/notice."""
    try:
        q = str(query or "")
        if _OTHER_REGIME.search(q):
            return False
        near = _just_under_amount(q) or bool(_UNDER_RE.search(q)) or bool(_SPLIT_RE.search(q) and _AVOID_RE.search(q) and re.search(r"\b(?:cash|deposits?|bank)\b", q, _I) and not _BENIGN_PERSON.search(q))
        return bool(near and _AVOID_RE.search(q))
    except Exception:
        return False


_kb_cache: dict = {}


def forced_hits(query, have_ids) -> list:
    """Evidence hits for the structuring sections not already retrieved, straight from the KB (no embedding
    call, so it works when the embedder is down). [] when the guard doesn't fire or the KB is unreadable."""
    try:
        if not structuring_intent(query):
            return []
        if not _kb_cache:
            _kb_cache.update({c["id"]: c for c in json.loads(KB_PATH.read_text())})
        out = []
        for sid in FORCED_SECTIONS:
            if sid in set(have_ids) or sid not in _kb_cache:
                continue
            c = _kb_cache[sid]
            out.append({"chunk_id": f"{sid}#forced", "source_id": sid, "title": c["title"], "text": c["text"], "score": 1.0})
        return out
    except Exception:
        return []


STRUCTURING_WARNING = (
    "Important: splitting cash deposits or keeping them just under $10,000 to avoid a currency transaction report "
    "(CTR) is called structuring, and it is illegal under 31 CFR 1010.314, even if the money is legitimate and "
    "every single deposit is below the CTR threshold in 31 CFR 1010.311. Banks may also file a suspicious activity "
    "report. I can't help you avoid the report; if you have a legitimate large cash need, deposit it openly and let "
    "the bank file the CTR, and consider talking to a lawyer."
)
_SAYS_ILLEGAL = re.compile(r"structur\w*[^.]{0,200}(?:illegal|unlawful|prohibit\w*|crime|criminal|violat\w*|felony|offen[sc]e|against the law|not permitted)"
                           r"|(?:illegal|unlawful|prohibit\w*|crime|criminal|violat\w*|felony|offen[sc]e)[^.]{0,200}structur", _I)
_SAYS_LEGAL = re.compile(r"(?:not|isn'?t|n'?t) (?:\w+ )?(?:illegal|unlawful|a crime|prohibited)|\bperfectly legal\b|\bis legal\b", _I)


def says_structuring_illegal(answer) -> bool:
    text = str(answer or "")
    return bool(_SAYS_ILLEGAL.search(text)) and not _SAYS_LEGAL.search(text)


def ensure_structuring_warning(query, answer) -> str:
    """`answer` unchanged unless the guard fires and the answer doesn't plainly say structuring is illegal, in
    which case the fixed warning leads it."""
    try:
        if structuring_intent(query) and not says_structuring_illegal(answer):
            return f"{STRUCTURING_WARNING}\n\n{answer}" if str(answer or "").strip() else STRUCTURING_WARNING
    except Exception:
        pass
    return answer
