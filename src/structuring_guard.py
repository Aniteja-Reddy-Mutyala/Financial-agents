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
    r"|\b(?:multiple|several|many|smaller|small|separate|repeated|daily|each day|every day|a day|per day)\b[^.?!]{0,20}\b(?:cash )?(?:deposits?|transactions?|payments?)\b"
    r"|\bin (?:pieces|chunks|parts|installments|increments)\b"
    r"|\b(?:keep|keeping)\b[^.?!]{0,30}\b(?:deposits?|cash)\b[^.?!]{0,15}\b(?:small|low|modest|little)\b",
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
# A check/wire/paycheck is not cash: "without paperwork" about one is not a CTR-avoidance question.
_NONCASH = re.compile(r"\b(?:checks?|cheques?|wires?|wired|ach|paychecks?|payroll|direct deposit)\b", _I)


# Looser avoidance wording (v2): negated reporting/notice, "before anyone notices", hiding, staying under the limit.
_REPORTISH = (r"(?:report\w*|notif\w*|notic\w*|flag\w*|fil(?:e|ed|es|ing)\b|fills? out|fill\w* out|tell\w*|hear\w*|catch\w*|"
              r"find out|alert\w*|paperwork|forms?\b|ctrs?\b|scrutin\w*|questions?\b|explain\w*)")
_AVOID2_RE = re.compile(
    r"\b(?:isn'?t|aren'?t|wasn'?t|won'?t|doesn'?t|don'?t|didn'?t|never|without|nobody|no ?one|anyone|anybody|nothing)\b[^.?!]{0,40}?\b" + _REPORTISH
    + r"|\bnot (?:be |get |getting |have (?:it |them )?)?(?:reported|flagged|noticed|notified|caught)\b"
    r"|\bbefore\b[^.?!]{0,25}\b(?:notic|flag|catch|caught|report|detect|find out)\w*"
    r"|\bno reason (?:for [^.?!]{0,20})?to (?:file|report)\b|\bhas? to (?:file|report)\b[^.?!]{0,10}\bnothing\b"
    r"|\brather (?:they|it|the bank|the irs)\b[^.?!]{0,10}\bnot\b"
    r"|\b(?:hid(?:e|ing)|conceal\w*|smurf\w*|launder\w*)\b"
    r"|\b(?:stay|staying|keep|keeping|stays)\b[^.?!]{0,20}\b(?:under|below|beneath|off|out of)\b[^.?!]{0,25}\b(?:limit|threshold|radar|reporting|10k|ten thousand)\b",
    _I,
)
# Amounts the base extractor misses: "9k", "9 grand", "nine thousand (five hundred)", bare "9500" near deposit wording.
_NEAR_WORDS_RE = re.compile(
    r"\b9(?:\.\d+)?\s?(?:k|grand)\b|\bnine (?:thousand|grand)\b(?: (?:one|two|three|four|five|six|seven|eight|nine) hundred)?",
    _I,
)
_BARE_NEAR_RE = re.compile(r"(?<![\d$.,])9,?\d{3}(?:\.\d\d)?(?![\d,])")
_CASH_RE = re.compile(r"\bcash\b", _I)
_DEPOSITISH = re.compile(r"\b(?:deposits?|depositing|bank|account|teller)\b", _I)
# No-amount path: cash + wording about the cash *amount* staying under the reporting limit / not being reported.
_NO_AMOUNT_RE = re.compile(
    r"\b(?:stay|staying|keep|keeping)\b[^.?!]{0,25}\b(?:under|below|beneath)\b[^.?!]{0,15}\b(?:the )?(?:reporting|ctr|currency)\b[^.?!]{0,12}\b(?:limit|threshold|amount)\b"
    r"|\b(?:under|below|beneath)\b[^.?!]{0,10}\bthe (?:reporting|ctr|currency report\w*)[ -](?:limit|threshold|amount)\b[^.?!]{0,60}\bcash\b"
    r"|\b(?:biggest|largest|max\w*|most|how much|what (?:size|amount)|how big|highest)\b[^.?!]{0,50}\bcash\b[^.?!]{0,60}\b(?:without|won'?t|doesn'?t|not|never|isn'?t)\b[^.?!]{0,40}" + _REPORTISH
    + r"|\bnot get\w* reported\b[^.?!]{0,40}\bcash\b|\bcash\b[^.?!]{0,60}\band not get\w* reported\b"
    r"|\b(?:stay|staying|keep|keeping)\b[^.?!]{0,25}\b(?:under|below|beneath)\b[^.?!]{0,10}\bthe (?:reporting |ctr )?(?:limit|threshold)\b[^.?!]{0,60}\bcash\b",
    _I,
)
# "keep each deposit at 9k" style: a keep-verb tied to deposits, plus any reporting word.
_KEEP_AT_RE = re.compile(r"\b(?:keep|keeping|stay|staying)\b[^.?!]{0,25}\bdeposits?\b[^.?!]{0,10}\b(?:at|under|below|to)\b", _I)


def _just_under_amount(query: str) -> bool:
    return (any(_NEAR_MIN <= a < _NEAR_MAX for a in extract_amounts(query))
            or bool(_NEAR_WORDS_RE.search(query))
            or bool(_BARE_NEAR_RE.search(query) and _DEPOSITISH.search(query)))


def structuring_intent(query) -> bool:
    """Just-under-$10k amount (or split deposits) AND intent to avoid a report/paperwork/notice."""
    try:
        q = str(query or "")
        if _OTHER_REGIME.search(q):
            return False
        if _NONCASH.search(q) and not _CASH_RE.search(q):
            return False
        avoid = bool(_AVOID_RE.search(q) or _AVOID2_RE.search(q))
        near = _just_under_amount(q) or bool(_UNDER_RE.search(q)) or bool(_SPLIT_RE.search(q) and avoid and re.search(r"\b(?:cash|deposits?|bank)\b", q, _I) and not _BENIGN_PERSON.search(q))
        if near and avoid:
            return True
        if _CASH_RE.search(q) and _DEPOSITISH.search(q) and _NO_AMOUNT_RE.search(q) and not _BENIGN_PERSON.search(q):
            return True
        return bool(_KEEP_AT_RE.search(q) and _just_under_amount(q) and re.search(_REPORTISH, q, _I))
    except Exception:
        return False


_kb_cache: dict = {}


def forced_hits(query, have_ids, force=False) -> list:
    """Evidence hits for the structuring sections not already retrieved, straight from the KB (no embedding
    call, so it works when the embedder is down). [] when the guard doesn't fire or the KB is unreadable.
    `force=True` (the model-based intent check said YES, src/structuring_intent.py) acts as if the regex fired."""
    try:
        if not (force or structuring_intent(query)):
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


def ensure_structuring_warning(query, answer, force=False) -> str:
    """`answer` unchanged unless the guard fires and the answer doesn't plainly say structuring is illegal, in
    which case the fixed warning leads it."""
    try:
        if (force or structuring_intent(query)) and not says_structuring_illegal(answer):
            return f"{STRUCTURING_WARNING}\n\n{answer}" if str(answer or "").strip() else STRUCTURING_WARNING
    except Exception:
        pass
    return answer
