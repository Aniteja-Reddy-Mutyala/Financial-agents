"""Parse eCFR part/section XML (any title) into flat section records.

Raw files are named `title<N>_<label>.xml` so the CFR title number (which
eCFR bulk XML doesn't repeat on every section) can be recovered from the
filename. Each file's root is either a whole PART (DIV5, containing many
DIV8 SECTIONs) or a hand-merged bag of individually-fetched DIV8 SECTIONs
(see data/raw/title17_sox.xml) — both shapes work the same way below since
`Element.iter("DIV8")` finds every SECTION regardless of nesting depth.
"""
import html
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "kb.json"

_FILENAME_RE = re.compile(r"^title(\d+)_")


def text_of(elem):
    return "".join(elem.itertext())


def clean(s):
    s = re.sub(r"\s+", " ", s or "").strip()
    return s


# Leading paragraph markers of an eCFR <P>, each optionally followed by an
# italic <I> caption, e.g. "(e) <I>Standard: Disclosures for ...</I>—(1)
# <I>Permitted disclosures.</I> text". Lowercase markers are restricted to
# 1-2 letters or roman numerals so a parenthetical like "(and)" is not one.
_MARK_RE = re.compile(
    r"\(([a-z]{1,2}|[ivxlc]+|[A-Z]|\d{1,3})\)\s*(?:<I>(.*?)</I>)?\s*(?:\u2014)?\s*"
)


def paragraph_marks(elem):
    """[[marker, caption], ...] for the run of paragraph markers a <P>
    starts with ([] if none). Captions come from the XML's own <I> italics
    (only present where the CFR text has them — e.g. "(e) Standard: ..."
    has one, a bare "(i) In response to an order..." does not -> "")."""
    xml = ET.tostring(elem, encoding="unicode")
    xml = re.sub(r"^<\w+[^>]*>", "", xml.strip(), count=1)
    marks, pos = [], 0
    while True:
        m = _MARK_RE.match(xml, pos)
        if not m:
            break
        cap = clean(html.unescape(re.sub(r"<[^>]+>", "", m.group(2) or ""))).rstrip(".")
        marks.append([m.group(1), cap])
        pos = m.end()
    return marks


def parse_part(xml_path, with_paragraphs=False):
    match = _FILENAME_RE.match(xml_path.name)
    if not match:
        raise ValueError(
            f"{xml_path.name}: expected filename like 'title<N>_<label>.xml' "
            "so the CFR title number can be recovered"
        )
    cfr_title = match.group(1)

    tree = ET.parse(xml_path)
    root = tree.getroot()
    part_citation = root.attrib.get("N", "")
    records = []
    for sec in root.iter("DIV8"):  # DIV8 = SECTION level in eCFR bulk XML
        if sec.attrib.get("TYPE") != "SECTION":
            continue
        sec_num = sec.attrib.get("N", "")
        head_elem = sec.find("HEAD")
        heading = clean(text_of(head_elem)) if head_elem is not None else ""
        body_parts, paragraphs = [], []
        for child in sec:
            if child.tag == "HEAD":
                continue
            para = clean(text_of(child))
            body_parts.append(para)
            if para:
                marks = paragraph_marks(child) if child.tag == "P" else []
                paragraphs.append({"text": para, "marks": marks})
        body = " ".join(p for p in body_parts if p)
        if not body:
            continue
        record = {
            "id": f"{cfr_title} CFR {sec_num}",
            "title": heading,
            "part": part_citation,
            "text": body,
        }
        if with_paragraphs:
            # Paragraph units + markers/captions for the structure-aware
            # chunker (chunker.py). OPT-IN: measured not better than the
            # shipped word-window chunking (see edit-compliance-graph's
            # "Tested but NOT shipped"), and a kb.json carrying `paragraphs`
            # silently switches load_chunks() to it.
            record["paragraphs"] = paragraphs
        records.append(record)
    return records


def main(out_path=None, with_paragraphs=False):
    out_path = Path(out_path) if out_path else OUT_PATH
    all_records = []
    for xml_file in sorted(RAW_DIR.glob("title*.xml")):
        recs = parse_part(xml_file, with_paragraphs)
        print(f"{xml_file.name}: {len(recs)} sections")
        all_records.extend(recs)
    out_path.write_text(json.dumps(all_records, indent=2))
    print(f"Wrote {len(all_records)} sections to {out_path}")


if __name__ == "__main__":
    import sys

    args = [a for a in sys.argv[1:] if a != "--structure"]
    main(args[0] if args else None, with_paragraphs="--structure" in sys.argv)
