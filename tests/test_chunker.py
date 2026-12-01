"""Structure-aware chunker (src/chunker.py) and parse_ecfr's paragraph
marker extraction. Pure functions over synthetic records — no AWS, no
dependency on data/ (except one smoke test over the real raw XML)."""
from xml.etree import ElementTree as ET

import chunker
import parse_ecfr
import retriever as retriever_mod
from chunker import paragraph_paths, structure_chunks


def _p(text, *marks):
    return {"text": text, "marks": [list(m) for m in marks]}


def _rec(paragraphs, sid="45 CFR 164.512", title="§ 164.512 Uses and disclosures."):
    return {"id": sid, "title": title, "text": " ".join(p["text"] for p in paragraphs), "paragraphs": paragraphs}


def _words(n):
    return " ".join(["word"] * n)


def test_paragraph_marks_extracts_chain_with_italic_captions():
    el = ET.fromstring(
        "<P>(e) <I>Standard: Disclosures for judicial proceedings</I>—(1) <I>Permitted disclosures.</I> A covered entity may disclose.</P>"
    )
    assert parse_ecfr.paragraph_marks(el) == [
        ["e", "Standard: Disclosures for judicial proceedings"],
        ["1", "Permitted disclosures"],
    ]


def test_paragraph_marks_bare_marker_has_empty_caption_and_text_is_not_a_marker():
    assert parse_ecfr.paragraph_marks(ET.fromstring("<P>(ii) In response to a subpoena (and more).</P>")) == [["ii", ""]]
    assert parse_ecfr.paragraph_marks(ET.fromstring("<P>Plain intro text (a) later.</P>")) == []


def test_paragraph_marks_adjacent_markers():
    el = ET.fromstring("<P>(a)(1) <I>Standard: Access control.</I> Implement policies.</P>")
    assert parse_ecfr.paragraph_marks(el) == [["a", ""], ["1", "Standard: Access control"]]


def test_nesting_paths_follow_marker_shape():
    paras = [
        _p("intro"),
        _p("(a) x", ("a", "Standard: A")),
        _p("(1) y", ("1", "")),
        _p("(i) z", ("i", "")),
        _p("(ii) z2", ("ii", "")),
        _p("(A) deep", ("A", "")),
        _p("(2) next", ("2", "")),
        _p("(b) other", ("b", "")),
    ]
    paths = [[m for m, _ in p] for _, p in paragraph_paths(paras)]
    assert paths == [[], ["a"], ["a", "1"], ["a", "1", "i"], ["a", "1", "ii"], ["a", "1", "ii", "A"], ["a", "2"], ["b"]]


def test_roman_i_after_h_is_a_letter_and_v_x_need_their_predecessor():
    paras = [_p("h", ("h", "")), _p("i", ("i", "")), _p("1", ("1", "")), _p("i", ("i", "")), _p("v", ("v", ""))]
    paths = [[m for m, _ in p] for _, p in paragraph_paths(paras)]
    assert paths[1] == ["i"]  # (i) after (h) is a letter-level sibling
    assert paths[3] == ["i", "1", "i"]  # roman (i) under (1)
    assert paths[4] == ["i", "1", "v"] or paths[4] == ["v"]  # (v) w/o (iv) is a letter, not roman
    assert paths[4] == ["v"]


def test_heading_breadcrumb_has_id_title_and_captioned_path():
    rec = _rec(
        [
            _p(
                "(e) Standard: Judicial—(1) Permitted disclosures. " + _words(10),
                ("e", "Standard: Judicial"),
                ("1", "Permitted disclosures"),
            ),
            _p("(i) In response to an order. " + _words(10), ("i", "")),
        ]
    )
    [(heading, text)] = list(structure_chunks(rec))
    assert heading == "45 CFR 164.512 — Uses and disclosures — (e) Standard: Judicial > (1) Permitted disclosures"
    assert "In response to an order" in text and "(e) Standard" in text  # paragraph text kept intact


def test_small_paragraphs_pack_but_top_level_letter_always_starts_new_chunk():
    rec = _rec([_p("(a) " + _words(10), ("a", "")), _p("(1) " + _words(10), ("1", "")), _p("(b) " + _words(10), ("b", ""))])
    chunks = list(structure_chunks(rec))
    assert len(chunks) == 2
    assert chunks[0][1].startswith("(a)") and "(1)" in chunks[0][1]
    assert chunks[1][1].startswith("(b)")


def test_chunks_never_exceed_max_words_when_paragraphs_are_small_and_keep_order():
    paras = [_p(f"({chr(97 + i)}) " + _words(60), (chr(97 + i), "")) for i in range(1)]
    paras += [_p(f"({i + 1}) " + _words(60), (str(i + 1), "")) for i in range(6)]
    chunks = list(structure_chunks(_rec(paras)))
    assert all(len(t.split()) <= chunker.MAX_WORDS for _, t in chunks)
    assert " ".join(t for _, t in chunks) == " ".join(p["text"] for p in paras)  # lossless, ordered


def test_paragraph_longer_than_max_is_split_sentence_aware_with_same_breadcrumb():
    sentence = "This is one sentence of regulatory text with several words in it."
    long_para = _p("(c) Standard: Long. " + " ".join([sentence] * 40), ("c", "Standard: Long"))
    chunks = list(structure_chunks(_rec([long_para])))
    assert len(chunks) > 1
    assert all(h.endswith("(c) Standard: Long") for h, _ in chunks)
    assert all(t.rstrip().endswith(".") for _, t in chunks)  # no mid-sentence cut


def test_overlong_caption_is_dropped_from_breadcrumb():
    caption = " ".join(["many"] * (chunker.MAX_CAPTION_WORDS + 1))
    [(heading, _)] = list(structure_chunks(_rec([_p("(a) " + caption + " text", ("a", caption))])))
    assert heading.endswith("— (a)")


def test_heading_section_title_strips_section_sign_prefix():
    [(heading, _)] = list(structure_chunks(_rec([_p("Intro text only.")], title="§ 164.512 Uses and disclosures.")))
    assert heading == "45 CFR 164.512 — Uses and disclosures"


def test_load_chunks_uses_structure_chunker_when_paragraphs_present_else_word_windows(tmp_path):
    import json

    kb = [
        _rec([_p("(a) Standard: X. " + _words(5), ("a", "Standard: X"))], sid="45 CFR 1.1", title="T"),
        {"id": "31 CFR 2.2", "title": "Legacy", "text": "Just flat text. Second sentence."},
    ]
    path = tmp_path / "kb.json"
    path.write_text(json.dumps(kb))
    chunks = retriever_mod.load_chunks(path)
    assert chunks[0].heading.startswith("45 CFR 1.1 — T") and chunks[0].embed_text.startswith(chunks[0].heading)
    assert chunks[1].heading == "" and chunks[1].embed_text.startswith("Legacy\n\n")
    assert [c.chunk_id for c in chunks] == ["45 CFR 1.1#0", "31 CFR 2.2#0"]


def test_real_raw_xml_paragraphs_rejoin_to_section_text_and_cover_164_512_e():
    recs = parse_ecfr.parse_part(parse_ecfr.RAW_DIR / "title45_part164.xml", with_paragraphs=True)
    rec = next(r for r in recs if r["id"] == "45 CFR 164.512")
    assert " ".join(p["text"] for p in rec["paragraphs"]) == rec["text"]
    heads = [h for h, _ in structure_chunks(rec)]
    assert any("(e) Standard: Disclosures for judicial and administrative proceedings" in h for h in heads)


def test_parse_part_default_output_has_no_paragraphs_so_chunking_stays_word_window():
    recs = parse_ecfr.parse_part(parse_ecfr.RAW_DIR / "title21_part11.xml")
    assert recs and all("paragraphs" not in r for r in recs)
