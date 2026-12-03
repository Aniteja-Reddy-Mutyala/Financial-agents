# PDF tooling for the learnings docs

One-time setup (reportlab, matplotlib, pypdfium2 in a throwaway venv):

    python3 -m venv /tmp/pdfenv && /tmp/pdfenv/bin/pip install reportlab matplotlib pypdfium2 pillow

Build the main doc (with its figures) or a daily doc (text only):

    /tmp/pdfenv/bin/python docs/tools/build_pdf.py --figures
    /tmp/pdfenv/bin/python docs/tools/build_pdf.py --md daily/2026-12-01.md \
        --title "Daily learnings: 2026-12-01" --subtitle "Northern Trust Compliance Agent" \
        --note "Generated from that day's Claude Code sessions."

`charts.py` regenerates docs/img/*.png for the main doc only.
