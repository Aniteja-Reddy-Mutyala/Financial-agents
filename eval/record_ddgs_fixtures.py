"""One-time recording of real ddgs results for the 3 research e2e cases
(eval/e2e_cases.py) into eval/fixtures/ddgs_research_e2e.json, so those
cases can be replayed deterministically with no network:
    WEB_SEARCH_REPLAY=eval/fixtures/ddgs_research_e2e.json python3 eval/run_e2e_eval.py --agents research ...
Query-only Research runs use the query text itself as the one search topic,
so fixtures are keyed by the exact case query. Free (ddgs), no LLM calls.
Re-run only to deliberately refresh the fixtures.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from e2e_cases import build_cases  # noqa: E402
from web_search import WebSearcher  # noqa: E402

OUT = HERE / "fixtures" / "ddgs_research_e2e.json"


def main():
    searcher = WebSearcher()
    # Merge into any existing fixtures: ddgs intermittently reports "No
    # results", so a failed query must never clobber a good recording.
    fixtures = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    fixtures = {q: r for q, r in fixtures.items() if r}
    for case in build_cases():
        if case["agent"] != "research":
            continue
        if case["query"] in fixtures:
            continue
        # ddgs's default backend intermittently reports "No results"; fall
        # back through individual backends (results are real either way).
        for backend in ("auto", "bing", "yahoo"):
            try:
                raw = searcher.client.text(case["query"], max_results=5, backend=backend)
            except Exception as exc:  # noqa: BLE001 — recorder: report and move on
                print(f"{backend} failed for {case['query']!r}: {exc}")
                continue
            fixtures[case["query"]] = [
                {"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")} for r in raw
            ]
            print(f"{case['query']!r}: {len(raw)} results via {backend}")
            break
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(fixtures, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
