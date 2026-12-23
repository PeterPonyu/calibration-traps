"""The project page: addresses, links, words, numbers, privacy. Run portal/build.sh first."""

from __future__ import annotations

import json
import math
import re

import pytest

from conftest import CONCEPT_DOI, GITHUB_URL, PORTAL, REPO_ROOT, portal_blob
from pagecheck import Page, built_pages, dead_links, head_faults, other_hosts, reading_faults

SITE = REPO_ROOT / "_site"
BASE = "/calibration-traps/"
HOME = "https://peterponyu.github.io/calibration-traps/"
# addresses of the earlier version; each forwards to its part of the front page
MOVED = ("nomogram", "testbed", "drift", "bigbench", "big-bench", "preflight", "reproduce")

LEAK = re.compile(
    r"42/45|26/45|0\.00272|201 checkpoints|"
    r"24\s+CONFIRM|7\s+UNPOWERED|"
    r"SYMBOLIC-42|ALGO-BFS-17|NL-ENTAIL|TAB-REASON|"
    r"CODE-EXEC-23|MATH-INDUCT-14|STRUCT-EDIT-39|"
    r"hindu_knowledge|suicide_risk|"
    r"\\tau\s*=\s*0\.[78]|τ=0\.[78]",
    re.I,
)
UNPUBLISHED = re.compile(
    r"\bpapers?\b|\bjournals?\b|\bmanuscripts?\b|\bsubmissions?\b|\bJMLR\b|main\.tex|FIGURE-INDEX|PIPELINE|\bwarehouse\b|"
    r"\bdocuments?\b|\bdocumented\b|E2_|figs/summaries|\bF[1-6]\b",
)
INTERNAL = re.compile(
    r"\bHOLD\b|\bVERIFIED\b|\b(?:redacted|receipt|canonical|companion|flagship|curated|seamless|powerful|comprehensive)\b|"
    r"public-safe|proof ceiling|evidence rail|state-of-the-art|sealed operating point|\bstub\b",
    re.I,
)
EMOJI = re.compile(r"[\U0001F300-\U0001FAFF]")


@pytest.fixture(scope="module")
def pages() -> dict[str, Page]:
    assert (SITE / "index.html").is_file(), "run portal/build.sh first"
    return built_pages(SITE)


def questions() -> set[str]:
    found = set()
    for path in (REPO_ROOT / "papers" / "figs" / "summaries").glob("E2_*.json"):
        for panel in json.loads(path.read_text(encoding="utf-8")).get("panels", []):
            if panel.get("question"):
                found.add(panel["question"].replace("$", ""))
    return found


def test_all_addresses_exist(pages) -> None:
    assert (SITE / ".nojekyll").is_file()
    assert (SITE / "404.html").is_file()
    for slug in MOVED:
        page = pages[f"{slug}/index.html"]
        assert re.fullmatch(r"\.\./#[a-z-]+", page.refresh() or ""), slug
        assert any(a.get("href") == page.refresh() for t, a in page.tags if t == "a"), slug


def test_links_and_anchors_lead_somewhere() -> None:
    assert not dead_links(SITE, BASE)


def test_nothing_is_loaded_from_other_hosts() -> None:
    assert not other_hosts(SITE)


def test_index_data_is_published() -> None:
    payload = json.loads((SITE / "data" / "figures.json").read_text(encoding="utf-8"))
    assert payload["paper_id"] == "E2"
    assert (SITE / "data" / "figs" / "summaries" / "E2_nomogram.json").is_file()


def test_head_data() -> None:
    assert not head_faults(SITE, "index.html", HOME)


def test_front_page_reads_well(pages) -> None:
    assert not reading_faults(pages["index.html"])
    assert not reading_faults(pages["404.html"])
    first = [a for t, a in pages["index.html"].tags if t == "a"][0]
    assert first["href"] == "#main" and first["class"] == "skip"


def test_questions_are_those_of_the_summaries(pages) -> None:
    shown = [re.sub(r"\s+", " ", d).strip() for d in pages["index.html"].dds if d.strip().endswith("?")]
    assert len(shown) == 28
    assert not set(shown) - questions()
    for must in ("What K does the nomogram prescribe?", "Can the transformer fit support labels?", "What validation accuracy is reached on the grid?", "What trajectories form the positive control?", "What early-window diagnostics predict the route?"):
        assert must in shown


def test_no_new_number_about_the_study(pages) -> None:
    raw = pages["index.html"].raw
    study = re.sub(r"<[^>]+>", " ", raw[raw.index('id="study"') : raw.index('id="again"')])
    assert re.findall(r"\d+(?:\.\d+)?", study.split(">", 1)[1]) == ["14", "45"]


def test_opening_example_follows_the_rule(pages) -> None:
    exact = (math.log(100) - math.log(0.05)) / math.log(1 / 0.2)
    text = pages["index.html"].text
    assert f"{exact:.2f}" == "4.72" and "The rule gives 4.72" in text
    assert f"Ask for {math.ceil(exact)} passes in a row" in text
    assert f"at most {100 * 100 * 0.2 ** 5:.1f} % of runs" in text


def test_drawings_say_what_they_are(pages) -> None:
    text = pages["index.html"].text
    assert "not data from the study" in text
    assert "Computed, looks taken as independent" in text


def test_no_findings_leak() -> None:
    hits = []
    for root in (SITE, PORTAL):
        for path in root.rglob("*"):
            if path.suffix.lower() not in {".html", ".js", ".css", ".json", ".svg"} or "summaries" in path.parts or path.name in {"figures.json", "FIGURE-INDEX.json"}:
                continue
            match = LEAK.search(path.read_text(encoding="utf-8", errors="replace"))
            if match:
                hits.append(f"{path}: {match.group(0)}")
    assert not hits, hits


def test_words(pages) -> None:
    hits = [f"{name}: {m.group(0)}" for name, page in pages.items() for m in [*UNPUBLISHED.finditer(page.text), *INTERNAL.finditer(page.text)]]
    assert not hits, hits
    assert EMOJI.search(portal_blob()) is None


def test_doi_code_and_licence(pages) -> None:
    raw = pages["index.html"].raw
    assert f"https://doi.org/{CONCEPT_DOI}" in raw and GITHUB_URL in raw
    assert "MIT" in raw and re.search(r"CC\s*BY\s*4\.0", raw)
    assert (PORTAL / "site" / "fonts" / "OFL.txt").is_file()


def test_no_pdf_in_portal() -> None:
    assert not list(PORTAL.rglob("*.pdf"))


def test_page_is_light() -> None:
    files = [p for p in (PORTAL / "site").rglob("*") if p.is_file() and p.name != "og.png"]
    assert sum(p.stat().st_size for p in files) < 350_000
    assert sum(p.stat().st_size for p in files if p.suffix == ".js") < 30_000


def test_readme() -> None:
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert HOME in "\n".join(text.splitlines()[:12])
    lowered = text.lower()
    for tok in ("journal", "manuscript", "jmlr", "papers/e2", "pointer tex", "pointer manuscript", "github stars", "star this", "stars as"):
        assert tok not in lowered, tok
