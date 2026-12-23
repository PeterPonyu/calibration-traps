"""Small readers for the built pages, standard library only."""

from __future__ import annotations

import re
import struct
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

VOID = {"meta", "link", "img", "input", "br", "hr", "path", "circle", "rect", "source", "line", "use"}


class Page(HTMLParser):
    """Tags with attributes, ids, visible text, headings and the text inside every id."""

    def __init__(self, path: Path) -> None:
        super().__init__(convert_charrefs=True)
        self.path = path
        self.raw = path.read_text(encoding="utf-8")
        self.tags: list[tuple[str, dict[str, str]]] = []
        self.ids: set[str] = set()
        self.headings: list[tuple[int, str]] = []
        self.words: list[str] = []
        self.dds: list[str] = []
        self.title = ""
        self._open: list[str] = []
        self.feed(self.raw)

    def handle_starttag(self, tag, attrs):
        at = {k: v or "" for k, v in attrs}
        self.tags.append((tag, at))
        if "id" in at:
            self.ids.add(at["id"])
        if tag not in VOID:
            self._open.append(tag)
        if re.fullmatch(r"h[1-6]", tag):
            self.headings.append((int(tag[1]), ""))
        if tag == "dd":
            self.dds.append("")

    def handle_endtag(self, tag):
        while self._open and tag in self._open:
            if self._open.pop() == tag:
                break

    def handle_data(self, data):
        if "script" in self._open or "style" in self._open:
            return
        if "title" in self._open and "svg" not in self._open:
            self.title += data
            return
        self.words.append(data)
        if any(re.fullmatch(r"h[1-6]", t) for t in self._open):
            level, text = self.headings[-1]
            self.headings[-1] = (level, text + data)
        if "dd" in self._open:
            self.dds[-1] += data

    @property
    def text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self.words))

    def meta(self, name: str) -> list[str]:
        return [a.get("content", "") for t, a in self.tags if t == "meta" and name in (a.get("name"), a.get("property"))]

    def refresh(self) -> str | None:
        for t, a in self.tags:
            if t == "meta" and a.get("http-equiv", "").lower() == "refresh":
                return a["content"].split("url=", 1)[1]
        return None


def built_pages(site: Path) -> dict[str, Page]:
    return {str(p.relative_to(site)): Page(p) for p in sorted(site.rglob("*.html"))}


def dead_links(site: Path, base: str) -> list[str]:
    """Every own address on every page must lead to a file, every #name to an id."""
    pages = built_pages(site)
    bad: list[str] = []
    for name, page in pages.items():
        here = "https://x" + base + ("" if name == "index.html" else name.removesuffix("index.html"))
        targets = [a[k] for _, a in page.tags for k in ("href", "src") if a.get(k)]
        if page.refresh():
            targets.append(page.refresh())
        for target in targets:
            url = urlsplit(urljoin(here, target))
            if url.scheme not in ("http", "https") or url.netloc != "x":
                continue
            if not url.path.startswith(base):
                bad.append(f"{name}: {target} leaves the site")
                continue
            file = url.path[len(base):]
            if file == "" or file.endswith("/"):
                file += "index.html"
            if not (site / file).is_file():
                bad.append(f"{name}: {target}")
            elif url.fragment and file in pages and url.fragment not in pages[file].ids:
                bad.append(f"{name}: no #{url.fragment} in {file}")
    return bad


def other_hosts(site: Path) -> list[str]:
    """Nothing may be loaded from another host; ordinary links may point outside."""
    bad: list[str] = []
    for name, page in built_pages(site).items():
        for tag, a in page.tags:
            for key in ("src", "href", "poster"):
                if tag in {"a"} or not a.get(key):
                    continue
                if tag == "link" and a.get("rel") == "canonical":
                    continue
                if re.match(r"(https?:)?//", a[key]):
                    bad.append(f"{name}: <{tag}> {a[key]}")
    for path in [*site.rglob("*.css"), *site.rglob("*.js")]:
        for url in re.findall(r"(?:https?:)?//[a-z0-9.-]+\.[a-z]{2,}[^\s'\")]*", path.read_text(encoding="utf-8")):
            if "www.w3.org" not in url:
                bad.append(f"{path.relative_to(site)}: {url}")
    return bad


def png_size(path: Path) -> tuple[int, int]:
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n", path
    return struct.unpack(">II", head[16:24])


def head_faults(site: Path, name: str, home: str) -> list[str]:
    page = Page(site / name)
    bad = []
    title, desc = page.title.strip(), page.meta("description")
    if not title:
        bad.append("no title")
    if not desc or not 40 <= len(desc[0]) <= 160:
        bad.append(f"description has {len(desc[0]) if desc else 0} characters")
    for key in ("og:title", "og:description", "og:image", "twitter:card"):
        if not page.meta(key) or not page.meta(key)[0]:
            bad.append(f"no {key}")
    if len(page.meta("theme-color")) != 2:
        bad.append("theme-color for both modes is missing")
    canonical = [a["href"] for t, a in page.tags if t == "link" and a.get("rel") == "canonical"]
    if not canonical or not canonical[0].startswith(home):
        bad.append("no canonical address")
    if not any(t == "link" and a.get("rel") == "icon" for t, a in page.tags):
        bad.append("no icon")
    if page.meta("og:image"):
        image = page.meta("og:image")[0]
        file = site / image.removeprefix(home)
        if not image.startswith(home) or not file.is_file():
            bad.append(f"og:image {image}")
        elif png_size(file) != (1200, 630) or file.stat().st_size > 200_000:
            bad.append("og:image has the wrong size")
    return bad


def reading_faults(page: Page) -> list[str]:
    """What a keyboard or a screen reader would trip over."""
    bad = []
    tags = page.tags
    if not any(t == "html" and a.get("lang") for t, a in tags):
        bad.append("no lang")
    if sum(t == "main" for t, _ in tags) != 1:
        bad.append("no main")
    levels = [n for n, _ in page.headings]
    if levels.count(1) != 1:
        bad.append(f"{levels.count(1)} h1")
    for a, b in zip(levels, levels[1:]):
        if b > a + 1:
            bad.append(f"heading level jumps from {a} to {b}")
    labels = {a.get("for") for t, a in tags if t == "label"}
    for t, a in tags:
        if t in {"input", "select", "textarea"} and a.get("type") != "hidden" and a.get("id") not in labels and not a.get("aria-label"):
            bad.append(f"no label for {a.get('id')}")
        if t == "img" and "alt" not in a:
            bad.append(f"picture without alt: {a.get('src')}")
        if t == "svg" and a.get("aria-hidden") != "true" and not (a.get("role") in {"img", "group"} and (a.get("aria-label") or a.get("aria-labelledby"))):
            bad.append("drawing without a text alternative")
    return bad
