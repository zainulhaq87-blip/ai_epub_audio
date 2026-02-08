from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import warnings
from bs4 import BeautifulSoup, NavigableString, Tag
from bs4 import XMLParsedAsHTMLWarning
from ebooklib import epub, ITEM_DOCUMENT
from langdetect import detect  # type: ignore

from epub2audiobook.models.schema import Book, Chapter, Footnote
from epub2audiobook.pipeline.narration import chunks_to_narration_units
from epub2audiobook.pipeline.normalize_text import NormalizeOptions, normalize_text
from epub2audiobook.pipeline.segment import chunk_text


@dataclass
class IngestOptions:
    normalize: bool = True
    expand_abbreviations: bool = False
    include_footnotes_at_end: bool = False  # in plain text output
    detect_language: bool = True
    max_lang_sample_chars: int = 8000
    max_chunk_chars: int = 1200


def _book_metadata(bk: epub.EpubBook) -> Tuple[str, Optional[str], Dict[str, str]]:
    title = (bk.get_metadata("DC", "title") or [[None]])[0][0] or "Untitled"
    author = (bk.get_metadata("DC", "creator") or [[None]])[0][0]
    meta: Dict[str, str] = {}
    for ns, name in [("DC", "language"), ("DC", "publisher"), ("DC", "date")]:
        v = (bk.get_metadata(ns, name) or [[None]])[0][0]
        if v:
            meta[name] = v
    return title, author, meta


def _text_from_tag(tag: Tag) -> str:
    """
    Extract text from tag, preserving emphasis by converting <em>/<i> to *text*.
    """
    pieces: List[str] = []

    def walk(node):
        if isinstance(node, NavigableString):
            pieces.append(str(node))
            return
        if isinstance(node, Tag):
            if node.name in {"em", "i"}:
                inner = node.get_text(" ", strip=True)
                if inner:
                    pieces.append(f"*{inner}*")
                return
            # Avoid script/style
            if node.name in {"script", "style"}:
                return
            for child in node.children:
                walk(child)

    walk(tag)
    return "".join(pieces)


def _extract_footnotes(soup: BeautifulSoup) -> Dict[str, str]:
    """
    Heuristic footnote extraction:
    - Elements with id starting with 'fn' or containing 'footnote'
    - <aside class="footnote"> etc.
    - <div class="footnote">, <li id="fn1"> ...
    Returns mapping key -> text.
    """
    notes: Dict[str, str] = {}

    # common patterns
    candidates: List[Tag] = []
    candidates += soup.select("aside.footnote, div.footnote, section.footnote, ol.footnotes li")
    # id-based guess
    for t in soup.find_all(id=True):
        tid = str(t.get("id"))
        if tid.lower().startswith("fn") or "footnote" in tid.lower():
            candidates.append(t)

    # de-dup by object id
    seen = set()
    uniq: List[Tag] = []
    for c in candidates:
        oid = id(c)
        if oid not in seen:
            seen.add(oid)
            uniq.append(c)

    for c in uniq:
        key = c.get("id") or c.get("data-id") or ""
        key = str(key).strip() if key else "fn"
        txt = c.get_text(" ", strip=True)
        txt = txt.strip()
        if txt and len(txt) >= 2:
            notes[key] = txt

    return notes


def _remove_footnote_blocks(soup: BeautifulSoup) -> None:
    for sel in [
        "aside.footnote",
        "div.footnote",
        "section.footnote",
        "ol.footnotes",
        "div#footnotes",
        "section#footnotes",
    ]:
        for t in soup.select(sel):
            t.decompose()


def _is_probably_front_matter(item_name: str, chapter_title: str) -> bool:
    """
    Heuristics to skip pages that are not meant to be narrated as chapters.
    """
    n = (item_name or "").lower()
    t = (chapter_title or "").strip().lower()

    # filenames often include these for front matter
    front_name_tokens = [
        "cover",
        "title",
        "toc",
        "nav",
        "copyright",
        "dedication",
        "colophon",
        "imprint",
        "about",
        "acknowledg",
        "preface",
        "foreword",
        "frontmatter",
        "fmart",
        "mini_toc",
        "notice",
        "license",
        "isbn",
    ]
    if any(tok in n for tok in front_name_tokens):
        return True

    # headings/text often include these
    front_title_tokens = [
        "table of contents",
        "contents",
        "copyright",
        "all rights reserved",
        "dedication",
        "acknowledgments",
        "acknowledgements",
        "foreword",
        "preface",
        "about the author",
        "also by",
        "imprint",
    ]
    if any(tok in t for tok in front_title_tokens):
        return True

    return False


def _is_too_thin(paragraphs: List[str], min_chars: int = 200) -> bool:
    text = " ".join(paragraphs).strip()
    return len(text) < min_chars


def ingest_epub(epub_path: Path, opts: Optional[IngestOptions] = None) -> Book:
    opts = opts or IngestOptions()

    bk = epub.read_epub(str(epub_path))
    title, author, meta = _book_metadata(bk)

    book = Book(title=title, author=author, source_path=str(epub_path), meta=meta)

    # Read in spine order for better chapter order
    spine_ids = [item[0] for item in bk.spine if isinstance(item, tuple) and item and item[0] != "nav"]
    id_to_item = {it.get_id(): it for it in bk.get_items()}

    html_items = []
    for sid in spine_ids:
        it = id_to_item.get(sid)
        if it and it.get_type() == ITEM_DOCUMENT:
            html_items.append(it)

    # Fallback: any doc items
    if not html_items:
        html_items = [it for it in bk.get_items() if it.get_type() == epub.ITEM_DOCUMENT]

    chapters: List[Chapter] = []
    chapter_idx = 0

    for it in html_items:
        raw = it.get_content()
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(raw, "lxml")

        notes_map = _extract_footnotes(soup)
        _remove_footnote_blocks(soup)

        # Title: first h1/h2/h3 or filename
        item_name = it.get_name() or ""
        h = soup.find(["h1", "h2", "h3"])
        chap_title = h.get_text(" ", strip=True) if h else f"Chapter {chapter_idx+1}"
        chap_title = chap_title.strip() or f"Chapter {chapter_idx+1}"

        paras: List[str] = []

        # Collect paragraphs in reading order
        # Prefer <p>, but also handle <div> blocks if p is missing
        p_tags = soup.find_all("p")
        if not p_tags:
            # Some EPUBs use divs/spans; grab block-ish divs
            p_tags = soup.find_all(["div", "span"])

        for p in p_tags:
            if not isinstance(p, Tag):
                continue
            txt = _text_from_tag(p)
            txt = txt.strip()
            if not txt:
                continue
            # Skip likely navigation junk
            low = txt.lower()
            if low in {"contents", "table of contents"}:
                continue
            paras.append(txt)

        # Normalize
        if opts.normalize:
            nopts = NormalizeOptions(expand_abbreviations=opts.expand_abbreviations)
            paras = [normalize_text(p, nopts) for p in paras]
            chap_title = normalize_text(chap_title, nopts)

        if _is_probably_front_matter(item_name, chap_title):
            continue

        # Skip tiny pages (often blank separators / decorative pages)
        if _is_too_thin(paras, min_chars=200):
            continue

        # Build footnotes list
        footnotes = [Footnote(key=k, text=v) for k, v in notes_map.items()]

        ch = Chapter(index=chapter_idx, title=chap_title, paragraphs=paras, footnotes=footnotes)

        # Chapter language detect (optional)
        if opts.detect_language:
            sample = ch.full_text(include_footnotes=False)[: opts.max_lang_sample_chars]
            try:
                ch.language = detect(sample) if sample.strip() else None
            except Exception:
                ch.language = None

        # Chunks prepared for later TTS
        ch.chunks = chunk_text(ch.full_text(include_footnotes=False), max_chars=opts.max_chunk_chars)
        ch.narration_units = chunks_to_narration_units(ch)

        chapters.append(ch)
        chapter_idx += 1

    book.chapters = chapters

    # Book language guess from first decent chapter
    if opts.detect_language:
        for c in book.chapters:
            if c.language:
                book.language = c.language
                break

    return book
