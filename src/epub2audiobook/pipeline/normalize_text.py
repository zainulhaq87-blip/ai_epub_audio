from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional


URL_RE = re.compile(r"\bhttps?://[^\s)>\]]+|\bwww\.[^\s)>\]]+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)

MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
MULTI_NL_RE = re.compile(r"\n{3,}")
HYPHEN_LINEBREAK_RE = re.compile(r"(\w)-\n(\w)")
BROKEN_NL_RE = re.compile(r"(?<!\n)\n(?!\n)")  # single newline between text lines


ABBREV_DEFAULT: Dict[str, str] = {
    r"\bDr\.\b": "Doctor",
    r"\bMr\.\b": "Mister",
    r"\bMrs\.\b": "Misses",
    r"\bMs\.\b": "Miss",
}


@dataclass
class NormalizeOptions:
    expand_abbreviations: bool = False
    replace_urls: str = "<URL>"
    replace_emails: str = "<EMAIL>"
    keep_italics_markers: bool = True  # we represent italics as *word* already


def normalize_text(text: str, opts: Optional[NormalizeOptions] = None) -> str:
    opts = opts or NormalizeOptions()

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Fix hyphenation across line breaks: "exam-\nple" -> "example"
    text = HYPHEN_LINEBREAK_RE.sub(r"\1\2", text)

    # Turn single newlines into spaces (EPUB often wraps lines)
    text = BROKEN_NL_RE.sub(" ", text)

    # Collapse whitespace
    text = MULTI_SPACE_RE.sub(" ", text)
    text = MULTI_NL_RE.sub("\n\n", text)

    # Replace URLs / emails (narration-friendly placeholders for now)
    text = URL_RE.sub(opts.replace_urls, text)
    text = EMAIL_RE.sub(opts.replace_emails, text)

    # Fix common punctuation spacing
    text = text.replace(" ,", ",").replace(" .", ".").replace(" !", "!").replace(" ?", "?")
    text = re.sub(r"\s+([:;])", r"\1", text)

    # Normalize fancy quotes/dashes (keep it simple for narration)
    text = text.replace("“", '"').replace("”", '"').replace("„", '"').replace("’", "'").replace("‘", "'")
    text = text.replace("—", " — ").replace("–", " – ")

    # Remove triple spaces introduced by dash spacing
    text = MULTI_SPACE_RE.sub(" ", text)

    # Optional abbreviation expansion
    if opts.expand_abbreviations:
        for pat, repl in ABBREV_DEFAULT.items():
            text = re.sub(pat, repl, text)

    # Trim
    return text.strip()