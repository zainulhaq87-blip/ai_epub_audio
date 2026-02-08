from __future__ import annotations

import re
from typing import List


# Simple sentence-ish splitter (good enough for chunking; we can upgrade later)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def split_sentences(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    parts = SENT_SPLIT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, max_chars: int = 1200) -> List[str]:
    """
    Make chunks suitable for TTS later. For now, just store them in JSON.
    """
    sentences = split_sentences(text)
    chunks: List[str] = []
    buf: List[str] = []
    buf_len = 0

    for s in sentences:
        add_len = len(s) + (1 if buf else 0)
        if buf and buf_len + add_len > max_chars:
            chunks.append(" ".join(buf).strip())
            buf = [s]
            buf_len = len(s)
        else:
            buf.append(s)
            buf_len += add_len

    if buf:
        chunks.append(" ".join(buf).strip())

    return chunks