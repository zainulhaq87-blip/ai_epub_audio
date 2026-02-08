from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Footnote:
    key: str
    text: str


@dataclass
class NarrationUnit:
    unit_id: str
    chapter_index: int
    chunk_index: int
    text: str
    intent: str = "body"
    pause_before_ms: int = 200
    pause_after_ms: int = 250
    directives: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "chapter_index": self.chapter_index,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "intent": self.intent,
            "pause_before_ms": self.pause_before_ms,
            "pause_after_ms": self.pause_after_ms,
            "directives": self.directives,
        }


@dataclass
class Chapter:
    index: int
    title: str
    paragraphs: List[str] = field(default_factory=list)
    footnotes: List[Footnote] = field(default_factory=list)
    language: Optional[str] = None
    # prepared for later TTS chunking
    chunks: List[str] = field(default_factory=list)
    # enriched metadata for narration/TTS orchestration
    narration_units: List[NarrationUnit] = field(default_factory=list)

    def full_text(self, include_footnotes: bool = False) -> str:
        body = "\n\n".join([p for p in self.paragraphs if p.strip()])
        if not include_footnotes or not self.footnotes:
            return body
        notes = "\n".join([f"[{fn.key}] {fn.text}" for fn in self.footnotes if fn.text.strip()])
        return (body + "\n\n" + "Footnotes:\n" + notes).strip()


@dataclass
class Book:
    title: str
    author: Optional[str] = None
    language: Optional[str] = None
    source_path: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    chapters: List[Chapter] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "author": self.author,
            "language": self.language,
            "source_path": self.source_path,
            "meta": self.meta,
            "chapters": [
                {
                    "index": c.index,
                    "title": c.title,
                    "language": c.language,
                    "paragraphs": c.paragraphs,
                    "footnotes": [{"key": fn.key, "text": fn.text} for fn in c.footnotes],
                    "chunks": c.chunks,
                    "narration_units": [nu.to_dict() for nu in c.narration_units],
                }
                for c in self.chapters
            ],
        }
