from __future__ import annotations

import re
from typing import List

from epub2audiobook.models.schema import Chapter, NarrationUnit

SCENE_BREAK_RE = re.compile(r"^\*([\s\*]+)?$")


def _is_scene_break(text: str) -> bool:
    return bool(SCENE_BREAK_RE.match((text or "").strip()))


def _build_directives(text: str, intent: str, chapter_start: bool) -> dict:
    return {
        "chapter_start": chapter_start,
        "preserve_emphasis_markers": "*" in text,
        "preserve_scene_break": intent == "scene_break",
    }


def chunks_to_narration_units(
    chapter: Chapter,
    *,
    chapter_pause_ms: int = 1200,
    default_pause_before_ms: int = 200,
    default_pause_after_ms: int = 250,
    scene_break_pause_after_ms: int = 1500,
) -> List[NarrationUnit]:
    """
    Convert chapter chunks into narration units with intent + pause metadata.
    """
    units: List[NarrationUnit] = []

    for i, chunk in enumerate(chapter.chunks):
        text = (chunk or "").strip()
        if not text:
            continue

        chapter_start = i == 0
        scene_break = _is_scene_break(text)
        intent = "scene_break" if scene_break else "body"

        pause_before_ms = chapter_pause_ms if chapter_start else default_pause_before_ms
        pause_after_ms = scene_break_pause_after_ms if scene_break else default_pause_after_ms

        units.append(
            NarrationUnit(
                unit_id=f"ch{chapter.index:03d}_u{i:04d}",
                chapter_index=chapter.index,
                chunk_index=i,
                text=text,
                intent=intent,
                pause_before_ms=pause_before_ms,
                pause_after_ms=pause_after_ms,
                directives=_build_directives(text, intent, chapter_start),
            )
        )

    return units
