from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Protocol

from epub2audiobook.models.schema import Chapter, NarrationUnit
from epub2audiobook.utils.io import ensure_dir


@dataclass
class SynthesisRequest:
    unit: NarrationUnit
    voice_name: str
    sample_rate_hz: int = 24000
    audio_format: str = "wav"


@dataclass
class SynthesisResult:
    unit_id: str
    engine: str
    output_path: Path
    duration_ms: int | None = None


class TTSEngine(Protocol):
    name: str

    def synthesize(self, request: SynthesisRequest, output_path: Path) -> SynthesisResult:
        """Render one narration unit to a single audio file."""


class TTSEngineRegistry:
    def __init__(self) -> None:
        self._engines: Dict[str, TTSEngine] = {}

    def register(self, engine: TTSEngine) -> None:
        self._engines[engine.name] = engine

    def get(self, name: str) -> TTSEngine:
        if name not in self._engines:
            raise KeyError(f"Unknown TTS engine: {name}")
        return self._engines[name]

    def available(self) -> List[str]:
        return sorted(self._engines.keys())


def synthesize_chapter(
    chapter: Chapter,
    *,
    engine: TTSEngine,
    out_dir: Path,
    voice_name: str,
) -> List[SynthesisResult]:
    """
    Glue layer only: convert narration units into per-unit engine synthesis calls.
    """
    chapter_dir = ensure_dir(out_dir / f"chapter_{chapter.index:03d}")
    results: List[SynthesisResult] = []

    for unit in chapter.narration_units:
        request = SynthesisRequest(unit=unit, voice_name=voice_name)
        output_path = chapter_dir / f"{unit.unit_id}.{request.audio_format}"
        results.append(engine.synthesize(request, output_path))

    return results
