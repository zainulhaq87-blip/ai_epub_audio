from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import json
from typing import Any

import numpy as np
from rich.progress import track
import soundfile as sf
import typer
from rich import print

from epub2audiobook.pipeline.ingest_epub import IngestOptions, ingest_epub
from epub2audiobook.utils.io import ensure_dir, write_json, write_text

app = typer.Typer(no_args_is_help=True)


def _book_texts_from_chapters(chapters: list[dict[str, Any]]) -> list[str]:
    texts: list[str] = []
    for ch in chapters:
        units = ch.get("narration_units") or []
        if units:
            texts.extend([(u.get("text") or "").strip() for u in units if (u.get("text") or "").strip()])
        else:
            chunks = ch.get("chunks") or []
            texts.extend([(c or "").strip() for c in chunks if (c or "").strip()])
    return texts


def _compute_resume_signature(
    *,
    texts: list[str],
    speaker_wav: Path,
    language: str,
    model_name: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(f"speaker={speaker_wav.resolve()}".encode("utf-8"))
    digest.update(f"|lang={language}|model={model_name}|units={len(texts)}|".encode("utf-8"))
    for idx, text in enumerate(texts):
        digest.update(f"{idx}:".encode("utf-8"))
        digest.update(text.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _read_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _read_unit_mono(unit_path: Path) -> tuple[np.ndarray, int]:
    wav, sr = sf.read(str(unit_path), dtype="float32")
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav, sr


def _write_wav_parts_from_units(
    unit_paths: list[Path],
    *,
    pause_ms: int,
    out_wav: Path,
    part_minutes: float,
) -> list[Path]:
    if not unit_paths:
        raise ValueError("No rendered unit audio found.")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    first_wav, sr = _read_unit_mono(unit_paths[0])
    pause_samples = int(sr * max(pause_ms, 0) / 1000)
    silence = np.zeros(pause_samples, dtype=np.float32) if pause_samples else None

    if part_minutes <= 0:
        with sf.SoundFile(str(out_wav), mode="w", samplerate=sr, channels=1) as writer:
            writer.write(first_wav)
            if silence is not None and len(unit_paths) > 1:
                writer.write(silence)
            for idx, unit_path in enumerate(unit_paths[1:], start=1):
                wav, wav_sr = _read_unit_mono(unit_path)
                if wav_sr != sr:
                    raise ValueError(
                        f"Sample rate mismatch in unit audio: {unit_path} has {wav_sr}, expected {sr}."
                    )
                writer.write(wav)
                if silence is not None and idx < len(unit_paths) - 1:
                    writer.write(silence)
        return [out_wav]

    part_limit_samples = int(sr * max(part_minutes, 0.0) * 60)
    if part_limit_samples <= 0:
        with sf.SoundFile(str(out_wav), mode="w", samplerate=sr, channels=1) as writer:
            writer.write(first_wav)
            if silence is not None and len(unit_paths) > 1:
                writer.write(silence)
            for idx, unit_path in enumerate(unit_paths[1:], start=1):
                wav, wav_sr = _read_unit_mono(unit_path)
                if wav_sr != sr:
                    raise ValueError(
                        f"Sample rate mismatch in unit audio: {unit_path} has {wav_sr}, expected {sr}."
                    )
                writer.write(wav)
                if silence is not None and idx < len(unit_paths) - 1:
                    writer.write(silence)
        return [out_wav]

    stale_parts = list(out_wav.parent.glob(f"{out_wav.stem}_*{out_wav.suffix or '.wav'}"))
    for stale in stale_parts:
        stale.unlink(missing_ok=True)

    written: list[Path] = []
    part_idx = 1
    current_samples = 0
    suffix = out_wav.suffix or ".wav"
    writer: sf.SoundFile | None = None

    def rotate_writer() -> sf.SoundFile:
        nonlocal part_idx, current_samples
        out_part = out_wav.with_name(f"{out_wav.stem}_{part_idx}{suffix}")
        part_idx += 1
        current_samples = 0
        written.append(out_part)
        return sf.SoundFile(str(out_part), mode="w", samplerate=sr, channels=1)

    def write_piece(arr: np.ndarray) -> None:
        nonlocal writer, current_samples
        if len(arr) == 0:
            return
        offset = 0
        while offset < len(arr):
            if writer is None:
                writer = rotate_writer()
            room = part_limit_samples - current_samples
            if room <= 0:
                writer.close()
                writer = rotate_writer()
                room = part_limit_samples
            take = min(room, len(arr) - offset)
            writer.write(arr[offset : offset + take])
            offset += take
            current_samples += take
            if current_samples >= part_limit_samples:
                writer.close()
                writer = None

    write_piece(first_wav)
    if silence is not None and len(unit_paths) > 1:
        write_piece(silence)
    for idx, unit_path in enumerate(unit_paths[1:], start=1):
        wav, wav_sr = _read_unit_mono(unit_path)
        if wav_sr != sr:
            raise ValueError(f"Sample rate mismatch in unit audio: {unit_path} has {wav_sr}, expected {sr}.")
        write_piece(wav)
        if silence is not None and idx < len(unit_paths) - 1:
            write_piece(silence)

    if writer is not None:
        writer.close()

    return written


@app.command()
def extract(
    epub_path: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False),
    out_dir: Path = typer.Option(Path("data/work"), "--out-dir", "-o"),
    expand_abbreviations: bool = typer.Option(False, "--expand-abbrev"),
    include_footnotes: bool = typer.Option(False, "--include-footnotes"),
    detect_language: bool = typer.Option(True, "--detect-language/--no-detect-language"),
):
    """
    Extract EPUB to structured JSON + a narration-friendly plain text file.
    """
    opts = IngestOptions(
        normalize=True,
        expand_abbreviations=expand_abbreviations,
        include_footnotes_at_end=include_footnotes,
        detect_language=detect_language,
    )

    book = ingest_epub(epub_path, opts=opts)

    # output folder per book
    safe_title = "".join([c if c.isalnum() or c in (" ", "-", "_") else "_" for c in book.title]).strip()
    safe_title = "_".join(safe_title.split())[:80] or "book"
    book_dir = ensure_dir(out_dir / safe_title)

    # JSON
    json_path = book_dir / "book.json"
    write_json(json_path, book.to_dict())

    # Plain text
    parts = []
    header = f"{book.title}\n{book.author or ''}".strip()
    if book.language:
        header += f"\nLanguage: {book.language}"
    parts.append(header)
    parts.append("\n" + ("=" * 60) + "\n")

    for ch in book.chapters:
        parts.append(f"# {ch.title}\n")
        parts.append(ch.full_text(include_footnotes=include_footnotes).strip())
        parts.append("\n" + ("-" * 60) + "\n")

    txt_path = book_dir / "book.txt"
    write_text(txt_path, "\n".join(parts).strip() + "\n")

    print(f"[green]Done[/green] ✅")
    print(f"JSON: {json_path}")
    print(f"Text: {txt_path}")
    print(f"Chapters: {len(book.chapters)}")


@app.command()
def show(
    json_path: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False),
    chapter: int = typer.Option(0, "--chapter", "-c"),
):
    """
    Quick view: print one chapter from the produced JSON.
    """
    data = json.loads(json_path.read_text(encoding="utf-8"))
    chapters = data.get("chapters", [])
    if not chapters:
        raise typer.Exit(code=1)

    chapter = max(0, min(chapter, len(chapters) - 1))
    ch = chapters[chapter]
    print(f"[bold]{ch.get('title')}[/bold]")
    print()
    print("\n\n".join(ch.get("paragraphs", [])[:30]))


@app.command()
def tts_test(
    text: str = typer.Option("This is a test of the local voice cloning system.", "--text"),
    speaker_wav: Path = typer.Option(Path("data/voice_samples/narrator.wav"), "--speaker-wav"),
    out_wav: Path = typer.Option(Path("data/work/tts_test.wav"), "--out"),
    language: str = typer.Option("en", "--lang"),
    device: str = typer.Option("", "--device", help="e.g. 'cpu', 'cuda', 'mps' (if supported)"),
):
    """
    Synthesize one short sentence using XTTS voice cloning.
    """
    from epub2audiobook.pipeline.tts_xtts import XTTSCloner, XTTSOptions

    opts = XTTSOptions(language=language, speaker_wav=speaker_wav)
    cloner = XTTSCloner(opts=opts, device=device or None)
    cloner.synth_to_wav(text, out_wav)

    print(f"[green]WAV created[/green] ✅ {out_wav}")


@app.command()
def tts_test_chunked(
    text: str = typer.Option(
        "I will read this book in a calm, natural voice. The goal is to sound human, steady, and clear.",
        "--text",
    ),
    out_dir: Path = typer.Option(Path("data/work/tts_test_chunks"), "--out-dir"),
    language: str = typer.Option("en", "--lang"),
    device: str = typer.Option("", "--device"),
):
    """
    Test XTTS using safe-sized chunks (recommended).
    """
    from epub2audiobook.pipeline.segment import chunk_text
    from epub2audiobook.pipeline.tts_xtts import XTTSCloner, XTTSOptions

    chunks = chunk_text(text, max_chars=200)
    cloner = XTTSCloner(XTTSOptions(language=language), device=device or None)

    out_dir.mkdir(parents=True, exist_ok=True)

    for i, chunk in enumerate(chunks):
        out = out_dir / f"chunk_{i:02d}.wav"
        cloner.synth_to_wav(chunk, out)

    print(f"[green]Generated {len(chunks)} chunks[/green] ✅")


@app.command()
def tts_book(
    json_path: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False),
    speaker_wav: Path = typer.Option(Path("data/voice_samples/narrator.wav"), "--speaker-wav"),
    out_wav: Path | None = typer.Option(
        None,
        "--out",
        help="Base output WAV path. If omitted, defaults to <json-dir>/<json-stem>.wav.",
    ),
    language: str = typer.Option("en", "--lang"),
    device: str = typer.Option("", "--device", help="e.g. 'cpu', 'cuda', 'mps' (if supported)"),
    pause_ms: int = typer.Option(250, "--pause-ms"),
    part_minutes: float = typer.Option(30.0, "--part-minutes", help="Split output into N-minute WAV parts."),
    chapter: int = typer.Option(-1, "--chapter", help="Render one chapter index only; -1 renders all chapters."),
    max_units: int = typer.Option(
        0, "--max-units", help="Optional cap for quick tests; 0 means render all selected units."
    ),
    resume: bool = typer.Option(
        True,
        "--resume/--no-resume",
        help="Resume from completed units using a local checkpoint manifest.",
    ),
):
    """
    Synthesize a full audiobook WAV from extracted book.json.
    """
    from epub2audiobook.pipeline.tts_xtts import XTTSCloner, XTTSOptions

    data = json.loads(json_path.read_text(encoding="utf-8"))
    chapters = data.get("chapters", [])
    if not chapters:
        raise typer.BadParameter("No chapters found in JSON.")

    if chapter >= 0:
        if chapter >= len(chapters):
            raise typer.BadParameter(f"Chapter index {chapter} is out of range (0..{len(chapters)-1}).")
        selected = [chapters[chapter]]
    else:
        selected = chapters

    texts = _book_texts_from_chapters(selected)

    if max_units > 0:
        texts = texts[:max_units]

    if not texts:
        raise typer.BadParameter("No narration/chunk text found to synthesize.")

    if out_wav is None:
        out_wav = json_path.with_suffix(".wav")

    opts = XTTSOptions(language=language, speaker_wav=speaker_wav)
    cloner = XTTSCloner(opts=opts, device=device or None)

    units_dir = ensure_dir(out_wav.parent / f".{out_wav.stem}_units")
    state_path = out_wav.parent / f".{out_wav.stem}.tts_state.json"

    signature = _compute_resume_signature(
        texts=texts,
        speaker_wav=speaker_wav,
        language=language,
        model_name=opts.model_name,
    )

    state = _read_state(state_path) if resume else {}
    can_resume = bool(state) and state.get("signature") == signature and state.get("total_units") == len(texts)
    if state and not can_resume and resume:
        print("[yellow]Resume checkpoint mismatch detected; starting a fresh render for this output.[/yellow]")

    completed = set(state.get("completed_units", [])) if can_resume else set()
    unit_paths: list[Path] = []

    for idx, text in enumerate(track(texts, description="Synthesizing units", transient=False)):
        unit_path = units_dir / f"unit_{idx:06d}.wav"
        unit_paths.append(unit_path)
        if idx in completed and unit_path.exists() and unit_path.stat().st_size > 0:
            continue

        tmp_unit = unit_path.with_name(f"{unit_path.stem}.tmp{unit_path.suffix or '.wav'}")
        cloner.synth_to_wav(text, tmp_unit)
        tmp_unit.replace(unit_path)
        completed.add(idx)

        state = {
            "version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "input_json": str(json_path),
            "output_base_wav": str(out_wav),
            "units_dir": str(units_dir),
            "signature": signature,
            "total_units": len(texts),
            "completed_units": sorted(completed),
            "settings": {
                "speaker_wav": str(speaker_wav),
                "language": language,
                "model_name": opts.model_name,
                "pause_ms": pause_ms,
                "part_minutes": part_minutes,
                "device": device or "auto",
            },
        }
        _write_state(state_path, state)

    missing = [idx for idx, path in enumerate(unit_paths) if not path.exists() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Missing synthesized unit files after render: {missing[:10]}")

    parts = _write_wav_parts_from_units(unit_paths, pause_ms=pause_ms, out_wav=out_wav, part_minutes=part_minutes)

    state = {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "input_json": str(json_path),
        "output_base_wav": str(out_wav),
        "units_dir": str(units_dir),
        "signature": signature,
        "total_units": len(texts),
        "completed_units": sorted(completed),
        "settings": {
            "speaker_wav": str(speaker_wav),
            "language": language,
            "model_name": opts.model_name,
            "pause_ms": pause_ms,
            "part_minutes": part_minutes,
            "device": device or "auto",
        },
        "output_parts": [str(p) for p in parts],
    }
    _write_state(state_path, state)

    if part_minutes > 0:
        print(f"[green]Audiobook WAV parts created[/green] ✅ ({len(parts)} files)")
        for p in parts:
            print(str(p))
    else:
        print(f"[green]Audiobook WAV created[/green] ✅ {out_wav}")

    print(f"Units rendered: {len(texts)}")
    print(f"Checkpoint: {state_path}")
