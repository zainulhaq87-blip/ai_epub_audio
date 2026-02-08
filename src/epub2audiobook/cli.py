from __future__ import annotations

from pathlib import Path
import json

import typer
from rich import print

from epub2audiobook.pipeline.ingest_epub import IngestOptions, ingest_epub
from epub2audiobook.utils.io import ensure_dir, write_json, write_text

app = typer.Typer(no_args_is_help=True)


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
def tts_book(
    json_path: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False),
    speaker_wav: Path = typer.Option(Path("data/voice_samples/narrator.wav"), "--speaker-wav"),
    out_wav: Path = typer.Option(Path("data/work/book.wav"), "--out"),
    language: str = typer.Option("en", "--lang"),
    device: str = typer.Option("", "--device", help="e.g. 'cpu', 'cuda', 'mps' (if supported)"),
    pause_ms: int = typer.Option(250, "--pause-ms"),
    chapter: int = typer.Option(-1, "--chapter", help="Render one chapter index only; -1 renders all chapters."),
    max_units: int = typer.Option(
        0, "--max-units", help="Optional cap for quick tests; 0 means render all selected units."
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

    texts: list[str] = []
    for ch in selected:
        units = ch.get("narration_units") or []
        if units:
            texts.extend([(u.get("text") or "").strip() for u in units if (u.get("text") or "").strip()])
        else:
            chunks = ch.get("chunks") or []
            texts.extend([(c or "").strip() for c in chunks if (c or "").strip()])

    if max_units > 0:
        texts = texts[:max_units]

    if not texts:
        raise typer.BadParameter("No narration/chunk text found to synthesize.")

    opts = XTTSOptions(language=language, speaker_wav=speaker_wav)
    cloner = XTTSCloner(opts=opts, device=device or None)
    cloner.synth_texts_to_wav(texts, out_wav, pause_ms=pause_ms)

    print(f"[green]Audiobook WAV created[/green] ✅ {out_wav}")
    print(f"Units rendered: {len(texts)}")
