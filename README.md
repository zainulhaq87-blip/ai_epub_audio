# epub2audiobook

Convert an EPUB into:
- narration-ready text + JSON
- cloned-voice WAV output using Coqui XTTS

## Requirements

- macOS/Linux
- `uv` installed: <https://docs.astral.sh/uv/>
- Python `3.11` (project is pinned to `>=3.11,<3.12`)

Main Python packages used:
- `ebooklib`, `beautifulsoup4`, `lxml`
- `langdetect`
- `typer`, `rich`
- `TTS` (Coqui XTTS), `torchcodec`, `soundfile`, `numpy`

## Project Setup (uv)

From the repo root:

```bash
cd epub2audiobook
```

Set Python and create environment:

```bash
uv venv --python 3.11
```

Install dependencies:

```bash
uv sync
```

Check CLI is available:

```bash
uv run epub2audiobook --help
```

## Directory Inputs/Outputs

- Input EPUB: `data/input_epubs/<book>.epub`
- Voice sample WAV: `data/voice_samples/narrator.wav`
- Extracted outputs: `data/work/<BookTitle>/book.json`, `book.txt`
- Audio output: any path you pass with `--out`

Create voice-sample folder once:

```bash
mkdir -p data/voice_samples
```

## 1) Generate Text + JSON from EPUB

```bash
uv run epub2audiobook extract "data/input_epubs/Night (by Elie Wiesel).epub" -o data/work --expand-abbrev
```

This runs ingest + normalization + chunking + narration metadata and writes:
- `data/work/Night/book.json`
- `data/work/Night/book.txt`

## 2) Prepare the Speaker Voice Sample (`narrator.wav`)

You need a clean reference voice recording for cloning.

Recommended:
- 15 to 60 seconds
- single speaker only
- quiet room
- no music/effects
- WAV format

Place it at:

`data/voice_samples/narrator.wav`

If you have another audio file, convert it to WAV with ffmpeg:

```bash
ffmpeg -i input_audio.mp3 -ac 1 -ar 22050 data/voice_samples/narrator.wav
```

## 3) Generate a Quick Voice Test WAV

```bash
uv run epub2audiobook tts-test \
  --speaker-wav data/voice_samples/narrator.wav \
  --out data/work/tts_test.wav \
  --lang en \
  --device cpu
```

Custom text:

```bash
uv run epub2audiobook tts-test \
  --text "This is my narration voice test." \
  --speaker-wav data/voice_samples/narrator.wav \
  --out data/work/tts_test.wav \
  --device cpu
```

## 4) Generate Full Book WAV

After `extract`, render the whole book from JSON:

```bash
uv run epub2audiobook tts-book data/work/Night/book.json \
  --speaker-wav data/voice_samples/narrator.wav \
  --out data/work/Night/book.wav \
  --lang en \
  --device cpu
```

Useful options:
- `--chapter <index>` render one chapter only
- `--max-units <n>` render only first N units (fast smoke test)
- `--pause-ms <n>` pause inserted between synthesized units

Example smoke test:

```bash
uv run epub2audiobook tts-book data/work/Night/book.json \
  --speaker-wav data/voice_samples/narrator.wav \
  --out data/work/Night/book_sample.wav \
  --device cpu \
  --max-units 3
```

## Notes

- First XTTS run downloads model files and can take time.
- CPU inference is slower; GPU/MPS can be faster if supported.
- If you see environment issues, rerun:

```bash
uv sync
```
