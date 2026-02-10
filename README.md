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
- Audio output:
  - default (no `--out`): based on input JSON name, e.g. `My Book.json` -> `My Book_1.wav`, `My Book_2.wav`, ...
  - custom: any base path you pass with `--out` (parts become `<out_stem>_1.wav`, `<out_stem>_2.wav`, ...)

## One Command (Auto EPUB + Extract + Audiobook)

Set your narrator WAV once in `configs/pipeline.toml`:

```toml
[audio]
speaker_wav = "data/voice_samples/narrator.wav"
```

Then, if `data/input_epubs/` contains exactly one `.epub`, run the full pipeline:

```bash
uv run epub2audiobook run-auto
```

This command will:
- auto-detect the single EPUB in `data/input_epubs`
- extract JSON + TXT into `data/work/<BookTitle>/`
- generate audiobook WAV part files from that JSON

Makefile shortcut:

```bash
make audiobook
```

`run-auto` and `make audiobook` both read defaults from `configs/pipeline.toml` (input folder, output folder, speaker WAV, language, device, pause, part length).

## Makefile Usage

Run full pipeline (auto-detect one EPUB, extract, then generate audiobook):

```bash
make audiobook
```

Use a custom config file:

```bash
make audiobook CONFIG=configs/pipeline.toml
```

The Makefile command runs:

```bash
uv run epub2audiobook run-auto --config configs/pipeline.toml --resume
```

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
  --lang en \
  --device cpu
```

With the command above (no `--out`), output files are named from the JSON file stem.
Example: `data/work/Night/book.json` -> `data/work/Night/book_1.wav`, `data/work/Night/book_2.wav`, ...

Useful options:
- `--chapter <index>` render one chapter only
- `--max-units <n>` render only first N units (fast smoke test)
- `--pause-ms <n>` pause inserted between synthesized units
- `--resume/--no-resume` resume interrupted synthesis (default: `--resume`)
- `--part-minutes <n>` set target part length; use `0` for a single WAV

Example smoke test:

```bash
uv run epub2audiobook tts-book data/work/Night/book.json \
  --speaker-wav data/voice_samples/narrator.wav \
  --out data/work/Night/book_sample.wav \
  --device cpu \
  --max-units 3
```

Resume an interrupted run:

```bash
uv run epub2audiobook tts-book data/work/Night/book.json \
  --speaker-wav data/voice_samples/narrator.wav \
  --resume
```

Resume details:
- Unit audio is cached in `.<out_stem>_units/` next to the output files.
- Checkpoint state is stored in `.<out_stem>.tts_state.json`.
- On restart, completed units are skipped and only missing units are synthesized.

## Notes

- First XTTS run downloads model files and can take time.
- CPU inference is slower; GPU/MPS can be faster if supported.
- If you see environment issues, rerun:

```bash
uv sync
```
