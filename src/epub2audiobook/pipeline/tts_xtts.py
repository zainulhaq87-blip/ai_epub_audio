from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
import io
import os
from pathlib import Path
import re
from typing import List, Optional
import warnings

# Suppress known third-party deprecation warnings before importing TTS/jieba
warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated as an API.*")

import numpy as np
from rich import print
from rich.progress import track
import soundfile as sf
from TTS.api import TTS


@dataclass
class XTTSOptions:
    model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    language: str = "en"
    speaker_wav: Path = Path("data/voice_samples/narrator.wav")
    # Safety margins (XTTS hard limit is 400 tokens)
    max_tokens: int = 360
    max_chars_soft: int = 220
    # speed control is limited in XTTS; we’ll handle pacing mostly via chunking/pauses


class XTTSCloner:
    def __init__(self, opts: Optional[XTTSOptions] = None, device: Optional[str] = None):
        self.opts = opts or XTTSOptions()
        self._configure_quiet_runtime()
        # Torch >=2.6 defaults torch.load(weights_only=True), which breaks current Coqui checkpoints.
        # We only load local model files from trusted sources in this pipeline.
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        print("[cyan]Loading XTTS voice cloning model...[/cyan] (this may take 2-5 minutes on first run)")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.tts = TTS(self.opts.model_name)
        if device:
            self.tts.to(device)
        print("[green]✅ Model loaded successfully![/green]")

    def _configure_quiet_runtime(self) -> None:
        warnings.filterwarnings("ignore", message=".*TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD detected.*")

    def _synthesize(self, text: str) -> np.ndarray:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            wav = self.tts.tts(
                text=text,
                speaker_wav=str(self.opts.speaker_wav),
                language=self.opts.language,
            )
        return np.asarray(wav, dtype=np.float32)

    def _count_tokens(self, text: str) -> int:
        tok = self.tts.synthesizer.tts_model.tokenizer  # type: ignore[attr-defined]
        return len(tok.encode(text.strip().lower(), lang=self.opts.language))

    def _split_to_safe_segments(self, text: str) -> List[str]:
        """
        Split text into segments that satisfy BOTH:
        - token count <= max_tokens
        - char count under a soft ceiling to avoid truncation warnings
        """
        text = (text or "").strip()
        if not text:
            return []

        sent_split = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
        sents = [s.strip() for s in sent_split.split(text) if s.strip()]
        if not sents:
            sents = [text]

        segments: List[str] = []
        buf: List[str] = []

        def is_safe(candidate: str) -> bool:
            return len(candidate) <= self.opts.max_chars_soft and self._count_tokens(candidate) <= self.opts.max_tokens

        def flush() -> None:
            if buf:
                segments.append(" ".join(buf).strip())
                buf.clear()

        for s in sents:
            candidate = (" ".join(buf + [s])).strip()
            if candidate and is_safe(candidate):
                buf.append(s)
                continue

            flush()

            if is_safe(s):
                segments.append(s)
                continue

            words = s.split()
            wbuf: List[str] = []
            for w in words:
                cand2 = (" ".join(wbuf + [w])).strip()
                if cand2 and is_safe(cand2):
                    wbuf.append(w)
                else:
                    if wbuf:
                        segments.append(" ".join(wbuf).strip())
                        wbuf = [w]
                    else:
                        # Single oversized token: keep it to avoid dropping content.
                        segments.append(w)
                        wbuf = []
            if wbuf:
                segments.append(" ".join(wbuf).strip())

        flush()
        return [s for s in segments if s.strip()]

    def synth_to_wav(self, text: str, out_wav: Path) -> Path:
        out_wav.parent.mkdir(parents=True, exist_ok=True)

        safe_segments = self._split_to_safe_segments(text)
        wavs = [self._synthesize(seg) for seg in safe_segments]
        wav = np.concatenate(wavs) if wavs else np.zeros((0,), dtype=np.float32)

        # Coqui returns a numpy array waveform at model sample rate
        sr = self.tts.synthesizer.output_sample_rate
        sf.write(str(out_wav), wav, sr)
        return out_wav

    def synth_texts_to_wav(self, texts: List[str], out_wav: Path, pause_ms: int = 250) -> Path:
        out_wav.parent.mkdir(parents=True, exist_ok=True)

        segments: List[np.ndarray] = []
        sr = self.tts.synthesizer.output_sample_rate
        pause_samples = int(sr * max(pause_ms, 0) / 1000)
        silence = np.zeros(pause_samples, dtype=np.float32) if pause_samples else None

        for text in track(texts, description="Synthesizing audiobook", transient=False):
            clean = (text or "").strip()
            if not clean:
                continue
            for safe_segment in self._split_to_safe_segments(clean):
                segments.append(self._synthesize(safe_segment))
            if silence is not None:
                segments.append(silence)

        if not segments:
            raise ValueError("No non-empty text segments were provided for synthesis.")

        audio = np.concatenate(segments)
        sf.write(str(out_wav), audio, sr)
        return out_wav

    def synth_texts_to_wav_parts(
        self,
        texts: List[str],
        out_wav: Path,
        *,
        part_minutes: float = 30.0,
        pause_ms: int = 250,
    ) -> List[Path]:
        """
        Synthesize texts and save rolling WAV parts:
        <out_wav.stem>_1.wav, <out_wav.stem>_2.wav, ...
        """
        out_wav.parent.mkdir(parents=True, exist_ok=True)

        sr = self.tts.synthesizer.output_sample_rate
        part_limit_samples = int(sr * max(part_minutes, 0.0) * 60)
        if part_limit_samples <= 0:
            self.synth_texts_to_wav(texts, out_wav, pause_ms=pause_ms)
            return [out_wav]

        pause_samples = int(sr * max(pause_ms, 0) / 1000)
        silence = np.zeros(pause_samples, dtype=np.float32) if pause_samples else None

        part_idx = 1
        current_segments: List[np.ndarray] = []
        current_samples = 0
        written: List[Path] = []

        def write_part() -> None:
            nonlocal part_idx, current_segments, current_samples
            if not current_segments:
                return
            out_part = out_wav.with_name(f"{out_wav.stem}_{part_idx}{out_wav.suffix or '.wav'}")
            audio = np.concatenate(current_segments)
            sf.write(str(out_part), audio, sr)
            written.append(out_part)
            part_idx += 1
            current_segments = []
            current_samples = 0

        def append_audio(arr: np.ndarray) -> None:
            nonlocal current_samples
            arr_len = len(arr)
            if arr_len == 0:
                return
            if current_samples > 0 and current_samples + arr_len > part_limit_samples:
                write_part()
            current_segments.append(arr)
            current_samples += arr_len
            if current_samples >= part_limit_samples:
                write_part()

        for text in track(texts, description="Synthesizing audiobook", transient=False):
            clean = (text or "").strip()
            if not clean:
                continue
            for safe_segment in self._split_to_safe_segments(clean):
                append_audio(self._synthesize(safe_segment))
            if silence is not None:
                append_audio(silence)

        write_part()
        if not written:
            raise ValueError("No non-empty text segments were provided for synthesis.")
        return written
