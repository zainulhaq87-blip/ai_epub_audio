from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf
from TTS.api import TTS


@dataclass
class XTTSOptions:
    model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    language: str = "en"
    speaker_wav: Path = Path("data/voice_samples/narrator.wav")
    # speed control is limited in XTTS; we’ll handle pacing mostly via chunking/pauses


class XTTSCloner:
    def __init__(self, opts: Optional[XTTSOptions] = None, device: Optional[str] = None):
        self.opts = opts or XTTSOptions()
        # Torch >=2.6 defaults torch.load(weights_only=True), which breaks current Coqui checkpoints.
        # We only load local model files from trusted sources in this pipeline.
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        self.tts = TTS(self.opts.model_name)
        if device:
            self.tts.to(device)

    def synth_to_wav(self, text: str, out_wav: Path) -> Path:
        out_wav.parent.mkdir(parents=True, exist_ok=True)

        wav = self.tts.tts(
            text=text,
            speaker_wav=str(self.opts.speaker_wav),
            language=self.opts.language,
        )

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

        for text in texts:
            clean = (text or "").strip()
            if not clean:
                continue
            wav = self.tts.tts(
                text=clean,
                speaker_wav=str(self.opts.speaker_wav),
                language=self.opts.language,
            )
            segments.append(np.asarray(wav, dtype=np.float32))
            if silence is not None:
                segments.append(silence)

        if not segments:
            raise ValueError("No non-empty text segments were provided for synthesis.")

        audio = np.concatenate(segments)
        sf.write(str(out_wav), audio, sr)
        return out_wav
