"""Speech-to-text. Uses faster-whisper (fast on CPU) if installed, otherwise Hugging Face Whisper."""
from typing import Any

import numpy as np


class Transcriber:
    model: Any  # faster-whisper WhisperModel or transformers pipeline, depending on backend

    def __init__(self, model="base.en", device="cpu", language="en", compute_type="auto", cpu_threads=0):
        self.language = language
        self.backend = None
        self.english_only = False
        try:
            from faster_whisper import WhisperModel
            if compute_type == "auto":
                compute_type = "float16" if device == "cuda" else "int8"
            # one thread per physical core is fastest on small CPUs (hyper-threads only add contention)
            self.model = WhisperModel(model, device=device, compute_type=compute_type, cpu_threads=cpu_threads)
            self.backend = "faster-whisper"
        except ImportError:
            from transformers import pipeline
            name = model if "/" in model else f"openai/whisper-{model}"
            self.model = pipeline("automatic-speech-recognition", model=name,
                                  device=0 if device == "cuda" else -1)
            self.backend = "transformers"
            self.english_only = name.endswith(".en")

    def transcribe(self, audio, sr=16000):
        audio = np.asarray(audio, dtype=np.float32)
        if len(audio) < sr * 0.2:
            return ""
        if self.backend == "faster-whisper":
            # vad_filter skips background noise: faster, and no invented words in silence
            segments, _ = self.model.transcribe(audio, language=self.language, beam_size=1,
                                                vad_filter=True, vad_parameters={"min_silence_duration_ms": 300},
                                                condition_on_previous_text=False, without_timestamps=True)
            return " ".join(s.text.strip() for s in segments).strip()
        kwargs = {} if (self.english_only or not self.language) else {"generate_kwargs": {"language": self.language}}
        return self.model({"raw": audio, "sampling_rate": sr}, **kwargs)["text"].strip()
