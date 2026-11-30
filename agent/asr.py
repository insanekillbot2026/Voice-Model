"""Speech-to-text. Uses faster-whisper (fast on CPU) if installed, otherwise Hugging Face Whisper."""
import os
import threading
import time
from collections import deque
from typing import Any

import numpy as np


def auto_workers(cpu_threads):
    """How many callers can be transcribed at the same moment: every core busy, none shared.
    8 cores with 2 threads each = 4 at once; 16 cores = 8 at once."""
    cores = os.cpu_count() or 2
    return max(2, cores // max(1, int(cpu_threads or 1)))


class Transcriber:
    model: Any  # faster-whisper WhisperModel or transformers pipeline, depending on backend

    def __init__(self, model="base.en", device="cpu", language="en", compute_type="auto", cpu_threads=0, workers=1):
        self.language = language
        if str(workers).lower() == "auto":
            workers = auto_workers(cpu_threads)
        self.workers = max(1, int(workers or 1))
        # a gate with as many places as workers: a turn's wait in the queue is measured, not hidden
        self._gate = threading.BoundedSemaphore(self.workers)
        self._times = deque(maxlen=500)      # (time, waited s, ran s, audio s) of recent turns, for /api/stats
        self.busy = 0
        self.backend = None
        self.english_only = False
        try:
            from faster_whisper import WhisperModel
            if compute_type == "auto":
                compute_type = "float16" if device == "cuda" else "int8"
            # one thread per physical core is fastest on small CPUs (hyper-threads only add contention)
            # workers > 1: several callers are transcribed at the same time instead of queueing behind each other
            self.model = WhisperModel(model, device=device, compute_type=compute_type, cpu_threads=cpu_threads,
                                      num_workers=self.workers)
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
        t0 = time.time()
        with self._gate:
            t1 = time.time()
            self.busy += 1
            try:
                return self._transcribe(audio, sr)
            finally:
                self.busy -= 1
                self._times.append((t1, t1 - t0, time.time() - t1, len(audio) / sr))

    def load(self, window_s=600):
        """Speech-to-text timings over the last `window_s` seconds: is the server keeping up?"""
        now = time.time()
        rows = [r for r in list(self._times) if now - r[0] <= window_s]
        def pct(vals, q):
            vals = sorted(vals)
            return round(vals[min(len(vals) - 1, int(q * len(vals)))], 2) if vals else 0.0
        wait, run = [r[1] for r in rows], [r[2] for r in rows]
        return {"workers": self.workers, "busy_now": self.busy, "turns": len(rows), "window_s": window_s,
                "wait_p50": pct(wait, .5), "wait_p95": pct(wait, .95), "wait_max": pct(wait, 1),
                "run_p50": pct(run, .5), "run_p95": pct(run, .95),
                "reply_delay_p95": pct([a + b for a, b in zip(wait, run)], .95)}

    def _transcribe(self, audio, sr):
        if self.backend == "faster-whisper":
            # vad_filter skips background noise: faster, and no invented words in silence
            segments, _ = self.model.transcribe(audio, language=self.language, beam_size=1,
                                                vad_filter=True, vad_parameters={"min_silence_duration_ms": 300},
                                                condition_on_previous_text=False, without_timestamps=True)
            return " ".join(s.text.strip() for s in segments).strip()
        kwargs = {} if (self.english_only or not self.language) else {"generate_kwargs": {"language": self.language}}
        return self.model({"raw": audio, "sampling_rate": sr}, **kwargs)["text"].strip()
