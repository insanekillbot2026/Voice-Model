"""The agent's voice. Text-to-speech with caching, and your own recordings for any line.

Every sentence is cached on disk the first time it's generated, and all fixed script lines are
generated at start-up, so during the call most replies play instantly.
"""
import asyncio
import glob
import hashlib
import os
import threading

import numpy as np

OUT_SR = 24000
GAP = np.zeros(int(0.12 * OUT_SR), dtype=np.float32)   # short pause between sentences
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


def load_audio(path, sr):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


class Voice:
    def __init__(self, engine="edge", voice="en-US-GuyNeural", rate="+0%",
                 recorded_lines_dir=None, cache_dir="cache/tts"):
        self.engine = engine
        self.voice = voice
        self.rate = rate
        self.recorded_dir = recorded_lines_dir
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self._lock = threading.Lock()
        self._mem = {}
        self._pyttsx3 = None
        self.recorded_sub = ""        # the live flow's own folder inside recorded_dir (set by the web app)

    # ---- engines ----
    def _edge(self, text, path):
        import edge_tts

        async def run():
            await edge_tts.Communicate(text, self.voice, rate=self.rate).save(path)
        asyncio.run(run())

    def _gtts(self, text, path):
        from gtts import gTTS
        gTTS(text, lang="en").save(path)

    def _offline(self, text, path):
        import pyttsx3
        if self._pyttsx3 is None:
            self._pyttsx3 = pyttsx3.init()
            self._pyttsx3.setProperty("rate", 175)
        self._pyttsx3.save_to_file(text, path)
        self._pyttsx3.runAndWait()

    def _generate(self, text, path_base):
        engines = [self.engine] + [e for e in ("edge", "pyttsx3") if e != self.engine]
        last = None
        for eng in engines:
            path = path_base + (".wav" if eng == "pyttsx3" else ".mp3")
            tmp = path_base + ".part" + os.path.splitext(path)[1]   # rename when complete: no half-written cache
            try:
                {"edge": self._edge, "gtts": self._gtts, "pyttsx3": self._offline}[eng](text, tmp)
                if os.path.exists(tmp) and os.path.getsize(tmp) > 0:
                    os.replace(tmp, path)
                    if eng != self.engine:
                        print(f"[tts] {self.engine} failed, used {eng} instead ({last})")
                    return path
            except Exception as e:      # no internet, engine not installed ...
                last = e
        raise RuntimeError(f"No text-to-speech engine worked: {last}")

    # ---- public ----
    def recorded(self, key):
        if not key or not self.recorded_dir or not os.path.isdir(self.recorded_dir):
            return None
        d = os.path.join(self.recorded_dir, self.recorded_sub) if self.recorded_sub else self.recorded_dir
        for p in glob.glob(os.path.join(glob.escape(d), glob.escape(key) + ".*")):
            if p.lower().endswith(AUDIO_EXTS):
                return p
        return None

    def forget(self, path):
        """Drop a recording from memory after it was replaced or deleted."""
        self._mem.pop(path, None)

    def sentence(self, key, text):
        """Audio for one sentence: your recording if there is one, otherwise cached TTS."""
        rec = self.recorded(key)
        mem_key = rec or f"{self.engine}|{self.voice}|{self.rate}|{text}"
        if mem_key in self._mem:
            return self._mem[mem_key]
        if rec:
            y = load_audio(rec, OUT_SR)
        else:
            h = hashlib.md5(mem_key.encode("utf-8")).hexdigest()[:16]
            base = os.path.join(self.cache_dir, h)
            cached = next((base + e for e in (".mp3", ".wav") if os.path.exists(base + e)), None)
            try:
                if not cached:
                    raise FileNotFoundError
                y = load_audio(cached, OUT_SR)
            except Exception:           # missing or corrupt cache file: make it again
                if cached:
                    print(f"[tts] bad cache file {cached}, regenerating")
                    os.remove(cached)
                with self._lock:
                    path = self._generate(text, base)
                y = load_audio(path, OUT_SR)
        self._mem[mem_key] = y
        return y

    def render(self, segments):
        """segments = [(line_key, text), ...] -> one audio array."""
        parts = []
        for key, text in segments:
            if parts:
                parts.append(GAP)
            parts.append(self.sentence(key, text))
        return (np.concatenate(parts) if parts else np.zeros(0, np.float32)), OUT_SR

    def prewarm(self, segments, background=True):
        def work():
            for key, text in segments:
                try:
                    self.sentence(key, text)
                except Exception as e:
                    print(f"[tts] could not prepare '{key}': {e}")
                    return
        if background:
            threading.Thread(target=work, daemon=True).start()
        else:
            work()

    def save(self, audio, sr, path):
        import soundfile as sf
        sf.write(path, audio, sr)
