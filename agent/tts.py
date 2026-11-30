"""The agent's voice. Text-to-speech with caching, and your own recordings for any line.

Every sentence is cached on disk the first time it's generated, and all fixed script lines are
generated at start-up, so during the call most replies play instantly.
"""
import asyncio
import glob
import hashlib
import os
import threading
import time

import numpy as np

PIPER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "piper")
EDGE_FALLBACK_VOICE = "en-US-JennyNeural"     # used if piper fails, since piper voice names aren't edge voices
OUT_SR = 24000
GAP = np.zeros(int(0.12 * OUT_SR), dtype=np.float32)   # short pause between sentences
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


def load_audio(path, sr):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def _load_extra(json_path):
    """Our own optional keys in a piper voice's .onnx.json:
    "sentence_silence": seconds of pause between sentences (like piper's --sentence-silence);
    "eq": soften a harsh voice, e.g. {"presence_hz": 3200, "presence_db": -5, "presence_q": 1.0, "lowpass_hz": 7000}."""
    import json
    try:
        with open(json_path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _apply_eq(path, eq):
    import soundfile as sf
    from scipy.signal import butter, lfilter
    y, sr = sf.read(path, dtype="float32")
    if eq.get("presence_db"):                     # RBJ peaking filter: cut the pinched/nasal band
        f0, q = eq.get("presence_hz", 3200), eq.get("presence_q", 1.0)
        A = 10 ** (eq["presence_db"] / 40)
        w = 2 * np.pi * f0 / sr
        al = np.sin(w) / (2 * q)
        b = [1 + al * A, -2 * np.cos(w), 1 - al * A]
        a = [1 + al / A, -2 * np.cos(w), 1 - al / A]
        y = lfilter(np.array(b) / a[0], np.array(a) / a[0], y)
    if eq.get("lowpass_hz") and eq["lowpass_hz"] < sr / 2:
        b, a = butter(2, eq["lowpass_hz"] / (sr / 2))
        y = lfilter(b, a, y)
    peak = np.abs(y).max()
    target = float(eq.get("peak", 0.7))           # ~-3 dBFS: headroom so phone codecs/carriers don't distort
    if peak > target:
        y = y * (target / peak)
    sf.write(path, y.astype(np.float32), sr, subtype="PCM_16")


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
        self._piper_voice = None
        self.recorded_sub = ""        # the live flow's own folder inside recorded_dir (set by the web app)

    # ---- engines ----
    def _edge(self, text, path):
        import edge_tts
        voice = self.voice if "Neural" in self.voice else EDGE_FALLBACK_VOICE

        async def run():
            await edge_tts.Communicate(text, voice, rate=self.rate).save(path)
        asyncio.run(run())

    def _piper(self, text, path):
        """Runs on this machine: no internet, ~0.06 s per second of speech on 8 cores.
        voice = a model name in models/piper, e.g. en_US-amy-medium (python -m piper.download_voices NAME)."""
        import wave
        from piper import PiperVoice
        if self._piper_voice is None:
            self._piper_voice = PiperVoice.load(os.path.join(PIPER_DIR, self.voice + ".onnx"))
            extra = _load_extra(os.path.join(PIPER_DIR, self.voice + ".onnx.json"))
            self._piper_eq = extra.get("eq") or None
            self._piper_gap = float(extra.get("sentence_silence") or 0)   # like piper's --sentence-silence
        with wave.open(path, "wb") as wf:
            first = True
            for chunk in self._piper_voice.synthesize(text):
                if first:
                    wf.setframerate(chunk.sample_rate)
                    wf.setsampwidth(chunk.sample_width)
                    wf.setnchannels(chunk.sample_channels)
                else:
                    wf.writeframes(b"\0" * (int(self._piper_gap * chunk.sample_rate)
                                            * chunk.sample_width * chunk.sample_channels))
                first = False
                a = np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16).astype(np.float32)
                n = min(int(0.015 * chunk.sample_rate), len(a) // 4)   # 15 ms fades: no click at the pause
                if n > 0:
                    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
                    a[:n] *= ramp
                    a[-n:] *= ramp[::-1]
                wf.writeframes(a.astype(np.int16).tobytes())
        if self._piper_eq:
            _apply_eq(path, self._piper_eq)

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
        engines = [self.engine]          # no fallback to Microsoft voices: the voice stays the same on every line
        last = None
        for eng in engines:
            path = path_base + (".wav" if eng in ("pyttsx3", "piper") else ".mp3")
            tmp = path_base + ".part" + os.path.splitext(path)[1]   # rename when complete: no half-written cache
            try:
                {"edge": self._edge, "gtts": self._gtts, "pyttsx3": self._offline, "piper": self._piper}[eng](text, tmp)
                if os.path.exists(tmp) and os.path.getsize(tmp) > 0:
                    os.replace(tmp, path)
                    if eng != self.engine:
                        print(f"[tts] {self.engine} failed, used {eng} instead ({last})")
                    return path
            except Exception as e:      # no internet, engine not installed ...
                last = e
        raise RuntimeError(f"No text-to-speech engine worked: {last}")

    def _settings_tag(self):
        """For piper voices with our own settings (eq / sentence_silence): a fingerprint of the voice's
        .onnx.json, so changing its settings makes fresh audio instead of replaying old cached files."""
        if self.engine != "piper":
            return ""
        if not hasattr(self, "_tag"):
            self._tag = ""
            try:
                with open(os.path.join(PIPER_DIR, self.voice + ".onnx.json"), "rb") as f:
                    raw = f.read()
                if b'"eq"' in raw or b'"sentence_silence"' in raw:
                    self._tag = "#" + hashlib.md5(raw).hexdigest()[:8]
            except OSError:
                pass
        return self._tag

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
        mem_key = rec or f"{self.engine}|{self.voice}{self._settings_tag()}|{self.rate}|{text}"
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
        """Make every line ahead of time (disk cache + memory), so no reply waits for text-to-speech.
        Returns the thread when run in the background, so start-up can wait for it."""
        def work():
            t0, failed = time.time(), 0
            for key, text in segments:
                for attempt in range(3):            # edge sometimes times out: try again before giving up
                    try:
                        self.sentence(key, text)
                        break
                    except Exception as e:          # one bad line must not stop the rest
                        if attempt == 2:
                            failed += 1
                            print(f"[tts] could not prepare '{key}': {e}")
                        else:
                            time.sleep(1 + attempt)
            if len(segments) > 3:
                print(f"🔊 {len(segments) - failed} voice lines ready in {time.time() - t0:.1f}s"
                      + (f" ({failed} failed)" if failed else ""))
        if background:
            th = threading.Thread(target=work, daemon=True)
            th.start()
            return th
        work()
        return None

    def save(self, audio, sr, path):
        import soundfile as sf
        sf.write(path, audio, sr)
