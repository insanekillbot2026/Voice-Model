"""Assessment: combines the trained voice model, the transcript and acoustic cues into one customer state."""
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

import numpy as np

CONFUSE_WORDS = r"\b(don't understand|confused|what do you mean|what does|how do i|not sure what|what is that|sorry\?|pardon|huh)\b"
URGENT_WORDS = r"\b(urgent|immediately|right now|asap|emergency)\b"
ESCALATE_WORDS = r"\b(manager|supervisor|lawyer|sue|unacceptable|ridiculous|harass)\b"


def acoustic_features(y, sr=16000):
    """Loudness, pitch variation and speaking time: cheap cues for how agitated the caller is."""
    rms = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
    pitch_var = 0.0
    try:
        import librosa
        f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr, frame_length=1024)
        voiced = f0[(f0 > 70) & (f0 < 390)]
        pitch_var = float(np.std(voiced)) if len(voiced) > 5 else 0.0
    except Exception:
        pass
    frame = int(0.03 * sr)
    n = len(y) // frame
    energies = np.sqrt(np.mean(y[:n * frame].reshape(n, frame) ** 2, axis=1)) if n else np.zeros(1)
    speech_sec = float((energies > max(rms * 0.3, 1e-4)).sum() * 0.03)
    arousal = float(np.clip(0.5 * rms / 0.06 + 0.5 * pitch_var / 60, 0, 1))
    return {"duration_s": round(len(y) / sr, 2), "energy": round(rms, 4), "pitch_var_hz": round(pitch_var, 1),
            "speech_sec": round(speech_sec, 2), "arousal": round(arousal, 3)}


def trim_to_speech(y, sr=16000, pad_s=0.2):
    """Cut the quiet/noisy start and end of a turn, so the models only process the words."""
    f = int(0.02 * sr)
    n = len(y) // f
    if n < 10:
        return y
    e = np.sqrt(np.mean(y[:n * f].reshape(n, f) ** 2, axis=1))
    floor, top = np.percentile(e, 10), np.percentile(e, 95)
    speech = np.where(e > max(floor * 2.5, top * 0.3, 1e-3))[0]
    if not len(speech):
        return y
    pad = int(pad_s / 0.02)
    return y[max(0, speech[0] - pad) * f:min(n, speech[-1] + 1 + pad) * f]


class NoVoiceModel:
    """Stands in for the trained mood model: the call follows the script, mood comes from the words only."""
    labels = ["neutral", "satisfied", "frustrated", "anxious", "confused"]

    def predict(self, y):
        # lean to neutral: with equal scores the loudness bonus made every turn "frustrated"
        return {k: (0.3 if k == "neutral" else 0.175) for k in self.labels}


class Assessor:
    def __init__(self, emotion_model, transcriber, sentiment=None, sr=16000, mood_wait_s=0.6, mood="background"):
        self.emotion = emotion_model
        self.asr = transcriber
        self.sentiment = sentiment
        self.sr = sr
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.bg = ThreadPoolExecutor(max_workers=1)      # background mood scoring, one turn at a time
        self.mood_wait_s = mood_wait_s      # "sync": how long a reply may wait for the voice model
        # sync       = voice model and speech-to-text side by side (fast PCs / GPU)
        # background = words first with the whole CPU, reply, then score the mood for the next turn (slow PCs)
        # off        = no voice model; mood from the words and the voice's loudness only
        self.mood = mood
        self._memo = {}

    def _sentiment(self, text):
        if not self.sentiment or not text.strip():
            return {}
        res = self.sentiment(text[:512], top_k=None)
        if res and isinstance(res[0], list):
            res = res[0]
        return {r["label"].lower(): float(r["score"]) for r in res}

    def _uniform(self):
        return {k: 1.0 / len(self.emotion.labels) for k in self.emotion.labels}

    def assess(self, y, memo=None):
        """memo: a dict kept per call, so background mood results go to the right call."""
        memo = self._memo if memo is None else memo
        if self.mood != "sync":
            return self._assess_words_first(y, memo)
        t0 = time.time()
        y = trim_to_speech(np.asarray(y, dtype=np.float32), self.sr)
        # the voice model and speech-to-text run at the same time
        f_voice = self.pool.submit(self.emotion.predict, y)
        f_text = self.pool.submit(self.asr.transcribe, y, self.sr)
        ac = acoustic_features(y, self.sr)
        transcript = f_text.result()
        try:            # the words matter most: don't hold the reply long for the mood
            voice = f_voice.result(timeout=self.mood_wait_s)
            late = False
        except FuturesTimeout:
            voice = self._uniform()
            late = True
        t_models = time.time() - t0
        out = self.combine(voice, transcript, ac, latency=t_models)
        out["mood_late"] = late
        return out

    def _assess_words_first(self, y, memo):
        t0 = time.time()
        y = trim_to_speech(np.asarray(y, dtype=np.float32), self.sr)
        busy = memo.get("job")
        if busy is not None and not busy.done():
            busy.cancel()                    # never let an old mood job slow down this turn
        transcript = self.asr.transcribe(y, self.sr)
        ac = acoustic_features(y, self.sr)
        voice = memo.get("voice") or self._uniform()       # the mood heard on the previous turn
        out = self.combine(voice, transcript, ac, latency=time.time() - t0)
        out["mood_from"] = "previous turn" if memo.get("voice") else "words only"
        if self.mood == "background" and len(y) >= self.sr * 0.5:
            def score():
                memo["voice"] = self.emotion.predict(y)
            memo["job"] = self.bg.submit(score)
        return out

    def combine(self, voice, transcript, ac, latency=0.0):
        # the small speech models often hear a one-word "No." as "Now."
        transcript = re.sub(r"^\s*now\s*[.!?]?\s*$", "No.", transcript, flags=re.I)
        sent = self._sentiment(transcript)
        t = transcript.lower()
        neg, pos, neu = sent.get("negative", 0), sent.get("positive", 0), sent.get("neutral", 0)
        w_text = 1.0 if sent else 0.0            # without sentiment, the voice model decides alone

        scores = dict(voice)
        if "frustrated" in scores:
            # loud / agitated speech adds weight, but only if the voice model already hears some frustration
            scores["frustrated"] = ((0.85 - 0.30 * w_text) * voice["frustrated"] + 0.30 * w_text * neg
                                    + 0.15 * ac["arousal"] * min(1.0, 3 * voice["frustrated"]))
        if "anxious" in scores:
            scores["anxious"] = (0.65 + 0.20 * (1 - w_text)) * voice["anxious"] + 0.20 * w_text * neg
        if "confused" in scores:
            scores["confused"] = 0.6 * voice["confused"] + 0.25 * float(bool(re.search(CONFUSE_WORDS, t))) \
                                 + 0.15 * float(t.endswith("?") and len(t.split()) <= 6)
        if "satisfied" in scores:
            scores["satisfied"] = (0.6 + 0.4 * (1 - w_text)) * voice["satisfied"] + 0.4 * w_text * pos
        if "neutral" in scores:
            scores["neutral"] = (0.6 + 0.4 * (1 - w_text)) * voice["neutral"] + 0.4 * w_text * neu
        total = sum(scores.values()) or 1.0
        scores = {k: v / total for k, v in scores.items()}
        state = max(scores, key=lambda k: scores[k])
        if isinstance(self.emotion, NoVoiceModel):     # no mood model: every turn is neutral
            scores, state = {"neutral": 1.0}, "neutral"

        words_per_sec = len(transcript.split()) / max(ac["speech_sec"], 0.3)
        urgency = min(1.0, 0.5 * float(bool(re.search(URGENT_WORDS, t))) + 0.3 * float(words_per_sec > 3.3)
                      + 0.2 * ac["arousal"])
        escalate = bool(re.search(ESCALATE_WORDS, t)) or (scores.get("frustrated", 0) > 0.6 and neg > 0.6)
        return {"transcript": transcript, "state": state, "confidence": round(scores[state], 3),
                "state_scores": {k: round(v, 3) for k, v in scores.items()},
                "voice_model": {k: round(v, 3) for k, v in voice.items()},
                "text_sentiment": {k: round(v, 3) for k, v in sent.items()},
                "urgency": round(urgency, 2), "escalate_to_human": escalate,
                "acoustics": ac, "words_per_sec": round(words_per_sec, 2), "latency_s": round(latency, 2)}
