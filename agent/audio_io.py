"""Microphone listening with voice-activity detection (VAD), and audio playback.

The microphone runs all the time in a background stream. Each 30 ms frame is marked as speech or
silence (webrtcvad if installed, otherwise an energy detector calibrated to the room noise).
A customer turn starts when speech is heard and ends after `end_of_speech_ms` of silence.
"""
import queue
import threading
import time
from collections import deque

import numpy as np

FRAME_MS = 30

try:
    import webrtcvad  # pip install webrtcvad-wheels
except ImportError:
    webrtcvad = None


def resample(x, sr_from, sr_to):
    if sr_from == sr_to or len(x) == 0:
        return x.astype(np.float32)
    try:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(sr_from), int(sr_to))
        return resample_poly(x, sr_to // g, sr_from // g).astype(np.float32)
    except ImportError:
        n = int(round(len(x) * sr_to / sr_from))
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


class SpeechDetector:
    """Decides, frame by frame, whether the customer is talking."""

    def __init__(self, sr=16000, sensitivity=2, energy_factor=3.0):
        self.sr = sr
        self.energy_factor = energy_factor
        self.noise = 0.003           # running estimate of room-noise RMS
        self.peak = 0.0              # how loud the customer speaks (decays slowly)
        self.vad = None
        if webrtcvad is not None and sr in (8000, 16000, 32000, 48000):
            self.vad = webrtcvad.Vad(int(sensitivity))

    def calibrate(self, frames):
        if frames:
            rms = [float(np.sqrt(np.mean(f ** 2))) for f in frames]
            self.noise = max(np.median(rms), 1e-4)

    def is_speech(self, frame, louder=1.0):
        rms = float(np.sqrt(np.mean(frame ** 2)))
        # speech must be well above the room noise AND near how loud this customer actually talks,
        # so a TV or traffic that starts mid-call doesn't keep the turn open forever
        # (capped, so one loud word or a noisy patch can't raise the bar above normal speech)
        loud = rms > max(min(max(self.noise * self.energy_factor * louder, self.peak * 0.3), 0.03 * louder), 0.002)
        if not loud:
            self.noise = 0.995 * self.noise + 0.005 * rms   # slowly track background noise
        else:
            self.noise += 0.002 * (rms - self.noise)       # steady loud noise slowly becomes the new floor
            self.peak = max(self.peak, rms)
        self.peak *= 0.9995                                # forget the peak over ~40 s
        if self.vad is not None:
            pcm = (np.clip(frame, -1, 1) * 32767).astype(np.int16).tobytes()
            try:
                return loud and self.vad.is_speech(pcm, self.sr)
            except Exception:
                return loud
        return loud


class Microphone:
    """Background microphone stream that hands out complete customer turns."""

    def __init__(self, sr=16000, device=None, end_of_speech_ms=800, min_speech_ms=250,
                 max_turn_seconds=20, sensitivity=2, energy_factor=3.0):
        import sounddevice as sd
        self.sd = sd
        self.sr = sr
        self.device = device
        self.frame_len = int(sr * FRAME_MS / 1000)
        self.end_frames = max(1, end_of_speech_ms // FRAME_MS)
        self.min_frames = max(1, min_speech_ms // FRAME_MS)
        self.max_frames = int(max_turn_seconds * 1000 / FRAME_MS)
        self.detector = SpeechDetector(sr, sensitivity, energy_factor)
        self.frames = queue.Queue()
        self.stream = None
        self.device_sr = sr
        self._buf = np.zeros(0, dtype=np.float32)

    # ---- stream ----
    def _callback(self, indata, n, t, status):
        x = indata[:, 0].astype(np.float32)
        if self.device_sr != self.sr:
            x = resample(x, self.device_sr, self.sr)
        self._buf = np.concatenate([self._buf, x])
        while len(self._buf) >= self.frame_len:
            self.frames.put(self._buf[:self.frame_len].copy())
            self._buf = self._buf[self.frame_len:]

    def start(self):
        try:
            self.stream = self.sd.InputStream(samplerate=self.sr, channels=1, dtype="float32",
                                              blocksize=self.frame_len, device=self.device,
                                              callback=self._callback)
            self.stream.start()
        except Exception:
            # some sound cards don't support 16 kHz: record at their own rate and resample
            info = self.sd.query_devices(self.device, "input")
            self.device_sr = int(info["default_samplerate"])
            self.stream = self.sd.InputStream(samplerate=self.device_sr, channels=1, dtype="float32",
                                              device=self.device, callback=self._callback)
            self.stream.start()
        return self

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def flush(self):
        while not self.frames.empty():
            try:
                self.frames.get_nowait()
            except queue.Empty:
                break

    def calibrate(self, seconds=1.0):
        """Measure room noise. Stay quiet for a second."""
        self.flush()
        frames, n = [], int(seconds * 1000 / FRAME_MS)
        while len(frames) < n:
            frames.append(self.frames.get())
        self.detector.calibrate(frames)
        return self.detector.noise

    # ---- turn taking ----
    def listen(self, timeout=None, stop_event=None, on_speech_start=None, initial=None):
        """Block until the customer says something and stops. Returns float32 audio, or None on timeout.
        `initial` = frames already heard (after the customer interrupted the agent)."""
        pre = deque(maxlen=10)           # 300 ms before speech starts, so the first word isn't cut
        voiced, silent, collected = 0, 0, list(initial or [])
        speaking = bool(initial)
        n_voiced = len(collected)
        last_frame = time.time()
        started = time.time()
        while True:
            if stop_event is not None and stop_event.is_set():
                return None
            try:
                f = self.frames.get(timeout=0.1)
            except queue.Empty:
                f = None
            if f is None:
                if not speaking and timeout and time.time() - started > timeout:
                    return None
                if speaking and time.time() - last_frame > 2.0:   # audio stream stalled: use what we have
                    return np.concatenate(collected) if n_voiced >= self.min_frames else None
                continue
            last_frame = time.time()
            s = self.detector.is_speech(f)
            if not speaking:
                pre.append(f)
                voiced = voiced + 1 if s else 0
                if voiced >= 3:                       # 90 ms of speech = the customer started talking
                    speaking = True
                    collected = list(pre)
                    silent, n_voiced = 0, 3
                    if on_speech_start:
                        on_speech_start()
                elif timeout and time.time() - started > timeout:
                    return None
                continue
            collected.append(f)
            silent = 0 if s else silent + 1
            n_voiced += 1 if s else 0
            if silent >= self.end_frames or len(collected) >= self.max_frames:
                if n_voiced < self.min_frames:           # a click or cough: keep listening
                    speaking, voiced, collected, pre = False, 0, [], deque(maxlen=10)
                    continue
                return np.concatenate(collected[:len(collected) - silent + 5])


class Speaker:
    """Plays the agent's voice. Can be interrupted (barge-in)."""

    def __init__(self, device=None):
        import sounddevice as sd
        self.sd = sd
        self.device = device
        self.interrupt = threading.Event()

    def play(self, audio, sr, mic=None, barge_in=False):
        """Play audio. With barge_in, stop as soon as the customer starts talking.
        Returns the frames heard during an interruption (so the customer's first words aren't lost)."""
        self.interrupt.clear()
        if len(audio) == 0:
            return None
        self.sd.play(audio, sr, device=self.device)
        duration = len(audio) / sr
        start = time.time()
        heard, voiced = [], 0
        while time.time() - start < duration + 0.05:
            if self.interrupt.is_set():
                break
            if mic is not None:
                try:
                    f = mic.frames.get(timeout=0.03)
                except queue.Empty:
                    continue
                if barge_in:
                    # louder threshold while the agent is talking, to ignore its own echo
                    if mic.detector.is_speech(f, louder=2.5):
                        voiced += 1
                        heard.append(f)
                        if voiced >= 6:          # 180 ms of clear speech = interruption
                            self.sd.stop()
                            return heard
                    else:
                        voiced, heard = 0, []
            else:
                time.sleep(0.03)
        self.sd.wait()
        if mic is not None:
            mic.flush()       # drop anything the mic picked up from the speakers
        return None


def list_devices():
    import sounddevice as sd
    print(sd.query_devices())
    print(f"\nDefault input: {sd.default.device[0]}   Default output: {sd.default.device[1]}")
