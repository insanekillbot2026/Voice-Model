"""Answering machine detection and the voicemail line, for phone calls.

Runs on the first seconds of audio, before the agent greets. People usually say something short and
wait ("Hello?"); machines talk on. A long opening is checked against the words machines say, so a person
who answers with a full sentence still gets the normal call. Anything uncertain counts as a person.
"""
import re
from collections import namedtuple

import numpy as np

HUMAN, MACHINE, UNKNOWN = "human", "machine", "unknown"

Result = namedtuple("Result", "verdict reason transcript audio no_message spoke")

MACHINE_WORDS = re.compile(
    r"leave (me |us )?(a |your |the )?(detailed |brief |short )?(message|name|number|voicemail)"
    r"|(after|at) the (tone|beep)"
    r"|voice ?mail|mailbox|message bank"
    r"|(can't|cannot|can not|unable to) (come to|take|get to|answer) (the |your |my )?(phone|call)"
    r"|you('ve| have) reached"
    r"|(i'm|i am|we're|we are) (not available|unavailable|away from)"
    r"|(the )?(person|party|number|subscriber) you (are|were|have|'re)? ?(calling|trying|dialed|reached)"
    r"|forwarded to an? automat"
    r"|automated voice messag"
    r"|please record your")

# the machine answered but a message can't be left
NO_MESSAGE_WORDS = re.compile(
    r"mailbox (is |that you .{0,20} is )?full"
    r"|(has|have|is) not (been )?set up"
    r"|(can't|cannot|can not|not) accept(ing)? (any )?(new )?messages"
    r"|not in service|been disconnected")


def looks_like_machine(text):
    return bool(MACHINE_WORDS.search(_clean(text)))


def cannot_take_message(text):
    return bool(NO_MESSAGE_WORDS.search(_clean(text)))


def _clean(text):
    return re.sub(r"[^a-z' ]", " ", (text or "").lower().replace("’", "'"))


class Cadence:
    """Timing of the opening audio. feed() returns None until there's something to act on:
    'silent' nobody spoke, 'short' a short opening then a pause, 'pause' a long opening then a pause,
    'long' the opening just got long (check the words), 'sure' it went on far longer than a person would,
    'timeout' still undecided at the end of the window."""

    def __init__(self, cfg):
        g = lambda k, d: int(cfg.get(k, d))
        self.initial_silence = g("initial_silence_ms", 2000)
        self.after_silence = g("after_greeting_silence_ms", 800)
        self.long = g("long_greeting_ms", 2200)
        self.sure = g("machine_speech_ms", 5000)
        self.limit = g("max_analysis_ms", 7000)
        self.min_speech = 100                 # shorter than this is a click, not someone talking
        self.speech = self.silence = self.elapsed = 0
        self.long_seen = False

    def feed(self, speaking, ms=20):
        self.elapsed += ms
        if speaking:
            self.speech += ms
            self.silence = 0
        else:
            self.silence += ms
        if self.speech < self.min_speech:
            return "silent" if self.elapsed >= self.initial_silence else None
        if self.speech >= self.sure:
            return "sure"
        if not self.long_seen and self.speech >= self.long:
            self.long_seen = True
            return "long"
        if self.silence >= self.after_silence:
            return "pause" if self.long_seen else "short"
        if self.elapsed >= self.limit:
            return "timeout"
        return None


def detect(next_frame, detector, hear, cfg, sr=8000):
    """Watch the opening audio and decide who answered.
    next_frame() = one float32 frame, or None after 200 ms with no audio; hear(frames) = its words."""
    cadence, frames = Cadence(cfg), []

    def result(verdict, reason, text=""):
        return Result(verdict, reason, text, np.concatenate(frames) if frames else None,
                      verdict == MACHINE and cannot_take_message(text), cadence.speech >= cadence.min_speech)

    while True:
        f = next_frame()
        if f is None:
            state = cadence.feed(False, 200)
        else:
            frames.append(f)
            state = cadence.feed(detector.is_speech(f), len(f) * 1000 // sr)
        if state is None:
            continue
        if state == "silent":
            return result(UNKNOWN, "no one spoke first")
        if state == "short":
            return result(HUMAN, f"short greeting {cadence.speech} ms")
        text = hear(frames)
        if looks_like_machine(text) or cannot_take_message(text):
            return result(MACHINE, "machine wording", text)
        if state == "sure":
            return result(MACHINE, f"spoke {cadence.speech} ms without stopping", text)
        if state == "pause":
            return result(HUMAN, f"long greeting {cadence.speech} ms, no machine wording", text)
        if state == "timeout":
            return result(UNKNOWN, "undecided", text)
        # "long": no machine words yet, keep listening


def is_tone(frame, sr=8000, low=300, high=2500, purity=0.75):
    """True when nearly all of this frame's energy sits at one pitch, as in a voicemail beep."""
    if float(np.sqrt(np.mean(frame ** 2))) < 0.005:
        return False
    power = np.abs(np.fft.rfft(frame * np.hanning(len(frame)))) ** 2
    peak = int(np.argmax(power))
    if not low <= peak * sr / len(frame) <= high:
        return False
    return float(power[max(0, peak - 2):peak + 3].sum() / power.sum()) >= purity


def is_ringback(frame, sr=8000, low=350, high=600, purity=0.7):
    """True when nearly all of this frame's energy is in the US ringing tone's band (440 + 480 Hz)."""
    if float(np.sqrt(np.mean(frame ** 2))) < 0.002:
        return False
    power = np.abs(np.fft.rfft(frame * np.hanning(len(frame)))) ** 2
    freqs = np.fft.rfftfreq(len(frame), 1 / sr)
    return float(power[(freqs >= low) & (freqs <= high)].sum() / max(power.sum(), 1e-12)) >= purity


class RingWatch:
    """feed() turns True once the ringing tone has played for `need_ms`; a brief dropout doesn't start over."""

    def __init__(self, need_ms=800, sr=8000):
        self.need, self.sr, self.run = need_ms, sr, 0

    def feed(self, frame):
        ms = len(frame) * 1000 // self.sr
        self.run = self.run + ms if is_ringback(frame, self.sr) else max(0, self.run - ms * 2)
        return self.run >= self.need


def wait_for_beep(next_frame, detector, cfg, sr=8000):
    """Wait out the machine's greeting, so the message lands on the recording.
    Returns 'beep', 'silence' (the greeting stopped and no beep came) or 'timeout'."""
    silence_end = int(cfg.get("beep_silence_ms", 2000))
    limit = int(cfg.get("beep_wait_ms", 30000))
    need = int(cfg.get("beep_min_ms", 200))
    elapsed = quiet = tone = 0
    heard_beep = False
    while elapsed < limit:
        f = next_frame()
        if f is None:
            elapsed += 200
            quiet += 200
        else:
            ms = len(f) * 1000 // sr
            elapsed += ms
            if is_tone(f, sr):
                tone += ms
                quiet = 0
                heard_beep = heard_beep or tone >= need
                continue
            tone = 0
            quiet = 0 if detector.is_speech(f) else quiet + ms
        if heard_beep and quiet >= 100:       # the beep has ended: recording has started
            return "beep"
        if quiet >= silence_end:
            return "silence"
    return "beep" if heard_beep else "timeout"


def spoken_number(number):
    """'8005551234' -> '8 0 0, 5 5 5, 1 2 3 4', so the voice reads it digit by digit and with pauses."""
    d = re.sub(r"\D", "", str(number or ""))
    if len(d) == 11 and d[0] == "1":
        d = d[1:]
    if len(d) == 10:
        return ", ".join(" ".join(p) for p in (d[:3], d[3:6], d[6:]))
    return " ".join(d)


def voicemail_line(script, cfg):
    """What to say to the machine, or '' when no message should be left (no callback number to give)."""
    vm = cfg.get("voicemail") or {}
    number = spoken_number(vm.get("callback_number"))
    if not vm.get("enabled") or not number or not vm.get("message"):
        return ""
    return (str(vm["message"]).replace("{company}", script.company).replace("{agent}", script.agent)
            .replace("{callback}", number))
