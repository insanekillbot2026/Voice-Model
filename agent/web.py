"""Local web app: a dashboard of past calls and a page to talk to the agent from the browser.

    python main.py --mode web          # then open http://localhost:8000

Uses only the standard library HTTP server. The browser records the microphone, detects when the
customer stops talking, and sends 16 kHz float32 audio for each turn; the agent's reply comes back
as text, mood analysis and a WAV to play.
"""
import copy
import csv
import io
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

from .auth import Auth
from .config import PROJECT_DIR, load_script
from .conversation import CallLog, Conversation
from .flow import CONDITIONS, NODE_TYPES, validate
from .script import WHAT_WAS_THAT
from .telephony import resume_point

# said over the agent without meaning "stop": the agent carries on instead of answering
BACKCHANNEL = (r"((uh ?huh|mm+ ?hmm+|mhm+|hmm+|um+|uh+|ok(ay)?|yeah|yep|yes|right|sure|alright|all right|"
               r"i see|go on|go ahead|got it|cool|fine|oh|ah|wow|really|sorry|hello|"
               r"i'?m back|i'?m here|carry on|continue|sorry about that|thanks for waiting)\s*)+")
# "hold on": the agent goes quiet and waits for the caller to come back
HOLD = (r"((oh|um+|uh+|ok(ay)?|yeah|sorry|please|just|wait|hold on|hang on|one (sec(ond)?|moment|minute)|"
        r"give me a (sec(ond)?|moment|minute)|let me (check|see|look)|a (sec(ond)?|moment)|hold|wait a (sec(ond)?|minute))\s*)+")
# "what?": the agent repeats the sentence it was cut off in, even near the question
REPEAT = (r"((what|sorry|pardon( me)?|excuse me|huh|come again|say (that|it) again|i didn'?t (catch|hear) (that|you)|"
          r"can you repeat( that)?|repeat (that|please)|what was that|what did you say|hello)\s*)+")

SCRIPTS_DIR = os.path.join(PROJECT_DIR, "scripts")
FLOW_NAME = re.compile(r"^[\w-]{1,60}$")
LINE_KEY = re.compile(r"^[\w-]{1,80}$")
WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
CALL_ID_RE = re.compile(r"^call_\d{8}_\d{6}(_\d+)?$")


def read_csv(path):
    if not path or not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_call(logs_dir, call_id):
    d = os.path.join(logs_dir, call_id)
    turns, summary = [], ""
    p = os.path.join(d, "transcript.jsonl")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    turns.append(json.loads(line))
                except ValueError:
                    pass
    p = os.path.join(d, "transcript.txt")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.startswith("--- "):
                    summary = line[4:].strip()
    m = re.search(r"outcome: ([^|]+)", summary)
    moods = [t["state"] for t in turns if t.get("role") == "customer" and t.get("state")]
    outcome = m.group(1).strip() if m else ("in progress" if not summary else "")
    # edits made on the dashboard live next to the original transcript, which is never changed
    edits = read_edits(d)
    for t in turns:
        fixed = edits.get("text", {}).get(str(t.get("turn")))
        if fixed is not None:
            t["original_text"], t["text"] = t.get("text", ""), fixed
    return {"call_id": call_id, "turns": turns, "summary": summary,
            "outcome": edits.get("outcome") or outcome, "original_outcome": outcome,
            "note": edits.get("note", ""), "edited": bool(edits),
            "has_audio": any(t.get("audio") for t in turns),
            "customer_turns": sum(t.get("role") == "customer" for t in turns),
            "moods": moods, "last_mood": moods[-1] if moods else ""}


_CACHE, _CACHE_LOCK = {}, threading.Lock()


def _sig(*paths):
    out = []
    for p in paths:
        try:
            st = os.stat(p)
            out.append((st.st_mtime_ns, st.st_size))
        except OSError:
            out.append(None)
    return tuple(out)


def cached_call(logs_dir, call_id):
    """read_call() + call.json + closer.json, re-read only when one of the files changed.
    The dashboard polls every few seconds and there are hundreds of calls, so this keeps the pages fast."""
    d = os.path.join(logs_dir, call_id)
    files = [os.path.join(d, n) for n in ("transcript.jsonl", "transcript.txt", "edits.json", "call.json", "closer.json")]
    sig = _sig(*files)
    with _CACHE_LOCK:
        hit = _CACHE.get(d)
    if hit and hit[0] == sig:
        return hit[1]
    c = read_call(logs_dir, call_id)
    times = [t.get("time") for t in c["turns"] if t.get("time")]
    secs = 0
    if len(times) >= 2:
        try:
            import datetime as _dt
            secs = int((_dt.datetime.fromisoformat(times[-1]) - _dt.datetime.fromisoformat(times[0])).total_seconds())
        except ValueError:
            pass
    c["seconds"] = secs
    for key, p in (("meta", files[3]), ("closer", files[4])):
        try:
            with open(p, encoding="utf-8") as f:
                c[key] = json.load(f)
        except (OSError, ValueError):
            c[key] = {}
    c.pop("turns")
    with _CACHE_LOCK:
        _CACHE[d] = (sig, c)
    return c


def read_edits(call_dir):
    p = os.path.join(call_dir, "edits.json")
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def call_recording(call_dir, sr=16000, gap_s=0.35):
    """The whole call as one WAV: every turn's audio in order (agent and customer), with a short pause between."""
    import soundfile as sf
    from .audio_io import resample
    parts, gap = [], np.zeros(int(gap_s * sr), np.float32)
    for name in sorted(f for f in os.listdir(call_dir) if re.match(r"^\d+_(agent|customer)\.wav$", f)):
        y, r = sf.read(os.path.join(call_dir, name), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        parts += [resample(y, r, sr), gap]
    if not parts:
        return None
    return wav_bytes(np.concatenate(parts[:-1]), sr)


# the name the agent says ("this is {agent}") for each voice, so the name matches the voice
VOICE_PERSON = {"hfc_female": "Hannah", "hfc_male": "Henry", "ljspeech": "Linda", "jenny_dioco": "Jenny",
                "southern_english_female": "Sophie", "northern_english_male": "Nathan", "lessac": "Lisa",
                "libritts": "Laura", "libritts_r": "Laura", "l2arctic": "Leo", "arctic": "Archie"}


def voice_person(voice):
    """en_US-ryan-medium -> 'Ryan'."""
    parts = str(voice or "").split("-")
    key = parts[1] if len(parts) >= 2 else str(voice or "")
    return VOICE_PERSON.get(key) or key.replace("_", " ").title() or "Michael"


def full_recording(call_dir, done=True):
    """call_recording(), saved as full.wav once the call is over so it is built only once."""
    p = os.path.join(call_dir, "full.wav")
    turns = [os.path.join(call_dir, f) for f in os.listdir(call_dir) if re.match(r"^\d+_(agent|customer)\.wav$", f)]
    if os.path.isfile(p) and all(os.path.getmtime(t) <= os.path.getmtime(p) for t in turns):
        with open(p, "rb") as f:
            return f.read()
    wav = call_recording(call_dir)
    if wav and done:
        try:
            with open(p + ".tmp", "wb") as f:
                f.write(wav)
            os.replace(p + ".tmp", p)
        except OSError:
            pass
    return wav


def wav_bytes(audio, sr):
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, dtype=np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


_MP3 = {}          # id(wav bytes) -> (wav bytes, mp3 bytes): each line is compressed once


def mp3_from_wav(wav):
    """The browser's copy of an agent line: ~48 kbps MP3, about 8x smaller than the WAV, so replies
    still arrive quickly on a slow or lossy connection. None if it can't be encoded (send the WAV)."""
    hit = _MP3.get(id(wav))
    if hit and hit[0] is wav:
        return hit[1]
    try:
        import soundfile as sf
        y, sr = sf.read(io.BytesIO(wav), dtype="float32")
        buf = io.BytesIO()
        sf.write(buf, y, sr, format="MP3", bitrate_mode="CONSTANT", compression_level=0.75)
        mp3 = buf.getvalue()
    except Exception:
        return None
    if len(_MP3) > 500:
        _MP3.clear()
    _MP3[id(wav)] = (wav, mp3)
    return mp3


LINE_DIR = os.path.join(PROJECT_DIR, "cache", "web_lines")


def line_url(wav):
    """A permanent address for one agent line, named after its sound: the same line always gets the same
    address, so the browser keeps it and never downloads it twice (across calls and visits too)."""
    import hashlib
    key = hashlib.sha1(wav).hexdigest()[:20]
    os.makedirs(LINE_DIR, exist_ok=True)
    for ext in ("mp3", "wav"):
        if os.path.exists(os.path.join(LINE_DIR, f"{key}.{ext}")):
            return f"/api/call/line/{key}.{ext}"
    mp3 = mp3_from_wav(wav)
    ext, data = ("mp3", mp3) if mp3 else ("wav", wav)
    tmp = os.path.join(LINE_DIR, f"{key}.{ext}.tmp{threading.get_ident()}")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, os.path.join(LINE_DIR, f"{key}.{ext}"))
    return f"/api/call/line/{key}.{ext}"


class WebCall:
    """One browser call: the same script, rules and logs as a live microphone call."""

    def __init__(self, conv, vehicle, source="browser", meta=None, voice=None, agent_name=None):
        self.conv = conv
        self.voice = voice or conv.voice     # a bot (remote agent) can have its own voice
        self.log = CallLog(conv.cfg["logs"]["dir"], conv.cfg["logs"]["save_audio"])
        self.script = conv.new_script(self.log.call_id)
        if agent_name:                       # the name the agent introduces itself with
            self.script.agent = agent_name
        self.script.vehicle = vehicle or conv.cfg["call"]["vehicle"]    # per call, safe with parallel calls
        self.history, self.reply, self.done = [], None, False
        self.audio = {}           # n -> wav bytes of the agent's replies (browser calls)
        self.last_audio = (None, None)
        self.lock = threading.Lock()
        self.mood_memo = {}       # the voice model's result for this call, scored in the background
        self.vehicle = self.script.vehicle
        self.source, self.meta, self.started = source, meta or {}, time.time()
        with open(os.path.join(self.log.dir, "call.json"), "w", encoding="utf-8") as f:
            json.dump({"source": source, "vehicle": self.vehicle,
                       "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "voice": str(getattr(self.voice, "voice", "") or conv.cfg.get("tts", {}).get("voice", "")),
                       "flow": os.path.splitext(os.path.basename(str(conv.cfg["call"].get("script") or "")))[0],
                       **self.meta}, f)

    def _agent(self, reply):
        t0 = time.time()
        audio, sr = self.voice.render(reply.segments) if self.voice else (None, None)
        ms = (time.time() - t0) * 1000
        if ms > 400:                          # a line that wasn't cached: the caller waited for it
            print(f"🔊 slow voice line {self.log.call_id}: {ms:.0f} ms for {reply.text[:60]!r}")
        self.log.write("agent", reply.text, audio, sr or 16000, {"stage": reply.stage, "outcome": reply.outcome})
        self.last_audio = (audio, sr)
        url = None
        if audio is not None and len(audio) and self.source == "browser":
            self.audio[self.log.n] = wav = wav_bytes(audio, sr)
            url = line_url(wav)
        self.reply = reply
        return {"text": reply.text, "stage": reply.stage, "outcome": reply.outcome, "end": reply.end,
                "audio": url,
                "interruptible": self.can_interrupt(), "tts_ms": round((time.time() - t0) * 1000)}

    def can_interrupt(self):
        """Goodbye lines and flow nodes with "interrupt": false are always heard to the end."""
        return not self.script.ended and self.script.interruptible(self.reply.stage if self.reply else "")

    def resume_at(self, at):
        """Where the agent's line carries on after an "uh-huh": the start of the sentence it was cut off in."""
        audio, sr = self.last_audio
        if audio is None or not len(audio):
            return 0.0
        return round((len(audio) - len(resume_point(audio, sr, at))) / sr, 2)

    def start(self):
        return self._agent(self.script.greeting())

    def _hear(self, y):
        if len(y) < 1600:                # under 0.1 s: treat as silence
            return None, {"transcript": "", "state": "neutral", "confidence": 0.0, "state_scores": {}}
        return y, self.conv.assessor.assess(y, self.mood_memo)

    def interrupted(self, y, at, length, asked=False):
        """The caller talked over the agent `at` of `length` seconds into its line. True = answered with the
        script (new reply in last_audio); False = only "uh-huh" / noise / "what?", so the agent carries on
        from the start of its sentence; "hold" = "hold on", so the agent waits quietly before carrying on;
        "ask" = the script couldn't make sense of it, so the agent asks "what was that?" (audio in ask_audio),
        listens, and calls this again with asked=True; after that it just carries on where it left off.
        Near the end of the line (the question) a "yes" / "okay" is the answer, so it goes to the script."""
        y, a = self._hear(y if y is not None else np.zeros(0, np.float32))
        t = re.sub(r"[^a-z' ]", "", (a.get("transcript") or "").lower()).strip()
        a["interrupted_at_s"] = round(at, 1)
        near_end = length and at / length > 0.75
        own = set(re.findall(r"[a-z']+", (self.reply.text if self.reply else "").lower()))
        said = re.findall(r"[a-z']+", t)
        echo = len(said) >= 3 and sum(w in own for w in said) / len(said) > 0.8   # its own voice off the speakers
        kind = ("echo" if echo
                else "hold" if t and re.fullmatch(HOLD, t) and re.search(r"wait|hold|hang|sec|moment|minute|check|see|look", t)
                else "repeat" if t and re.fullmatch(REPEAT, t) and not re.fullmatch(BACKCHANNEL, t)
                else "carry on" if not t or (re.fullmatch(BACKCHANNEL, t) and not near_end) else None)
        if kind:
            self.log.write("customer", a.get("transcript", ""), y, 16000,
                           {"state": a.get("state"), "interrupted_at_s": a["interrupted_at_s"], "carried_on": kind})
            return "hold" if kind == "hold" else False
        if not self._understood(a):         # the script would only say "didn't catch that" and start over
            # a few unclear words ("hello?", a name, noise read as words): asking "what was that?" stops
            # and restarts the bot, which callers hear as the line breaking up, so it simply carries on
            short = len(re.findall(r"[a-z']+", t)) < 4
            self.log.write("customer", a.get("transcript", ""), y, 16000,
                           {"state": a.get("state"), "interrupted_at_s": a["interrupted_at_s"],
                            "carried_on": "carried on" if asked or short else "asked what was that"})
            if asked or short:
                return False
            self.ask_audio = self._render_ask()
            return "ask"
        self.turn(y=y, heard=a)
        return True

    def _understood(self, a):
        """Would the script do something with these words? Tried on a copy, so nothing changes or gets saved."""
        probe = copy.deepcopy(self.script)
        probe._save = lambda *args, **kw: None
        r = probe.respond(dict(a))
        return not (r.segments and r.segments[0][0] == "repeat" and probe.stage == self.script.stage)

    def _render_ask(self):
        line = self.script.script.get("side", {}).get("what_was_that") or WHAT_WAS_THAT
        audio, sr = self.voice.render([("what_was_that", line)]) if self.voice else (None, None)
        self.log.write("agent", line, audio, sr or 16000, {"stage": self.script.stage, "asked": True})
        if audio is not None and len(audio) and self.source == "browser":
            self.audio[self.log.n] = wav = wav_bytes(audio, sr)
            return audio, sr, line_url(wav), line
        return audio, sr, None, line

    def turn(self, y=None, text=None, state=None, heard=None):
        if self.script.ended:
            raise ValueError("call already ended")
        if heard is not None:
            a = heard
        elif y is not None:
            y, a = self._hear(y)
        else:
            state = (state or "neutral").lower()
            a = {"transcript": text or "", "state": state, "confidence": 0.8,
                 "state_scores": {state: 0.8}}
        a = self.conv._apply_call_rules(a, self.history)
        self.history.append(a)
        self.log.write("customer", a.get("transcript", ""), y, 16000,
                       {k: a.get(k) for k in ("state", "confidence", "state_scores", "urgency",
                                              "escalate_to_human", "latency_s", "interrupted_at_s")})
        agent = self._agent(self.script.respond(a))
        if self.script.ended:
            self.finish()
        self.last_turn = {"customer": {k: a.get(k) for k in ("transcript", "state", "confidence", "state_scores",
                                                   "urgency", "escalate_to_human", "latency_s", "acoustics")},
                "agent": agent, "stage": self.script.stage, "data": self.script.data,
                "ended": self.script.ended, "summary": self.summary if self.done else None}
        return self.last_turn

    def finish(self):
        if not self.done:
            self.done = True
            self.summary = self.conv._finish(self.script, self.history, self.log, self.reply)
        return self.summary


class App:
    def __init__(self, cfg, build_assessor, build_voice):
        self.cfg = cfg
        self.calls = {}
        self.pending = {}         # AudioSocket uuid -> lead info sent by the dialplan before the call
        self.results = {}         # AudioSocket uuid -> what the dialplan should do after the agent hangs up
        self.dialer_hits = []     # the dialer's latest calls (the /dialer page), newest first
        self.status = {"models": "loading", "error": None}
        self.conv = Conversation(cfg)
        self.conv.voice = build_voice(cfg)
        cfg["call"]["agent_name"] = voice_person(cfg["tts"]["voice"])   # the agent's name matches its voice
        self._set_rec_folder()
        self._voice_job = self.conv.prepare_voice()
        self._prepare_bot_voices()
        self._build_assessor = build_assessor
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            self.conv.assessor = self._build_assessor(self.cfg)
            if self._voice_job:              # "ready" only once every script line is made, so no reply waits
                self._voice_job.join()
            self.status = {"models": "ready", "error": None,
                           "moods": list(self.conv.assessor.emotion.labels)}
        except Exception as e:      # the page still works in typed mode
            self.status = {"models": "failed", "error": str(e)}
            print(f"[web] models failed to load: {e}")

    def new_call(self, vehicle=None, source="browser", meta=None):
        if self._voice_job and self._voice_job.is_alive():     # a call right after start-up: lines first
            self._voice_job.join(timeout=60)
        agent = (meta or {}).get("agent")
        voice = self.bot_voice(agent)
        call = WebCall(self.conv, vehicle, source, meta, voice=voice,
                       agent_name=self.spoken_name(agent, voice or self.conv.voice))
        self.calls[call.log.call_id] = call
        return call

    def spoken_name(self, agent=None, voice=None):
        """The bot's own name if one is set on the Bots page, otherwise the name that goes with its voice."""
        own = ((self._bots_raw().get(str(agent)) or {}).get("name") or "").strip() if agent else ""
        if own:
            return own
        name = getattr(voice, "voice", None) or self.cfg["tts"]["voice"]
        return voice_person(name)

    def _lines_for(self, agent_name):
        s = self.conv.new_script()
        s.agent = agent_name
        return s.all_fixed_lines()

    # ---- bots: the dialer's remote agents, each with its own voice (the /bots page) ----
    BOTS_FILE = os.path.join(PROJECT_DIR, "data", "bots.json")
    BOT_ID = re.compile(r"^\d{3,10}$")

    def _bots_raw(self):
        try:
            with open(self.BOTS_FILE, encoding="utf-8") as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_bots(self, d):
        os.makedirs(os.path.dirname(self.BOTS_FILE), exist_ok=True)
        with open(self.BOTS_FILE + ".tmp", "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)
        os.replace(self.BOTS_FILE + ".tmp", self.BOTS_FILE)

    def bot_voice(self, agent):
        """The Voice for this bot: its own voice if one is set, otherwise the default (None)."""
        name = (self._bots_raw().get(str(agent or "")) or {}).get("voice") if agent else ""
        if not name or not self.conv.voice or name == self.conv.voice.voice:
            return None
        return self._voice_for(name)

    def _voice_for(self, name):
        from .tts import Voice
        with self.__dict__.setdefault("_voices_lock", threading.Lock()):
            cache = self.__dict__.setdefault("_voices", {})
            if self.conv.voice and name == self.conv.voice.voice:
                return self.conv.voice
            v = cache.get(name)
            if v is None:
                tc = self.cfg["tts"]
                v = cache[name] = Voice("piper", name, tc["rate"], tc["recorded_lines_dir"], tc["cache_dir"])
        v.recorded_sub = self.conv.voice.recorded_sub
        return v

    def _prepare_bot_voices(self):
        """Make every script line in each bot's voice ahead of time (in memory, ready for calls), then the
        rest of the installed voices onto the disk cache, one at a time, so any voice can be picked instantly
        and no line is ever made twice."""
        if not self.conv.voice:
            return
        default = self.conv.voice.voice
        # every (voice, spoken name) pair a call can use: bots' own names and each voice's own name
        pairs = {}
        for a, b in self._bots_raw().items():
            v = b.get("voice") or default
            pairs.setdefault(v, set()).add(self.spoken_name(a, self._voice_for(v)))
        used = set(pairs) - {default}

        def run():
            from .tts import Voice
            tc = self.cfg["tts"]
            for n in sorted(pairs):                        # voices calls use: in memory too
                for who in sorted(pairs[n] | {voice_person(n)}):
                    self._voice_for(n).prewarm(self._lines_for(who), background=False)
            for v in self.voices()["voices"]:
                n = v["name"]
                if n in used or n == default:
                    continue
                # disk only: a throw-away Voice so the unused voices don't sit in memory
                Voice("piper", n, tc["rate"], None, tc["cache_dir"]).prewarm(self._lines_for(voice_person(n)),
                                                                          background=False)
            print("🔊 every installed voice has the script's lines cached")
            if getattr(self, "_voices_dirty", False):     # bots or the flow changed meanwhile: once more
                self._voices_dirty = False
                self._all_voices_job = None
                self._prepare_bot_voices()
        prev = getattr(self, "_all_voices_job", None)
        if prev and prev.is_alive():           # one at a time; the newest flow/bots are picked up next run
            self._voices_dirty = True
            return
        self._all_voices_job = threading.Thread(target=run, daemon=True)
        self._all_voices_job.start()

    def bots(self, day=None):
        """Every bot the page should show: the ones saved here plus any seen on calls, with that day's numbers
        (day = 'YYYY-MM-DD', default today)."""
        saved = self._bots_raw()
        d = re.sub(r"\D", "", day or "") if day and re.fullmatch(r"\d{4}-\d\d-\d\d", day) else time.strftime("%Y%m%d")
        seen = {}
        for r in self.report(since=d + "000000", until=d + "235959")["rows"]:
            a = r.get("agent")
            if not a:
                continue
            s = seen.setdefault(a, {"calls": 0, "transfers": 0, "talked": 0, "noone": 0, "secs": 0, "last": ""})
            s["calls"] += 1
            s["transfers"] += r["transferred"]
            if r["transferred"]:                                # who took each transfer (closer from VICIdial)
                s.setdefault("xfers", []).append({"time": r["time"], "phone": r.get("phone", ""), "call_id": r["call_id"],
                                                  "closer": r.get("closer", ""), "status": r.get("closer_status", ""),
                                                  "closer_time": r.get("closer_time", "")})
            s["talked"] += r["turns"] > 0                       # the customer said something
            s["noone"] += r["outcome"] == "no one on line"
            s["secs"] += r["seconds"] or 0
            s["last"] = max(s["last"], r["time"])
        ids = sorted(set(saved) | set(seen), key=lambda x: (len(x), x))
        out = [{"agent": a, "name": (saved.get(a) or {}).get("name", ""), "voice": (saved.get(a) or {}).get("voice", ""),
                **seen.get(a, {"calls": 0, "transfers": 0, "talked": 0, "noone": 0, "secs": 0, "last": ""})} for a in ids]
        return {"bots": out, "day": f"{d[:4]}-{d[4:6]}-{d[6:]}", "today": time.strftime("%Y-%m-%d"),
                "default_voice": self.cfg["tts"]["voice"],
                "voices": self.voices()["voices"]}

    def save_bot(self, body):
        a = str(body.get("agent", "")).strip()
        if not self.BOT_ID.match(a):
            raise ValueError("bot ID: the remote agent's user number, e.g. 15001")
        d = self._bots_raw()
        if body.get("delete"):
            d.pop(a, None)
        else:
            voice = str(body.get("voice", "")).strip()
            if voice and not self._piper_voice_ok(voice):
                raise ValueError("unknown voice")
            d[a] = {"name": str(body.get("name", "")).strip()[:40], "voice": voice}
        self._save_bots(d)
        self._prepare_bot_voices()
        return self.bots()

    def phone_result(self, uuid):
        """'transfer' (to the live-agent DID in config.yaml) when the script hands the caller to a person,
        otherwise 'hangup'."""
        call = next((c for c in self.calls.values() if c.meta.get("uuid") == uuid), None)
        if call is None:
            return {"action": "hangup", "outcome": "unknown call"}
        outcome = call.reply.outcome if call.reply else ""
        xfer = self.cfg["telephony"]["transfer"]
        transfer = bool(xfer["enabled"] and xfer["did"]) and outcome in xfer["outcomes"]
        return {"action": "transfer" if transfer else "hangup", "outcome": outcome or "hung up",
                "did": str(xfer["did"]) if transfer else "", "caller_id_name": xfer["caller_id_name"],
                "call_id": call.log.call_id}

    # ---- dialer setup (the /dialer page) ----
    DIALER_FILE = os.path.join(PROJECT_DIR, "data", "dialer.json")
    DIALER_FIELDS = ("carrier_id", "ai_host", "extensions", "fallback_did", "dialer_ip", "extra_routes",
                     "vici_url", "api_user", "api_pass", "campaigns")

    def _dialer_raw(self):
        d = {"carrier_id": "Dialer360", "ai_host": "", "extensions": "21001, 3333",
             "fallback_did": str(self.cfg["telephony"]["transfer"].get("did") or ""),
             "dialer_ip": "", "extra_routes": "", "vici_url": "", "api_user": "", "api_pass": "", "campaigns": ""}
        try:
            with open(self.DIALER_FILE, encoding="utf-8") as f:
                d.update({k: str(v) for k, v in json.load(f).items() if k in self.DIALER_FIELDS})
        except (OSError, ValueError):
            pass
        return d

    def dialer_settings(self):
        d = self._dialer_raw()
        d["api_pass_set"] = bool(d.pop("api_pass"))      # the password never goes back to the browser
        tel = self.cfg["telephony"]
        return {"settings": d, "audio_port": tel["port"], "http_port": self.cfg.get("web", {}).get("port", 8000),
                "phone_enabled": bool(tel["enabled"]), "transfer": tel["transfer"], "hits": self.dialer_hits}

    _vici_cache = (0.0, None)

    def vici_realtime_url(self, d):
        """VICIdial's own Real-Time Main Report: telephony.realtime_report_url in config.yaml if set, otherwise
        built from the Dialer page's address and first campaign (or all active campaigns)."""
        fixed = str(self.cfg["telephony"].get("realtime_report_url") or "").strip()
        if fixed:
            return fixed
        if not d["vici_url"]:
            return ""
        from urllib.parse import urlencode
        group = next((c for c in re.split(r"[\s,-]+", d["campaigns"]) if c), "ALL-ACTIVE")
        return d["vici_url"].rstrip("/") + "/vicidial/realtime_report.php?" + urlencode({"RR": 4, "DB": 0, "group": group})

    def vici_agents(self):
        """Agents logged in on VICIdial (remote bots included), from its non-agent API; cached 5 s."""
        at, cached = self._vici_cache
        if cached is not None and time.time() - at < 5:
            return cached
        d = self._dialer_raw()
        if not (d["vici_url"] and d["api_user"] and d["api_pass"]):
            out = {"ok": False, "error": "Add the VICIdial address and API user on the Dialer page.", "agents": []}
        else:
            from urllib.parse import urlencode
            from urllib.request import urlopen
            q = {"source": "atlas", "user": d["api_user"], "pass": d["api_pass"], "function": "logged_in_agents",
                 "stage": "pipe", "header": "YES"}
            if d["campaigns"]:
                q["campaigns"] = d["campaigns"].replace(",", "-").replace(" ", "")
            url = d["vici_url"].rstrip("/") + "/vicidial/non_agent_api.php?" + urlencode(q)
            try:
                with urlopen(url, timeout=6) as r:
                    text = r.read().decode("utf-8", "replace").strip()
                lines = [x for x in text.splitlines() if x.strip()]
                if not lines or lines[0].upper().startswith(("ERROR", "NOTICE")):
                    out = {"ok": not lines or lines[0].upper().startswith("NOTICE"),
                           "error": lines[0] if lines else "", "agents": []}
                else:
                    head = [h.strip().lower() for h in lines[0].split("|")]
                    agents = [dict(zip(head, (v.strip() for v in ln.split("|")))) for ln in lines[1:]]
                    out = {"ok": True, "error": "", "agents": agents}
            except Exception as e:
                out = {"ok": False, "error": f"Can't reach VICIdial: {e}", "agents": []}
        out["time"] = time.strftime("%H:%M:%S")
        out["realtime_url"] = self.vici_realtime_url(d)
        self._vici_cache = (time.time(), out)
        return out

    # ---- which closer took a transferred call (from VICIdial) ----
    def _vici_api(self, **q):
        """Plain-text answer of VICIdial's non-agent API, or raises with a readable message."""
        from urllib.parse import urlencode
        from urllib.request import urlopen
        d = self._dialer_raw()
        if not (d["vici_url"] and d["api_user"] and d["api_pass"]):
            raise RuntimeError("VICIdial API user not set (Dialer page)")
        q = {"source": "atlas", "user": d["api_user"], "pass": d["api_pass"], **q}
        with urlopen(d["vici_url"].rstrip("/") + "/vicidial/non_agent_api.php?" + urlencode(q), timeout=8) as r:
            return r.read().decode("utf-8", "replace").strip()

    def closer_for(self, call_id, force=False):
        """{'user','status','time','in_group'} of the live agent who got this call's transfer, cached in
        closer.json next to the transcript. Looked up by the customer's phone in VICIdial's inbound log."""
        d = self._call_dir(call_id)
        p = os.path.join(d, "closer.json")
        try:
            with open(p, encoding="utf-8") as f:
                c = json.load(f)
            if c.get("user") or (not force and time.time() - c.get("checked", 0) < 120):
                return c
        except (OSError, ValueError):
            pass
        try:
            with open(os.path.join(d, "call.json"), encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, ValueError):
            meta = {}
        phone = re.sub(r"\D", "", str(meta.get("phone", "")))
        c = {"checked": time.time(), "user": "", "status": "", "time": "", "in_group": "", "error": ""}
        if not phone:
            c["error"] = "no phone number on this call"
        else:
            try:
                text = self._vici_api(function="phone_number_log", phone_number=phone, detail="ALL",
                                      type="IN", header="YES", stage="pipe")
                lines = [x for x in text.splitlines() if x.strip()]
                if not lines or lines[0].upper().startswith(("ERROR", "NOTICE")):
                    c["error"] = lines[0] if lines else "no answer"
                else:
                    head = [h.strip().lower() for h in lines[0].split("|")]
                    if "user" not in head:                      # no header: keep the raw line to read
                        head = []
                    start = (meta.get("started") or call_id[5:9] + "-" + call_id[9:11] + "-" + call_id[11:13]
                             + "T" + call_id[14:16] + ":" + call_id[16:18] + ":" + call_id[18:20]).replace("T", " ")
                    best = None
                    for ln in (lines[1:] if head else lines):
                        v = [x.strip() for x in ln.split("|")]
                        row = dict(zip(head, v)) if head else {"raw": ln}
                        when = next((x for x in v if re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", x)), "")
                        if when and when >= start and (best is None or when < best[0]):
                            best = (when, row)
                    if best:
                        when, row = best
                        c.update(time=when, user=row.get("user", ""), status=row.get("status", ""),
                                 in_group=row.get("campaign_id", row.get("in_group", "")),
                                 raw="" if head else row.get("raw", ""))
                    else:
                        c["error"] = "not answered by a closer yet"
            except Exception as e:
                c["error"] = str(e)[:200]
        with open(p, "w", encoding="utf-8") as f:
            json.dump(c, f)
        return c

    _closer_job = None

    def resolve_closers(self, rows):
        """Looks up the closer of recent transferred calls in the background (a few per run)."""
        if self._closer_job and self._closer_job.is_alive():
            return
        todo = [r["call_id"] for r in rows if r.get("transferred") and not r.get("closer")
                and r.get("phone") and time.time() - r.get("ts", 0) < 2 * 86400][:15]
        if todo and self._dialer_raw().get("api_pass"):
            def run():
                for cid in todo:
                    try:
                        self.closer_for(cid)
                    except Exception:
                        pass
            self._closer_job = threading.Thread(target=run, daemon=True)
            self._closer_job.start()

    def save_dialer(self, body):
        old = self._dialer_raw()
        d = {k: str(body.get(k, "")).strip() for k in self.DIALER_FIELDS}
        if not d["api_pass"]:                            # left blank on the page = keep the saved one
            d["api_pass"] = old["api_pass"]
        if d["vici_url"] and not re.fullmatch(r"https?://[\w.-]+(:\d+)?/?", d["vici_url"]):
            raise ValueError("VICIdial address: like https://wolfvisionbpo.i5.tel")
        self._vici_cache = (0.0, None)
        if d["ai_host"] and not re.fullmatch(r"[\w.-]+", d["ai_host"]):
            raise ValueError("AI server address: use an IP or host name only")
        if not re.fullmatch(r"[\d\s,]*", d["extensions"]) or not d["extensions"].strip(", "):
            raise ValueError("Extensions: numbers separated by commas")
        if d["fallback_did"] and not d["fallback_did"].isdigit():
            raise ValueError("Fallback DID: digits only")
        os.makedirs(os.path.dirname(self.DIALER_FILE), exist_ok=True)
        with open(self.DIALER_FILE, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)
        return self.dialer_settings()

    def note_dialer(self, uuid, ip, step, info=None):
        """step 'prep' = the dialplan's CURL arrived; 'audio' = the AudioSocket connected for that uuid."""
        if step == "audio":
            hit = next((h for h in self.dialer_hits if uuid and h["uuid"] == uuid), None)
            if hit:
                hit["audio"] = True
                return
        self.dialer_hits.insert(0, {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "ip": ip, "uuid": uuid,
                                    "audio": step == "audio", **(info or {})})
        del self.dialer_hits[40:]

    # ---- call flows (the /flow page) ----
    def list_flows(self):
        active = os.path.abspath(self.cfg["call"]["script"])
        out = []
        for f in sorted(os.listdir(SCRIPTS_DIR)):
            name, ext = os.path.splitext(f)
            if ext in (".json", ".yaml", ".yml"):
                path = os.path.join(SCRIPTS_DIR, f)
                out.append({"name": name, "file": f, "graph": ext == ".json",
                            "active": os.path.abspath(path) == active})
        return {"flows": out, "conditions": CONDITIONS, "types": NODE_TYPES,
                "transfer_outcomes": self.cfg["telephony"]["transfer"]["outcomes"]}

    def flow_path(self, name):
        if not FLOW_NAME.match(name or ""):
            raise ValueError("flow names may only use letters, numbers, - and _")
        return os.path.join(SCRIPTS_DIR, name + ".json")

    def save_flow(self, name, flow):
        errs = validate(flow)
        with open(self.flow_path(name), "w", encoding="utf-8") as f:
            json.dump(flow, f, indent=2)
        if not errs and os.path.abspath(self.flow_path(name)) == os.path.abspath(self.cfg["call"]["script"]):
            self._use(flow)                  # the live flow was edited: new calls get the new version
        return {"saved": True, "errors": errs}

    def activate_flow(self, name):
        path = self.flow_path(name)
        flow = load_script(path)
        errs = validate(flow)
        if errs:
            return {"active": False, "errors": errs}
        self.cfg["call"]["script"] = path
        self._use(flow)
        cfg_file = os.path.join(PROJECT_DIR, "config.yaml")      # keep it after a restart
        with open(cfg_file, encoding="utf-8-sig") as f:
            text = f.read()
        text = re.sub(r"(?m)^(\s+script:\s*)\S+", lambda m: m.group(1) + f"scripts/{name}.json", text, count=1)
        with open(cfg_file, "w", encoding="utf-8") as f:
            f.write(text)
        return {"active": True, "errors": []}

    def _use(self, flow):
        self.conv.script_data = flow
        self._set_rec_folder()
        self.conv.prepare_voice()
        self._prepare_bot_voices()

    def _set_rec_folder(self):
        """Flows keep their recordings in recordings/<flow name>/; the old fixed script uses recordings/."""
        if self.conv.voice is not None:
            script = self.cfg["call"]["script"]
            self.conv.voice.recorded_sub = (os.path.splitext(os.path.basename(script))[0]
                                            if script.endswith(".json") else "")

    # ---- recording a speaker to train a new voice (the /record-voice page) ----
    VOICE_DATA_DIR = os.path.join(PROJECT_DIR, "data", "voice_datasets")
    VOICE_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{1,39}$")
    VOICE_SR = 22050                               # what Piper's medium voices are trained on
    VOICE_TARGET_S = 1800
    VOICE_FLOW = os.path.join("scripts", "Newcar.json")   # the record-voice page reads only this flow's lines

    def _voice_dir(self, name):
        if not self.VOICE_NAME.match(name or ""):
            raise ValueError("voice name: 2 to 40 lowercase letters, digits, - or _")
        return os.path.join(self.VOICE_DATA_DIR, name)

    def voice_lines(self):
        """Every different sentence the Newcar flow can say. Single words are left out: too short to train on."""
        from .flow import FlowScript
        c, l = self.cfg["call"], self.cfg["logs"]
        data = load_script(os.path.join(PROJECT_DIR, self.VOICE_FLOW))
        s = FlowScript(data, company=c["company_name"], agent=c["agent_name"], vehicle=self.conv.vehicle,
                       leads_file=l["leads_file"], dnc_file=l["dnc_file"], call_id="")
        triggers = {k for k, n in (s.script.get("nodes") or {}).items() if n.get("type") == "trigger"}  # never spoken
        seen, out = set(), []
        for key, text in s.all_fixed_lines():
            low = text.strip().lower()
            if key not in triggers and low not in seen and len(re.findall(r"[a-z0-9']+", low)) >= 2:
                seen.add(low)
                out.append({"key": key, "text": text.strip()})
        return out

    def _voice_consent(self, d):
        try:
            with open(os.path.join(d, "consent.json"), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def voice_dataset(self, name):
        import soundfile as sf
        d = self._voice_dir(name)
        lines, total = self.voice_lines(), 0.0
        for ln in lines:
            p = os.path.join(d, "wavs", ln["key"] + ".wav")
            ln["seconds"] = round(sf.info(p).duration, 1) if os.path.isfile(p) else 0
            total += ln["seconds"]
        return {"name": name, "consent": self._voice_consent(d), "lines": lines,
                "seconds": round(total, 1), "target_seconds": self.VOICE_TARGET_S}

    def voice_consent(self, name, body, user):
        speaker = str(body.get("speaker") or "").strip()[:80]
        if not speaker or body.get("agreed") is not True:
            raise ValueError("enter the speaker's name and tick the permission box")
        d = self._voice_dir(name)
        os.makedirs(os.path.join(d, "wavs"), exist_ok=True)
        with open(os.path.join(d, "consent.json"), "w", encoding="utf-8") as f:
            json.dump({"speaker": speaker, "statement": str(body.get("statement") or "")[:600],
                       "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "recorded_by": (user or {}).get("email", "")}, f, indent=2)
        return self.voice_dataset(name)

    def save_voice_take(self, name, key, wav):
        import soundfile as sf
        d = self._voice_dir(name)
        if not self._voice_consent(d):
            raise ValueError("record the speaker's permission first")
        lines = self.voice_lines()
        if key not in {ln["key"] for ln in lines}:
            raise ValueError("that line is not in the current script")
        try:
            info = sf.info(io.BytesIO(wav))
        except Exception:
            raise ValueError("not a WAV file")
        if info.samplerate != self.VOICE_SR or info.channels != 1 or not 0.3 <= info.duration <= 40:
            raise ValueError("the take must be mono 22050 Hz and 0.3 to 40 seconds long")
        path = os.path.join(d, "wavs", key + ".wav")
        with open(path + ".tmp", "wb") as f:
            f.write(wav)
        os.replace(path + ".tmp", path)
        with open(os.path.join(d, "metadata.csv"), "w", encoding="utf-8", newline="\n") as f:      # id|text, for training
            for ln in lines:
                if os.path.isfile(os.path.join(d, "wavs", ln["key"] + ".wav")):
                    f.write(f"{ln['key']}.wav|{ln['text'].replace('|', ' ')}\n")
        return self.voice_dataset(name)

    # ---- the agent's voice (the /flow page) ----
    def rec_dir(self, flow):
        self.flow_path(flow)                       # validates the name
        return os.path.join(self.cfg["tts"]["recorded_lines_dir"], flow)

    def list_recordings(self, flow):
        d = self.rec_dir(flow)
        return sorted(os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".wav")) if os.path.isdir(d) else []

    def save_recording(self, flow, key, wav):
        if not LINE_KEY.match(key) or wav[:4] != b"RIFF":
            raise ValueError("bad line name or not a WAV file")
        d = self.rec_dir(flow)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, key + ".wav")
        with open(path, "wb") as f:
            f.write(wav)
        if self.conv.voice:
            self.conv.voice.forget(path)
        return {"saved": True}

    def delete_recording(self, flow, key):
        if not LINE_KEY.match(key):
            raise ValueError("bad line name")
        path = os.path.join(self.rec_dir(flow), key + ".wav")
        if os.path.exists(path):
            os.remove(path)
        if self.conv.voice:
            self.conv.voice.forget(path)
        return {"deleted": True}

    def voices(self):
        """Only the piper voices installed in models/piper (they run on this server; no Microsoft voices)."""
        from .tts import PIPER_DIR
        cur = {"voice": self.cfg["tts"]["voice"], "rate": self.cfg["tts"]["rate"], "engine": "piper"}
        female = {"amy", "lessac", "kristin", "kathleen", "hfc_female", "ljspeech", "libritts", "jenny_dioco",
                  "southern_english_female", "cori", "alba", "jenny"}
        vs = []
        for f in sorted(os.listdir(PIPER_DIR)) if os.path.isdir(PIPER_DIR) else []:
            if f.endswith(".onnx") and os.path.exists(os.path.join(PIPER_DIR, f + ".json")):
                name = f[:-5]
                parts = name.split("-")
                vs.append({"name": name, "locale": parts[0].replace("_", "-"), "person": voice_person(name),
                           "gender": "Female" if len(parts) > 1 and parts[1] in female else "Male"})
        return {**cur, "voices": vs}

    def _piper_voice_ok(self, voice):
        return any(v["name"] == voice for v in self.voices()["voices"])

    def preview_voice(self, voice, rate, text):
        from .tts import Voice
        if not self._piper_voice_ok(voice):
            raise ValueError("unknown voice")
        v = self._voice_for(voice)          # the same loaded voice every time: model and lines stay cached
        return wav_bytes(v.sentence(None, text[:300]), 24000)

    def set_voice(self, voice, rate):
        if not self._piper_voice_ok(voice) or not re.match(r"^[+-]\d{1,3}%$", rate or ""):
            raise ValueError("bad voice or speed")
        self.cfg["tts"]["voice"], self.cfg["tts"]["rate"] = voice, rate
        self.cfg["call"]["agent_name"] = voice_person(voice)
        if self.conv.voice:
            self.conv.voice.voice, self.conv.voice.rate = voice, rate
            self._voice_job = self.conv.prepare_voice()       # new calls wait for the new voice's lines
        cfg_file = os.path.join(PROJECT_DIR, "config.yaml")      # keep it after a restart
        with open(cfg_file, encoding="utf-8-sig") as f:
            text = f.read()
        text = re.sub(r"(?m)^(\s+voice:\s*)\S+", lambda m: m.group(1) + voice, text, count=1)
        text = re.sub(r"(?m)^(\s+rate:\s*)\"[^\"]*\"", lambda m: m.group(1) + f'"{rate}"', text, count=1)
        with open(cfg_file, "w", encoding="utf-8") as f:
            f.write(text)
        return {"voice": voice, "rate": rate}

    def live_calls(self):
        return [{"call_id": c.log.call_id, "source": c.source, "phone": c.meta.get("phone", ""),
                 "agent": c.meta.get("agent", ""), "campaign": c.meta.get("campaign", ""),
                 "stage": c.script.stage, "turns": len(c.history),
                 "mood": c.history[-1].get("state") if c.history else "",
                 "seconds": round(time.time() - c.started)}
                for c in self.calls.values() if not c.done]

    # ---- server load page ----
    def _sample(self):
        """One reading of this machine: CPU %, memory, disk, network, calls. Kept for 30 minutes."""
        import shutil, subprocess
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
        idle, total = v[3] + v[4], sum(v)
        prev = getattr(self, "_cpu_prev", None)
        self._cpu_prev = (idle, total)
        cpu = 0.0 if not prev or total == prev[1] else 100.0 * (1 - (idle - prev[0]) / (total - prev[1]))
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, val = line.split(":")
                mem[k] = int(val.split()[0]) * 1024
        rx = tx = 0
        with open("/proc/net/dev") as f:
            for line in f.readlines()[2:]:
                name, data = line.split(":", 1)
                if name.strip() != "lo":
                    d = data.split()
                    rx += int(d[0]); tx += int(d[8])
        now = time.time()
        pn = getattr(self, "_net_prev", None)
        self._net_prev = (now, rx, tx)
        rate = (0, 0) if not pn else ((rx - pn[1]) * 8 / (now - pn[0]), (tx - pn[2]) * 8 / (now - pn[0]))
        try:
            out = subprocess.run(["asterisk", "-rx", "core show calls"], capture_output=True, text=True, timeout=3).stdout
            ast = int(out.split()[0]) if out.split() and out.split()[0].isdigit() else None
        except Exception:
            ast = None
        du = shutil.disk_usage("/")
        asr = getattr(getattr(self, "conv", None), "assessor", None)
        asr = getattr(asr, "asr", None)
        return {"t": round(now), "cpu": round(cpu, 1), "load": list(os.getloadavg()), "cores": os.cpu_count(),
                "mem_used": mem.get("MemTotal", 0) - mem.get("MemAvailable", 0), "mem_total": mem.get("MemTotal", 0),
                "disk_used": du.used, "disk_total": du.total, "rx_bps": round(rate[0]), "tx_bps": round(rate[1]),
                "asterisk_calls": ast, "bot_calls": len(self.live_calls()),
                "asr_busy": getattr(asr, "busy", None), "asr_workers": getattr(asr, "workers", None)}

    def _sampler(self):
        import collections
        self._hist = collections.deque(maxlen=360)         # 360 x 5 s = 30 minutes
        while True:
            try:
                self._hist.append(self._sample())
            except Exception as e:
                print(f"[server page] reading failed: {e}")
            time.sleep(5)

    def server_stats(self):
        if not getattr(self, "_sampler_on", False):
            self._sampler_on = True
            threading.Thread(target=self._sampler, daemon=True).start()
            time.sleep(1.2)
        hist = list(getattr(self, "_hist", []))
        hit = getattr(self, "_today_cache", None)
        if not hit or time.time() - hit[0] > 15:
            hit = (time.time(), self._today_by_bot())
            self._today_cache = hit
        up = 0
        try:
            with open("/proc/uptime") as f:
                up = int(float(f.read().split()[0]))
        except OSError:
            pass
        asr = getattr(getattr(getattr(self, "conv", None), "assessor", None), "asr", None)
        return {"now": hist[-1] if hist else self._sample(), "history": hist, "uptime_s": up,
                "started": getattr(self, "_started_at", None), "today": hit[1], "live": self.live_calls(),
                "speech": asr.load() if asr is not None and hasattr(asr, "load") else None}

    def _today_by_bot(self):
        """Today's calls per bot, from the call folders (call_YYYYmmdd_...)."""
        d = self.cfg["logs"]["dir"]
        day = time.strftime("call_%Y%m%d_")
        xfer = set(self.cfg["telephony"]["transfer"].get("outcomes", []) or ["transferred to specialist"])
        bots, tot = {}, {"calls": 0, "transfers": 0, "seconds": 0, "outcomes": {}}
        try:
            ids = [n for n in os.listdir(d) if n.startswith(day) and CALL_ID_RE.match(n)]
        except OSError:
            ids = []
        for cid in ids:
            try:
                c = cached_call(d, cid)
            except Exception:
                continue
            agent = str((c.get("meta") or {}).get("agent") or "browser")
            out = c.get("outcome") or "unknown"
            secs = c.get("seconds") or 0
            b = bots.setdefault(agent, {"calls": 0, "transfers": 0, "seconds": 0, "last": ""})
            b["calls"] += 1; b["seconds"] += secs; b["last"] = max(b["last"], cid)
            tot["calls"] += 1; tot["seconds"] += secs
            tot["outcomes"][out] = tot["outcomes"].get(out, 0) + 1
            if out in xfer:
                b["transfers"] += 1; tot["transfers"] += 1
        return {"bots": bots, "total": tot}

    # ---- data for the dashboard ----
    def list_calls(self):
        d = self.cfg["logs"]["dir"]
        if not os.path.isdir(d):
            return []
        ids = sorted((n for n in os.listdir(d) if CALL_ID_RE.match(n)), reverse=True)
        out = []
        for cid in ids:
            c = dict(cached_call(d, cid))
            for k in ("meta", "closer", "seconds"):
                c.pop(k, None)
            out.append(c)
        return out

    DISPO = {"transferred to specialist": "XFER", "asked for a person": "PERSON", "no vehicle": "NOV",
             "call back later": "CALLBK", "not interested": "NI", "do not call": "DNC", "no response": "NR",
             "hung up / stopped": "HANGUP", "ended": "END", "in progress": "LIVE",
             "time limit": "TIMEOUT", "customer ended call": "CUSTEND", "cut off": "CUT",
             "no one on line": "NOONE", "voicemail left": "VM", "answering machine": "AMD", "ringing": "RING"}

    def report(self, since=None, until=None):
        """One row per call in [since, until] (call-id timestamps, 'YYYYmmddHHMMSS'), for the /reports page."""
        d = self.cfg["logs"]["dir"]
        if not os.path.isdir(d):
            return {"rows": [], "transfer_outcomes": []}
        rows, bots = [], self._bots_raw()
        for cid in sorted((n for n in os.listdir(d) if CALL_ID_RE.match(n)), reverse=True):
            stamp = cid[5:13] + cid[14:20]
            if (since and stamp < since) or (until and stamp > until):
                continue
            c = cached_call(d, cid)
            meta, closer, secs = c["meta"], c["closer"], c["seconds"]
            out = c["outcome"] or "unknown"
            if out == "in progress" and not self._live(cid):     # cut off (e.g. a restart) before it finished
                out = "cut off"
            rows.append({"closer": closer.get("user", ""), "closer_status": closer.get("status", ""),
                         "closer_time": closer.get("time", ""),
                         "transferred": out in self.cfg["telephony"]["transfer"].get("outcomes", []),
                         "ts": time.mktime(time.strptime(cid[5:20], "%Y%m%d_%H%M%S")),"call_id": cid, "time": f"{cid[5:9]}-{cid[9:11]}-{cid[11:13]} {cid[14:16]}:{cid[16:18]}:{cid[18:20]}",
                         "source": meta.get("source", ""), "phone": meta.get("phone", ""),
                         "lead_id": meta.get("lead_id", ""), "campaign": meta.get("campaign", ""),
                         "agent": meta.get("agent", ""), "bot_name": (bots.get(str(meta.get("agent", ""))) or {}).get("name", ""),
                         "uuid": meta.get("uuid", ""), "server": meta.get("remote", ""),
                         "voice": meta.get("voice", ""), "flow": meta.get("flow", ""),
                         "outcome": out, "code": self.DISPO.get(out, out.upper()[:8]),
                         "seconds": secs, "turns": c["customer_turns"], "mood": c["last_mood"],
                         "has_audio": c["has_audio"]})
        self.resolve_closers(rows)
        return {"rows": rows, "transfer_outcomes": self.cfg["telephony"]["transfer"].get("outcomes", []),
                "live": len(self.live_calls())}

    def _call_dir(self, call_id):
        d = os.path.join(self.cfg["logs"]["dir"], call_id)
        if not CALL_ID_RE.match(call_id) or not os.path.isdir(d):
            raise FileNotFoundError("no such call")
        return d

    def _live(self, call_id):
        c = self.calls.get(call_id)
        return c is not None and not c.done

    def edit_call(self, call_id, body):
        """Saves outcome / note / corrected transcript lines in edits.json (the original transcript stays)."""
        d = self._call_dir(call_id)
        edits = read_edits(d)
        if "outcome" in body:
            v = str(body["outcome"] or "").strip()[:80]
            if v:
                edits["outcome"] = v
            else:
                edits.pop("outcome", None)
        if "note" in body:
            v = str(body["note"] or "").strip()[:2000]
            if v:
                edits["note"] = v
            else:
                edits.pop("note", None)
        for n, text in (body.get("text") or {}).items():
            if str(n).isdigit():
                edits.setdefault("text", {})[str(n)] = str(text)[:2000]
        for n in body.get("restore") or []:          # back to what was really said
            edits.get("text", {}).pop(str(n), None)
        if not edits.get("text"):
            edits.pop("text", None)
        p = os.path.join(d, "edits.json")
        if edits:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(edits, f, ensure_ascii=False, indent=1)
        elif os.path.exists(p):
            os.remove(p)
        return read_call(self.cfg["logs"]["dir"], call_id)

    def delete_call(self, call_id):
        """Removes the call's folder (transcript + recordings). Leads and do-not-call entries are kept."""
        d = self._call_dir(call_id)
        if self._live(call_id):
            raise ValueError("this call is still in progress")
        import shutil
        shutil.rmtree(d)
        self.calls.pop(call_id, None)
        return {"deleted": call_id}

    def stats(self):
        # the totals are kept for a few seconds: every open dashboard tab polls this, and with thousands
        # of calls recounting them on each poll slows the server down while the bots are busy
        hit = getattr(self, "_stats_cache", None)
        if hit and time.time() - hit[0] < 8:
            totals = hit[1]
        else:
            calls = self.list_calls()
            outcomes, moods = {}, {}
            for c in calls:
                outcomes[c["outcome"] or "unknown"] = outcomes.get(c["outcome"] or "unknown", 0) + 1
                for m in c["moods"]:
                    moods[m] = moods.get(m, 0) + 1
            totals = {"calls": len(calls), "leads": len(read_csv(self.cfg["logs"]["leads_file"])),
                      "dnc": len(read_csv(self.cfg["logs"]["dnc_file"])),
                      "turns": sum(c["customer_turns"] for c in calls), "outcomes": outcomes, "moods": moods}
            self._stats_cache = (time.time(), totals)
        asr = getattr(getattr(self.conv, "assessor", None), "asr", None) if getattr(self, "conv", None) else None
        return {**totals, "status": self.status, "live": self.live_calls(),
                "load": asr.load() if asr is not None and hasattr(asr, "load") else None,
                "phone": {"enabled": bool(self.cfg["telephony"]["enabled"]), "port": self.cfg["telephony"]["port"],
                          "transfer": self.cfg["telephony"]["transfer"]},
                "config": {"company": self.cfg["call"]["company_name"], "agent": self.cfg["call"]["agent_name"],
                           "vehicle": self.cfg["call"]["vehicle"], "asr": self.cfg["asr"]["model"],
                           "tts": f"{self.cfg['tts']['engine']} / {self.cfg['tts']['voice']}"}}


# open to visitors without an account: the home page, the browser demo, and the dialer's own calls
PUBLIC_PAGES = {"/", "/landing", "/talk", "/app.css", "/api/voices", "/api/stats"}
PUBLIC_PREFIX = ("/api/phone/", "/api/auth/", "/api/call/")
PRIVATE_PAGES = {"/dashboard", "/flow", "/dialer", "/reports", "/users", "/bots", "/record-voice", "/server"}
# what member/viewer accounts may open: the dashboard and reports pages and the APIs they read
MEMBER_PATHS = {"/", "/landing", "/dashboard", "/reports", "/app.css",
                "/api/stats", "/api/calls", "/api/leads", "/api/report", "/api/vici/agents", "/api/recordings.zip"}
MEMBER_PREFIX = ("/api/auth/", "/api/calls/", "/api/phone/")


def _member_allowed(path):
    return path in MEMBER_PATHS or path.startswith(MEMBER_PREFIX)


def make_handler(app):
    auth = Auth((app.cfg.get("auth") or {}).get("signup_code", ""))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _user(self):
            return auth.user_from(self.headers.get("Cookie"))

        def _gate(self, path):
            """True when the request may go on; otherwise sends the login redirect / 401."""
            user = self._user()
            if user and not Auth.can_manage(user) and not _member_allowed(path):
                # members/viewers: dashboard and reports only
                if path.startswith("/api/"):
                    self._send(403, {"error": "your account can only use the dashboard and reports"})
                else:
                    self.send_response(302)
                    self.send_header("Location", "/dashboard")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                return False
            if path in PUBLIC_PAGES or path.startswith(PUBLIC_PREFIX) or user:
                return True
            if path in PRIVATE_PAGES:
                self.send_response(302)
                self.send_header("Location", "/?login=1&next=" + path)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._send(401, {"error": "please log in"})
            return False

        def _auth(self, path):
            body = self._json()
            secure = self.headers.get("X-Forwarded-Proto") == "https"
            ip = self.headers.get("X-Forwarded-For", self.client_address[0]).split(",")[0].strip()
            try:
                if path == "/api/auth/signup":
                    user = auth.signup(body.get("name"), body.get("email"), body.get("password"),
                                       body.get("company"), body.get("code"))
                elif path == "/api/auth/login":
                    user = auth.login(body.get("email"), body.get("password"), ip)
                elif path == "/api/auth/logout":
                    return self._send(200, {"ok": True}, headers={"Set-Cookie": auth.clear_cookie()})
                else:
                    return self._send(404, {"error": "not found"})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except PermissionError as e:
                return self._send(403, {"error": str(e)})
            return self._send(200, {"user": user}, headers={"Set-Cookie": auth.make_cookie(user["email"], secure)})

        def _send(self, code, body, ctype="application/json", headers=None):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, default=str).encode("utf-8")
            elif isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if "Cache-Control" not in (headers or {}):
                self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            try:
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass                      # the browser left before the reply arrived

        def _file(self, path, ctype):
            if not os.path.isfile(path):
                return self._send(404, {"error": "not found"})
            with open(path, "rb") as f:
                body = f.read()
            if ctype.startswith("audio/"):
                return self._media(body, ctype)
            self._send(200, body, ctype)

        def _media(self, body, ctype, filename=None):
            """Audio with byte-range support, so players can seek/stream and downloads resume."""
            total, start, end = len(body), 0, len(body) - 1
            m = re.match(r"^bytes=(\d*)-(\d*)$", (self.headers.get("Range") or "").strip())
            code = 200
            if m and total and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = min(int(m.group(2)), total - 1) if m.group(2) else total - 1
                else:
                    start = max(0, total - int(m.group(2)))
                if start > end or start >= total:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                code = 206
            part = body[start:end + 1]
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(part)))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "private, max-age=3600")
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            try:
                self.wfile.write(part)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else b""

        def _pcm(self):
            """The caller's audio: 16-bit samples (audio/L16, the talk page) or float32 (older pages)."""
            raw = self._body()
            if (self.headers.get("Content-Type") or "").lower().startswith("audio/l16"):
                return np.frombuffer(raw[:len(raw) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
            return np.frombuffer(raw[:len(raw) // 4 * 4], dtype=np.float32).copy()

        def _json(self):
            try:
                return json.loads(self._body() or b"{}")
            except ValueError:
                return {}

        def _phone(self, path):
            """Called by the Asterisk dialplan with CURL(): plain-text answers are easy to use there."""
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            uuid = q.get("uuid", "").lower()
            if path == "/api/phone/prep":
                app.note_dialer(uuid, self.client_address[0], "prep",
                                {k: q.get(k, "") for k in ("phone", "lead_id", "campaign")})
                if uuid:
                    app.pending[uuid] = {k: q[k] for k in ("phone", "lead_id", "vehicle", "campaign", "name", "chan")
                                         if q.get(k)}
                    if re.fullmatch(r"\d{3,10}", q.get("agent", "")):   # which bot (remote agent) took the call
                        app.pending[uuid]["agent"] = q["agent"]
                    if q.get("vehicle"):     # the call connects next: make this lead's lines meanwhile
                        app.conv.prepare_voice(q["vehicle"])
                return self._send(200, "OK", "text/plain")
            r = app.phone_result(uuid)
            if path == "/api/phone/result_full":     # action,did,caller_id_name for the dialplan's CUT()
                return self._send(200, f"{r['action']},{r.get('did', '')},{r.get('caller_id_name', '')}",
                                  "text/plain")
            return self._send(200, r["action"], "text/plain")

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            logs = app.cfg["logs"]["dir"]
            if not self._gate(path):
                return
            if path in ("/", "/landing"):     # the public home page, with sign up and log in
                return self._file(os.path.join(WEB_DIR, "landing.html"), "text/html; charset=utf-8")
            if path == "/dashboard":
                return self._file(os.path.join(WEB_DIR, "dashboard.html"), "text/html; charset=utf-8")
            if path == "/api/auth/me":
                u = self._user()
                return self._send(200 if u else 401, {"user": u, "signup_code_needed": auth.needs_code()})
            if path == "/talk":
                return self._file(os.path.join(WEB_DIR, "talk.html"), "text/html; charset=utf-8")
            if path == "/flow":
                return self._file(os.path.join(WEB_DIR, "flow.html"), "text/html; charset=utf-8")
            if path == "/users":
                if not Auth.can_manage(self._user()):
                    self.send_response(302)
                    self.send_header("Location", "/dashboard")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                return self._file(os.path.join(WEB_DIR, "users.html"), "text/html; charset=utf-8")
            if path == "/api/admin/users":
                if not Auth.can_manage(self._user()):
                    return self._send(403, {"error": "only owners and admins can manage users"})
                return self._send(200, {"users": auth.list_users(), "me": self._user(), "roles": list(Auth.ROLES)})
            if path == "/dialer":
                return self._file(os.path.join(WEB_DIR, "dialer.html"), "text/html; charset=utf-8")
            if path == "/record-voice":
                return self._file(os.path.join(WEB_DIR, "record_voice.html"), "text/html; charset=utf-8")
            m = re.match(r"^/api/voice-data/([\w-]+)/([\w-]+)\.wav$", path)
            if m:
                try:
                    return self._file(os.path.join(app._voice_dir(m.group(1)), "wavs", m.group(2) + ".wav"), "audio/wav")
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
            m = re.match(r"^/api/voice-data/([\w-]+)$", path)
            if m:
                try:
                    return self._send(200, app.voice_dataset(m.group(1)))
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
            if path == "/server":
                return self._file(os.path.join(WEB_DIR, "server.html"), "text/html; charset=utf-8")
            if path == "/bots":
                return self._file(os.path.join(WEB_DIR, "bots.html"), "text/html; charset=utf-8")
            if path == "/api/bots":
                day = (parse_qs(urlparse(self.path).query).get("day") or [""])[0]
                return self._send(200, app.bots(day))
            if path == "/api/dialer":
                return self._send(200, app.dialer_settings())
            if path == "/api/vici/agents":
                return self._send(200, app.vici_agents())
            if path == "/reports":
                return self._file(os.path.join(WEB_DIR, "reports.html"), "text/html; charset=utf-8")
            if path == "/api/report":
                q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                ok = lambda s: s if re.fullmatch(r"\d{14}", s or "") else None
                since, until = ok(q.get("from")), ok(q.get("to"))
                if (q.get("mins") or "").isdigit():      # "last N minutes" by the server's own clock
                    since = time.strftime("%Y%m%d%H%M%S", time.localtime(time.time() - int(q["mins"]) * 60))
                r = app.report(since, until)
                r["server_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
                return self._send(200, r)
            if path == "/api/flows":
                return self._send(200, app.list_flows())
            if path == "/api/voices":
                return self._send(200, app.voices())
            if path == "/api/voice/preview":
                q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                return self._send(200, app.preview_voice(q.get("voice", ""), q.get("rate", "+0%"),
                                                         q.get("text", "Hello, this is a voice test.")), "audio/wav")
            m = re.match(r"^/api/flows/([\w-]+)/rec$", path)
            if m:
                return self._send(200, app.list_recordings(m.group(1)))
            m = re.match(r"^/api/flows/([\w-]+)/rec/([\w-]+)\.wav$", path)
            if m:
                return self._file(os.path.join(app.rec_dir(m.group(1)), m.group(2) + ".wav"), "audio/wav")
            m = re.match(r"^/api/flows/([\w-]+)$", path)
            if m:
                p = app.flow_path(m.group(1))
                if not os.path.exists(p):
                    return self._send(404, {"error": "no such flow"})
                return self._send(200, load_script(p))
            if path == "/app.css":
                return self._file(os.path.join(WEB_DIR, "app.css"), "text/css; charset=utf-8")
            if path in ("/api/phone/prep", "/api/phone/result", "/api/phone/result_full"):
                return self._phone(path)
            if path == "/api/server":
                return self._send(200, app.server_stats())
            if path == "/api/stats":
                st = app.stats()
                if not self._user():          # the public demo only needs the model status and agent name
                    st = {"status": st["status"], "config": st["config"]}
                return self._send(200, st)
            if path == "/api/calls":
                return self._send(200, app.list_calls())
            if path == "/api/leads":
                return self._send(200, read_csv(app.cfg["logs"]["leads_file"]))
            if path == "/api/dnc":
                return self._send(200, read_csv(app.cfg["logs"]["dnc_file"]))
            m = re.match(r"^/api/calls/(call_\d{8}_\d{6}(?:_\d+)?)$", path)
            if m and os.path.isdir(os.path.join(logs, m.group(1))):
                return self._send(200, read_call(logs, m.group(1)))
            m = re.match(r"^/api/calls/(call_\d{8}_\d{6}(?:_\d+)?)/closer$", path)
            if m and os.path.isdir(os.path.join(logs, m.group(1))):
                force = "refresh=1" in (urlparse(self.path).query or "")
                return self._send(200, app.closer_for(m.group(1), force=force))
            if path == "/api/recordings.zip":       # every recording for one phone number, as a zip
                digits = re.sub(r"\D", "", (parse_qs(urlparse(self.path).query).get("phone") or [""])[0])
                if len(digits) < 4:
                    return self._send(400, {"error": "enter at least 4 digits of the number"})
                import zipfile
                hits = [r for r in app.report()["rows"] if r.get("has_audio")
                        and digits in re.sub(r"\D", "", str(r.get("phone", "")))][:200]
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                    for r in hits:
                        wav = full_recording(os.path.join(logs, r["call_id"]), done=not app._live(r["call_id"]))
                        if wav is not None:
                            stamp = re.sub(r"[^\w-]", "-", r.get("time", ""))
                            z.writestr(f"{re.sub(r'[^\w+-]', '', str(r.get('phone') or digits))}_{stamp}_{r['call_id']}.wav", wav)
                if not hits:
                    return self._send(404, {"error": "no recordings for that number"})
                return self._media(buf.getvalue(), "application/zip", f"recordings_{digits}.zip")
            m = re.match(r"^/api/calls/(call_\d{8}_\d{6}(?:_\d+)?)/recording\.wav$", path)
            if m and os.path.isdir(os.path.join(logs, m.group(1))):
                cid = m.group(1)
                wav = full_recording(os.path.join(logs, cid), done=not app._live(cid))
                if wav is None:
                    return self._send(404, {"error": "this call has no recordings"})
                name = re.sub(r"[^\w.-]", "_", (parse_qs(urlparse(self.path).query).get("name") or [""])[0])[:80]
                return self._media(wav, "audio/wav", (name or cid) + ".wav" if "dl=1" in (urlparse(self.path).query or "") else None)
            m = re.match(r"^/api/calls/(call_\d{8}_\d{6}(?:_\d+)?)/([\w.-]+\.wav)$", path)
            if m:
                return self._file(os.path.join(logs, m.group(1), m.group(2)), "audio/wav")
            m = re.match(r"^/api/call/line/([0-9a-f]{20})\.(mp3|wav)$", path)
            if m:                                # an agent line: never changes, so the browser keeps it
                f = os.path.join(LINE_DIR, f"{m.group(1)}.{m.group(2)}")
                if not os.path.isfile(f):
                    return self._send(404, {"error": "not found"})
                with open(f, "rb") as fh:
                    return self._send(200, fh.read(), "audio/mpeg" if m.group(2) == "mp3" else "audio/wav",
                                      headers={"Cache-Control": "public, max-age=31536000, immutable"})
            m = re.match(r"^/api/call/([\w-]+)/audio/(\d+)$", path)
            if m and m.group(1) in app.calls and int(m.group(2)) in app.calls[m.group(1)].audio:
                wav = app.calls[m.group(1)].audio[int(m.group(2))]
                mp3 = mp3_from_wav(wav)
                return self._send(200, mp3, "audio/mpeg") if mp3 else self._send(200, wav, "audio/wav")
            self._send(404, {"error": "not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            if path.startswith("/api/auth/"):
                return self._auth(path)
            if not self._gate(path):
                return
            me = self._user()
            if path.startswith("/api/admin/"):
                if not Auth.can_manage(me):
                    return self._send(403, {"error": "only owners and admins can manage users"})
                body = self._json()
                try:
                    if path == "/api/admin/users":
                        return self._send(200, {"users": auth.invite(me, body.get("email"), body.get("role", "member"),
                                                                     body.get("name", ""))})
                    if path == "/api/admin/users/update":
                        ch = {k: body[k] for k in ("role", "disabled", "name", "password", "sign_out") if k in body}
                        return self._send(200, {"users": auth.update_user(me, body.get("email"), ch)})
                    if path == "/api/admin/users/delete":
                        return self._send(200, {"users": auth.delete_user(me, body.get("email"))})
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
                except PermissionError as e:
                    return self._send(403, {"error": str(e)})
                return self._send(404, {"error": "not found"})
            if me and me.get("role") == "viewer" and not path.startswith("/api/call/"):
                self._body()
                return self._send(403, {"error": "viewers can look but not change anything"})
            try:
                if path == "/api/call/start":
                    body = self._json()
                    vehicle = (body.get("vehicle") or "").strip() or app.cfg["call"]["vehicle"]
                    call = app.new_call(vehicle)
                    with call.lock:
                        greeting = call.start()
                    return self._send(200, {"call_id": call.log.call_id, "agent": greeting,
                                            "stage": call.script.stage, "models": app.status})
                if path == "/api/dialer":
                    try:
                        return self._send(200, app.save_dialer(self._json()))
                    except ValueError as e:
                        return self._send(400, {"error": str(e)})
                if path == "/api/bots":
                    try:
                        return self._send(200, app.save_bot(self._json()))
                    except ValueError as e:
                        return self._send(400, {"error": str(e)})
                if path == "/api/voice":
                    body = self._json()
                    return self._send(200, app.set_voice(body.get("voice"), body.get("rate", "+0%")))
                m = re.match(r"^/api/voice-data/([\w-]+)/(consent|rec/[\w-]+)$", path)
                if m:
                    try:
                        if m.group(2) == "consent":
                            return self._send(200, app.voice_consent(m.group(1), self._json(), me))
                        return self._send(200, app.save_voice_take(m.group(1), m.group(2)[4:], self._body()))
                    except ValueError as e:
                        return self._send(400, {"error": str(e)})
                m = re.match(r"^/api/flows/([\w-]+)/rec/([\w-]+)(/delete)?$", path)
                if m:
                    if m.group(3):
                        self._body()
                        return self._send(200, app.delete_recording(m.group(1), m.group(2)))
                    return self._send(200, app.save_recording(m.group(1), m.group(2), self._body()))
                m = re.match(r"^/api/flows/([\w-]+)(/activate)?$", path)
                if m:
                    if m.group(2):
                        self._body()
                        return self._send(200, app.activate_flow(m.group(1)))
                    return self._send(200, app.save_flow(m.group(1), self._json()))
                m = re.match(r"^/api/calls/(call_\d{8}_\d{6}(?:_\d+)?)/(edit|delete)$", path)
                if m:                                # dashboard: fix a call's details, or remove it
                    body = self._json()
                    try:
                        if m.group(2) == "delete":
                            return self._send(200, app.delete_call(m.group(1)))
                        return self._send(200, app.edit_call(m.group(1), body))
                    except FileNotFoundError as e:
                        return self._send(404, {"error": str(e)})
                    except ValueError as e:
                        return self._send(409, {"error": str(e)})
                m = re.match(r"^/api/call/([\w-]+)/(turn|text|end|interrupt)$", path)
                if not m or m.group(1) not in app.calls:
                    return self._send(404, {"error": "no such call"})
                call, action = app.calls[m.group(1)], m.group(2)
                with call.lock:
                    if action == "end":
                        self._body()
                        return self._send(200, {"summary": call.finish()})
                    if call.done:                    # speech that arrived after the call was ended
                        self._body()
                        return self._send(409, {"error": "this call has ended"})
                    if action == "turn":
                        if app.status["models"] != "ready":
                            return self._send(409, {"error": f"models are {app.status['models']}"
                                                    + (f": {app.status['error']}" if app.status["error"] else "")})
                        y = self._pcm()
                        return self._send(200, call.turn(y=y))
                    if action == "interrupt":        # the caller talked over the agent in the browser
                        if app.status["models"] != "ready":
                            return self._send(409, {"error": f"models are {app.status['models']}"})
                        q = {k: float(v[0]) for k, v in parse_qs(urlparse(self.path).query).items()}
                        y = self._pcm()
                        at, length = q.get("at", 0.0), q.get("length", 0.0)
                        at, length = (v if np.isfinite(v) else 0.0 for v in (at, length))
                        r = call.interrupted(y, at, length, asked=q.get("asked", 0) > 0)
                        if r is True:
                            return self._send(200, {"answered": True, **call.last_turn})
                        if r == "ask":
                            return self._send(200, {"answered": False, "ask": call.ask_audio[2],
                                                    "text": call.ask_audio[3]})
                        return self._send(200, {"answered": False, "hold": r == "hold",
                                                "resume_at": call.resume_at(at)})
                    body = self._json()
                    return self._send(200, call.turn(text=body.get("text", ""), state=body.get("state")))
            except Exception as e:
                import traceback
                traceback.print_exc()
                return self._send(500, {"error": str(e)})

    return Handler


def serve(cfg, build_assessor, build_voice, host=None, port=8000):
    app = App(cfg, build_assessor, build_voice)
    tel = cfg["telephony"]
    if tel["enabled"]:
        from .telephony import PhoneServer
        PhoneServer(app, tel["host"], tel["port"]).start()
        host = host or "0.0.0.0"      # the dialplan's CURL() calls must reach this server from the network
    httpd = ThreadingHTTPServer((host or "127.0.0.1", port), make_handler(app))
    print(f"🌐 Dashboard:  http://localhost:{port}/\n🎙  Talk page:  http://localhost:{port}/talk\n"
          "   (models load in the background; Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for c in app.calls.values():
            c.finish()
        httpd.server_close()
        print("\nBye.")
