"""Live phone calls from VICIdial / Asterisk through AudioSocket.

Asterisk's AudioSocket() dialplan app opens a TCP connection to this server for each call and
streams the caller's audio (8 kHz, 16-bit mono, 20 ms frames). We stream the agent's voice back the
same way, and send a hangup frame when the script ends the call.

Frame format: 1 byte type, 2 bytes big-endian length, payload.
    0x00 hangup   0x01 call UUID (16 bytes)   0x10 audio (signed linear 8 kHz)   0xff error
"""
import json
import os
import socket
import struct
import threading
import time
import uuid as uuidlib
from collections import deque

import numpy as np

from . import amd
from .audio_io import SpeechDetector, resample

KIND_HANGUP, KIND_UUID, KIND_AUDIO, KIND_ERROR = 0x00, 0x01, 0x10, 0xFF
LINE_SR = 8000
FRAME_MS = 20
LEAD_S = 0.12              # voice sent ahead of real time: a short stall in this process then isn't heard as a gap
FRAME_BYTES = LINE_SR * FRAME_MS // 1000 * 2       # 320 bytes = 20 ms of 8 kHz 16-bit audio
HOLD_WAIT_S = 20                                    # how long the agent waits after "hold on" / "one second"


def ra_ingroup_transfer(app, meta, xfer_cfg):
    """Ask VICIdial (agent API ra_call_control) to move the bot's customer into the closers' in-group.
    The dialer then takes the customer out of the bot's session, so the bot (remote agent) is free at once,
    instead of the closer talking inside the bot's session (shown as 3-WAY) until the call ends.
    Returns the in-group on success, or "" so the caller falls back to the SIP transfer."""
    import json
    from urllib.parse import urlencode
    from urllib.request import urlopen
    ingroup = str(xfer_cfg.get("ingroup") or "AIXFER")
    agent, call_id = str(meta.get("agent") or ""), str(meta.get("name") or "")
    if not agent or not call_id.startswith("V"):
        return ""
    try:
        d = app._dialer_raw()
        if not (d.get("vici_url") and d.get("api_user") and d.get("api_pass")):
            return ""
        q = {"source": "atlas", "user": d["api_user"], "pass": d["api_pass"], "function": "ra_call_control",
             "agent_user": agent, "stage": "INGROUPTRANSFER", "value": call_id, "ingroup_choices": ingroup}
        with urlopen(d["vici_url"].rstrip("/") + "/agc/api.php?" + urlencode(q), timeout=6) as r:
            text = r.read().decode("utf-8", "replace").strip()
    except Exception as e:
        print(f"📞 ra_call_control error: {e}")
        return ""
    if text.upper().startswith("SUCCESS"):
        return ingroup
    print(f"📞 ra_call_control refused: {text[:160]}")
    return ""


class Hangup(Exception):
    pass


class Ringing(Exception):
    """The line is still ringing: nobody has picked up, even though the call was connected to us."""


def resume_point(audio, sr, at):
    """The agent's voice from the start of the sentence it was cut off in (the last pause of 0.25 s+
    before `at` seconds), so a caller's "uh-huh" doesn't make it repeat the whole line."""
    audio = np.asarray(audio, np.float32)
    f = int(0.02 * sr)
    cut = min(int(at * sr), len(audio))
    n = cut // f
    if n < 2:
        return audio
    e = np.sqrt(np.mean(audio[:n * f].reshape(n, f) ** 2, axis=1))
    quiet = e < max(e.max() * 0.05, 1e-4)
    need, run, end = int(0.25 / 0.02), 0, n
    for i in range(n - 1, -1, -1):
        if not quiet[i]:
            run = 0
            continue
        if run == 0:
            end = i + 1                         # the pause ends here (searching backwards)
        run += 1
        if run >= need:
            return audio[end * f:]             # just after that pause
    return audio


class LineSocket:
    """One AudioSocket connection: a reader thread queues caller audio, writes are paced in real time."""

    def __init__(self, conn):
        self.conn = conn
        self.uuid = None
        self.frames = deque()                 # float32 frames at 8 kHz
        self.closed = False
        self.heard = False                    # any voice from the caller's side yet (else: nobody on the line)
        self.gaps, self.worst_gap = 0, 0.0    # times the bot's voice ran dry mid-line (heard as breaking up)
        self.ring, self.ringing = None, False  # amd.RingWatch while we're still checking for a ringing tone
        self.got_uuid = threading.Event()
        self.wlock = threading.Lock()
        threading.Thread(target=self._reader, daemon=True).start()

    def _recv(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.conn.recv(n - len(buf))
            if not chunk:
                raise Hangup()
            buf += chunk
        return buf

    def _reader(self):
        try:
            while True:
                kind, length = struct.unpack(">BH", self._recv(3))
                payload = self._recv(length) if length else b""
                if kind == KIND_UUID:
                    self.uuid = str(uuidlib.UUID(bytes=payload[:16]))
                    self.got_uuid.set()
                elif kind == KIND_AUDIO:
                    frame = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
                    self.frames.append(frame)
                    ring = self.ring
                    if ring is not None and ring.feed(frame):
                        self.ringing = True
                elif kind in (KIND_HANGUP, KIND_ERROR):
                    break
        except (Hangup, OSError):
            pass
        self.closed = True
        self.got_uuid.set()

    def send_frame(self, kind, payload=b""):
        try:
            with self.wlock:
                self.conn.sendall(struct.pack(">BH", kind, len(payload)) + payload)
        except (BrokenPipeError, ConnectionResetError) as e:   # Asterisk closed the socket: the caller hung up
            self.closed = True
            raise Hangup() from e

    def check_ringing(self):
        if self.ringing and self.ring is not None:
            raise Ringing()

    def next_frame(self, wait=0.2):
        """The next 20 ms of caller audio, or None if none arrives within `wait` seconds."""
        self.check_ringing()
        end = time.time() + wait
        while not self.frames:
            if self.closed:
                raise Hangup()
            if time.time() > end:
                return None
            time.sleep(0.005)
        return self.frames.popleft()[:LINE_SR * FRAME_MS // 1000]

    def late_speech(self, a_cfg, need_ms):
        """Frames of speech the caller said while the agent was working out its reply (they hadn't finished),
        or None. Checked before the reply plays, so the agent listens instead of talking over them."""
        frames = list(self.frames)
        if not frames:
            return None
        det = SpeechDetector(LINE_SR, a_cfg["vad_sensitivity"], a_cfg["energy_factor"])
        det.noise = max(getattr(self, "noise", 0.003), 1e-4)
        need, run, start = max(1, need_ms // FRAME_MS), 0, None
        for i, f in enumerate(frames):
            f = f[:LINE_SR * FRAME_MS // 1000]
            if det.is_speech(f):
                start = i if run == 0 else start
                run += 1
            else:
                run = max(0, run - 0.5)
                if run == 0:
                    start = None
            if run >= need:
                self.heard = True
                for _ in range(len(frames)):
                    self.frames.popleft()
                return frames[max(0, start - 10):]
        return None

    def play(self, audio, sr, a_cfg=None, barge_ms=0):
        """Send the agent's voice at real-time speed. With barge_ms, stop once the caller has talked over it
        that long and return (frames heard, seconds of the voice played); otherwise return (None, None)."""
        line = resample(np.asarray(audio, np.float32), sr, LINE_SR)
        pcm = (np.clip(line, -1, 1) * 32767).astype("<i2").tobytes()
        det = None
        if barge_ms and a_cfg:
            det = SpeechDetector(LINE_SR, a_cfg["vad_sensitivity"], a_cfg["energy_factor"])
            det.noise = max(getattr(self, "noise", 0.003), 1e-4)
        need, grace = max(1, barge_ms // FRAME_MS), 0.5     # ignore the first 0.5 s: line echo settling
        pre, run = deque(maxlen=need + 10), 0
        self.frames.clear()
        t0 = time.time()
        for i in range(0, len(pcm), FRAME_BYTES):
            if self.closed:
                raise Hangup()
            self.check_ringing()
            chunk = pcm[i:i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0")
            self.send_frame(KIND_AUDIO, chunk)
            while det and self.frames:
                f = self.frames.popleft()[:LINE_SR * FRAME_MS // 1000]
                if time.time() - t0 < grace:
                    continue
                pre.append(f)
                run = run + 1 if det.is_speech(f) else max(0, run - 0.5)    # dips between words don't reset it
                if run >= 10:                  # 200 ms of voice: someone is there
                    self.heard = True
                if run >= need:                # caller is talking over the agent: trail off and listen
                    self._fade_out(line, i // 2 + FRAME_BYTES // 2)
                    return list(pre), i / 2 / LINE_SR
            ahead = t0 + (i // FRAME_BYTES + 1) * FRAME_MS / 1000 - time.time()
            if ahead < -0.005:               # this frame went out after it should already have played: a gap
                self.gaps += 1
                self.worst_gap = max(self.worst_gap, -ahead)
                t0 += -ahead                 # carry on from now instead of rushing to catch up
            if ahead > LEAD_S:               # keep ~LEAD_S of voice queued ahead on the far side
                time.sleep(ahead - LEAD_S)
        time.sleep(max(0, t0 + len(pcm) / 2 / LINE_SR - time.time()))
        self.frames.clear()                   # echo of our own voice
        return None, None

    def _fade_out(self, line, start, ms=80):
        """Let the voice trail off over `ms` instead of cutting mid-sound, like a person stopping for the caller."""
        tail = line[start:start + LINE_SR * ms // 1000]
        if not len(tail):
            return
        pcm = (np.clip(tail * np.linspace(1, 0, len(tail)), -1, 1) * 32767).astype("<i2").tobytes()
        for i in range(0, len(pcm), FRAME_BYTES):
            self.send_frame(KIND_AUDIO, pcm[i:i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0"))

    def listen(self, a_cfg, initial=None):
        """Return one customer turn as 16 kHz float32, or None after `no_answer_seconds` of silence.
        `initial` = frames the caller already said while interrupting the agent."""
        det = SpeechDetector(LINE_SR, a_cfg["vad_sensitivity"], a_cfg["energy_factor"])
        det.noise = max(getattr(self, "noise", 0.003), 1e-4)
        end_n = max(1, a_cfg["end_of_speech_ms"] // FRAME_MS)
        min_n = max(1, a_cfg["min_speech_ms"] // FRAME_MS)
        max_n = int(a_cfg["max_turn_seconds"] * 1000 / FRAME_MS)
        deadline = time.time() + a_cfg["no_answer_seconds"]
        pre, turn, run, silence = deque(maxlen=15), list(initial or []), 0, 0
        while True:
            self.check_ringing()
            if not self.frames:
                if self.closed:
                    raise Hangup()
                if not turn and time.time() > deadline:
                    return None
                time.sleep(0.005)
                continue
            f = self.frames.popleft()
            if len(f) * 1000 // LINE_SR not in (10, 20, 30):      # webrtcvad needs 10/20/30 ms
                f = f[:LINE_SR * FRAME_MS // 1000]
            speech = det.is_speech(f)
            if not turn:
                pre.append(f)
                run = run + 1 if speech else max(0, run - 0.5)     # a dip between syllables doesn't start over
                if run >= min_n:
                    turn, silence = list(pre), 0
                    self.heard = True
                continue
            turn.append(f)
            silence = 0 if speech else silence + 1
            if silence >= end_n or len(turn) >= max_n:
                self.noise = det.noise
                return resample(np.concatenate(turn), LINE_SR, 16000)

    def hangup(self):
        try:
            self.send_frame(KIND_HANGUP)
        except (OSError, Hangup):
            pass
        self.close()

    def close(self):
        try:
            self.conn.close()
        except OSError:
            pass


AMI_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ami.json")


def ami_redirect(channel, context, exten, priority=1):
    """Moves a live Asterisk channel (still inside AudioSocket) to context/exten through the local
    manager interface, so a qualified caller goes on to the transfer instead of being hung up.
    Settings in data/ami.json: {"host", "port", "user", "secret"}. True when Asterisk accepted it."""
    try:
        with open(AMI_FILE, encoding="utf-8") as f:
            c = json.load(f)
    except (OSError, ValueError):
        return False
    try:
        with socket.create_connection((c.get("host", "127.0.0.1"), int(c.get("port", 5038))), timeout=4) as s:
            def send(**kv):
                s.sendall(("".join(f"{k}: {v}\r\n" for k, v in kv.items()) + "\r\n").encode())

            def reply():
                buf = b""
                while b"\r\n\r\n" not in buf:
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                return buf.decode(errors="replace")

            s.recv(1024)                                   # "Asterisk Call Manager/x.y"
            send(Action="Login", Username=c["user"], Secret=c["secret"], Events="off")
            if "Success" not in reply():
                return False
            send(Action="Redirect", Channel=channel, Context=context, Exten=exten, Priority=priority)
            ok = "Success" in reply()
            send(Action="Logoff")
            return ok
    except OSError:
        return False


class PhoneServer:
    """TCP server Asterisk connects to. Each call runs the normal call script through `make_call`."""

    def __init__(self, app, host="0.0.0.0", port=7788):
        self.app, self.host, self.port = app, host, port

    def start(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(32)
        threading.Thread(target=self._accept, args=(srv,), daemon=True).start()
        print(f"📞 Phone line (AudioSocket) listening on {self.host}:{self.port}")
        return self

    def _accept(self, srv):
        while True:
            conn, addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self._handle, args=(conn, addr), daemon=True).start()

    def _handled_machine(self, line, call, a_cfg, cfg):
        """Listens to who answered. If it's a machine, leaves the voicemail (when one can be left) and
        returns True, so the call ends; False means carry on with the normal call."""
        asr = getattr(self.app.conv.assessor, "asr", None)

        def hear(frames):
            if asr is None:
                return ""
            try:
                return asr.transcribe(resample(np.concatenate(frames), LINE_SR, 16000), 16000)
            except Exception as e:
                print(f"📞 AMD speech-to-text failed: {e}")
                return ""

        det = SpeechDetector(LINE_SR, a_cfg["vad_sensitivity"], a_cfg["energy_factor"])
        det.noise = max(getattr(line, "noise", 0.003), 1e-4)
        r = amd.detect(line.next_frame, det, hear, cfg, LINE_SR)
        line.noise = det.noise
        line.heard = line.heard or r.spoke
        print(f"📞 🤖 AMD {call.log.call_id}: {r.verdict} ({r.reason}) {r.transcript!r}")
        if r.verdict != amd.MACHINE:
            return False

        # kept as its own role so the reports don't count the machine as a customer who talked
        audio = resample(r.audio, LINE_SR, 16000) if r.audio is not None else None
        call.log.write("machine", r.transcript, audio, 16000, {"amd": r.reason})
        message = "" if r.no_message or not call.voice else amd.voicemail_line(call.script, cfg)
        if not message:
            with call.lock:
                call.reply = call.script.finish([], "answering machine", "neutral")
            return True
        segments = [("voicemail", message)]
        call.voice.render(segments)                   # made now, so it plays the moment the beep ends
        heard = amd.wait_for_beep(line.next_frame, det, (cfg.get("voicemail") or {}), LINE_SR)
        print(f"📞 📼 leaving voicemail {call.log.call_id} (greeting ended: {heard})")
        with call.lock:
            call._agent(call.script.finish(segments, "voicemail left", "neutral"))
        line.play(*call.last_audio)
        return True

    def _handle(self, conn, addr):
        line = LineSocket(conn)
        call = None
        caller_gone = False
        try:
            line.got_uuid.wait(5)
            if line.closed:
                return
            if hasattr(self.app, "note_dialer"):
                self.app.note_dialer(line.uuid, addr[0], "audio")
            meta = self.app.pending.pop(line.uuid, {}) if line.uuid else {}
            call = self.app.new_call(vehicle=meta.get("vehicle"), source="phone",
                                     meta={"uuid": line.uuid, "remote": addr[0], **meta})
            print(f"📞 Call {call.log.call_id} from {meta.get('phone') or addr[0]} (uuid {line.uuid})")
            a_cfg = self.app.cfg["audio"]
            tel = self.app.cfg["telephony"]
            barge_ms = int(tel.get("barge_in_ms", 400)) if tel.get("barge_in", True) else 0
            time.sleep(0.3)                          # let the line settle before greeting
            ring_ms = int(tel.get("ring_hangup_ms") or 0)
            line.ring = amd.RingWatch(ring_ms, LINE_SR) if ring_ms else None
            amd_cfg = tel.get("amd") or {}
            if amd_cfg.get("enabled") and self._handled_machine(line, call, a_cfg, amd_cfg):
                return
            with call.lock:
                call.start()

            def speak(audio, sr):
                """Play a reply. True if the caller cut in with something the script already answered
                (the new reply is in call.last_audio); goodbye lines can't be interrupted."""
                full = len(audio) / sr if audio is not None else 0
                first = True
                while audio is not None and len(audio):
                    heard = None
                    if first:
                        # the caller kept talking while the reply was made: don't start talking over them
                        # (no echo risk yet, so the shorter min_speech_ms is enough to tell)
                        late = line.late_speech(a_cfg, a_cfg["min_speech_ms"])
                        if late is not None and barge_ms and call.can_interrupt():
                            print(f"📞 ✋ caller was still talking {call.log.call_id}: agent listens first")
                            heard, at = late, 0.0
                        elif late is not None:        # a line that must be said (goodbye / transfer):
                            print(f"📞 ⏳ caller still talking {call.log.call_id}: agent waits, then speaks")
                            line.listen(a_cfg, initial=late)          # let them finish first
                    first = False
                    if heard is None:
                        heard, at = line.play(audio, sr, a_cfg, barge_ms if call.can_interrupt() else 0)
                    if heard is None:
                        return False
                    at += full - len(audio) / sr          # position in the whole line, after any resume
                    print(f"📞 ✋ caller interrupted {call.log.call_id} at {at:.1f}s")
                    y = line.listen(a_cfg, initial=heard)
                    with call.lock:
                        answered = call.interrupted(y, at, full)
                    asked = False
                    while answered in ("hold", "ask"):
                        if answered == "ask":            # didn't make sense of it: "sorry, what was that?"
                            asked = True
                            print(f"📞 ❓ asked what was that {call.log.call_id}")
                            if call.ask_audio[0] is not None:
                                line.play(call.ask_audio[0], call.ask_audio[1])
                            y = line.listen(a_cfg)
                        else:                            # "hold on": stay quiet until the caller is back
                            print(f"📞 ⏸ caller asked to hold {call.log.call_id}")
                            y = line.listen({**a_cfg, "no_answer_seconds": HOLD_WAIT_S})
                        if y is None:
                            break                        # nothing more said: carry on where it left off
                        with call.lock:
                            answered = call.interrupted(y, at, full, asked=asked)
                    if answered is True:
                        return True
                    audio = resume_point(audio, sr, at - (full - len(audio) / sr))  # "uh-huh" / noise: go on
                return False

            answered = speak(*call.last_audio)
            limit = float(tel.get("max_call_seconds") or 0)    # the bot's part of the call; 0 = no limit
            while not call.script.ended or answered:
                if limit and time.time() - call.started >= limit and not call.script.ended:
                    print(f"📞 ⏱ {call.log.call_id} reached {limit:.0f}s, ending")
                    with call.lock:
                        mood = (call.history[-1].get("state") if call.history else "") or "neutral"
                        call._agent(call.script.finish(
                            [("time_limit", "I'm sorry, I have to let you go now. We'll reach out another time. Goodbye!")],
                            "time limit", mood))
                    speak(*call.last_audio)
                    break
                if not answered:
                    y = line.listen(a_cfg)
                    if y is None and not line.heard and not call.history:
                        # not a sound from the other side since the call started: nobody is on the line
                        # (dead air, a muted answering machine...). Hang up without talking to the silence.
                        print(f"📞 🔇 nobody on the line {call.log.call_id}: hanging up")
                        with call.lock:
                            call.reply = call.script.finish([], "no one on line", "neutral")
                        break
                    with call.lock:
                        call.turn(y=y if y is not None else np.zeros(0, np.float32))
                    if any(h.get("transcript") for h in call.history):
                        line.ring = None         # words were heard: someone has picked up, stop checking
                answered = speak(*call.last_audio)
        except Ringing:
            print(f"📞 🔔 still ringing {call.log.call_id}: hanging up")
            with call.lock:
                if not call.script.ended:
                    call.reply = call.script.finish([], "ringing", "neutral")
        except Hangup:
            caller_gone = True
            print(f"📞 Caller hung up ({call.log.call_id if call else line.uuid})")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"📞 Call error: {e}")
        finally:
            if line.gaps:
                print(f"📞 〰 voice gaps {call.log.call_id if call else line.uuid}: {line.gaps}, "
                      f"worst {line.worst_gap * 1000:.0f} ms")
            if call:
                with call.lock:
                    call.finish()
            moved = False
            if call and not caller_gone and call.meta.get("chan"):
                try:
                    r = self.app.phone_result(line.uuid)
                    if r.get("action") == "transfer":
                        how = ra_ingroup_transfer(self.app, call.meta, self.app.cfg["telephony"]["transfer"])
                        if how:
                            moved = True
                            # the dialer drops our leg itself; closing first would let the dialplan's own
                            # transfer fallback run too, so wait for it (silence keeps the line alive meanwhile)
                            end = time.time() + 10
                            while not line.closed and time.time() < end:
                                try:
                                    line.send_frame(KIND_AUDIO, b"\0" * FRAME_BYTES)
                                except Hangup:
                                    break
                                time.sleep(FRAME_MS / 1000)
                            print(f"📞 ⇄ transfer {call.log.call_id}: dialer moved it to {how}, bot is free"
                                  f"{'' if line.closed else ' (our leg still up after 10 s)'}")
                        else:
                            moved = ami_redirect(call.meta["chan"], "ai-transfer", "s")
                            print(f"📞 ⇄ transfer {call.log.call_id}: "
                                  f"{'sent to closers' if moved else 'redirect failed, dialplan fallback'}")
                except Exception as e:
                    print(f"📞 transfer error: {e}")
            if moved:
                line.close()           # the call already left AudioSocket; a hangup frame would not matter
            else:
                line.hangup()
