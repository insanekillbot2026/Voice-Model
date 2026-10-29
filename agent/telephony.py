"""Live phone calls from VICIdial / Asterisk through AudioSocket.

Asterisk's AudioSocket() dialplan app opens a TCP connection to this server for each call and
streams the caller's audio (8 kHz, 16-bit mono, 20 ms frames). We stream the agent's voice back the
same way, and send a hangup frame when the script ends the call.

Frame format: 1 byte type, 2 bytes big-endian length, payload.
    0x00 hangup   0x01 call UUID (16 bytes)   0x10 audio (signed linear 8 kHz)   0xff error
"""
import socket
import struct
import threading
import time
import uuid as uuidlib
from collections import deque

import numpy as np

from .audio_io import SpeechDetector, resample

KIND_HANGUP, KIND_UUID, KIND_AUDIO, KIND_ERROR = 0x00, 0x01, 0x10, 0xFF
LINE_SR = 8000
FRAME_MS = 20
FRAME_BYTES = LINE_SR * FRAME_MS // 1000 * 2       # 320 bytes = 20 ms of 8 kHz 16-bit audio


class Hangup(Exception):
    pass


class LineSocket:
    """One AudioSocket connection: a reader thread queues caller audio, writes are paced in real time."""

    def __init__(self, conn):
        self.conn = conn
        self.uuid = None
        self.frames = deque()                 # float32 frames at 8 kHz
        self.closed = False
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
                    self.frames.append(np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0)
                elif kind in (KIND_HANGUP, KIND_ERROR):
                    break
        except (Hangup, OSError):
            pass
        self.closed = True
        self.got_uuid.set()

    def send_frame(self, kind, payload=b""):
        with self.wlock:
            self.conn.sendall(struct.pack(">BH", kind, len(payload)) + payload)

    def play(self, audio, sr):
        """Send the agent's voice at real-time speed; caller audio heard meanwhile is dropped (no barge-in)."""
        pcm = (np.clip(resample(np.asarray(audio, np.float32), sr, LINE_SR), -1, 1) * 32767).astype("<i2").tobytes()
        t0 = time.time()
        for i in range(0, len(pcm), FRAME_BYTES):
            if self.closed:
                raise Hangup()
            chunk = pcm[i:i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0")
            self.send_frame(KIND_AUDIO, chunk)
            ahead = t0 + (i // FRAME_BYTES + 1) * FRAME_MS / 1000 - time.time()
            if ahead > 0.06:                 # keep ~60 ms buffered on Asterisk's side
                time.sleep(ahead - 0.06)
        time.sleep(max(0, t0 + len(pcm) / 2 / LINE_SR - time.time()))
        self.frames.clear()                   # echo of our own voice

    def listen(self, a_cfg):
        """Return one customer turn as 16 kHz float32, or None after `no_answer_seconds` of silence."""
        det = SpeechDetector(LINE_SR, a_cfg["vad_sensitivity"], a_cfg["energy_factor"])
        det.noise = max(getattr(self, "noise", 0.003), 1e-4)
        end_n = max(1, a_cfg["end_of_speech_ms"] // FRAME_MS)
        min_n = max(1, a_cfg["min_speech_ms"] // FRAME_MS)
        max_n = int(a_cfg["max_turn_seconds"] * 1000 / FRAME_MS)
        deadline = time.time() + a_cfg["no_answer_seconds"]
        pre, turn, run, silence = deque(maxlen=15), [], 0, 0
        while True:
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
                run = run + 1 if speech else 0
                if run >= min_n:
                    turn, silence = list(pre), 0
                continue
            turn.append(f)
            silence = 0 if speech else silence + 1
            if silence >= end_n or len(turn) >= max_n:
                self.noise = det.noise
                return resample(np.concatenate(turn), LINE_SR, 16000)

    def hangup(self):
        try:
            self.send_frame(KIND_HANGUP)
        except OSError:
            pass
        try:
            self.conn.close()
        except OSError:
            pass


class PhoneServer:
    """TCP server Asterisk connects to. Each call runs the normal call script through `make_call`."""

    def __init__(self, app, host="0.0.0.0", port=9092):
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

    def _handle(self, conn, addr):
        line = LineSocket(conn)
        call = None
        try:
            line.got_uuid.wait(5)
            if line.closed:
                return
            meta = self.app.pending.pop(line.uuid, {}) if line.uuid else {}
            call = self.app.new_call(vehicle=meta.get("vehicle"), source="phone",
                                     meta={"uuid": line.uuid, "remote": addr[0], **meta})
            print(f"📞 Call {call.log.call_id} from {meta.get('phone') or addr[0]} (uuid {line.uuid})")
            a_cfg = self.app.cfg["audio"]
            time.sleep(0.3)                          # let the line settle before greeting
            with call.lock:
                call.start()
            line.play(*call.last_audio)
            while not call.script.ended:
                y = line.listen(a_cfg)
                with call.lock:
                    call.turn(y=y if y is not None else np.zeros(0, np.float32))
                if call.last_audio[0] is not None:
                    line.play(*call.last_audio)
        except Hangup:
            print(f"📞 Caller hung up ({call.log.call_id if call else line.uuid})")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"📞 Call error: {e}")
        finally:
            if call:
                with call.lock:
                    call.finish()
            line.hangup()
