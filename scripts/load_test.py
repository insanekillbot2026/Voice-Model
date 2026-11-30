"""Load test: N phone calls at once against the AudioSocket port, with real customer audio.

Each fake call connects like Asterisk does, waits for the greeting, then plays customer turns taken
from recorded calls in logs/ (call_*/NN_customer.wav). For every turn it measures the reply delay:
from the moment the customer stops talking to the first word of the bot's answer.

Run it against a test copy of the agent (its own port and logs folder), never during live calling,
because the fake calls use the same CPU as real ones and are saved to the reports like real calls.

    python scripts/load_test.py --port 7788 --calls 10 --turns 3
    python scripts/load_test.py --port 7788 --ramp 5,10,20,30      # steps, one after another

Good result: reply delay p95 under ~1.5 s at the number of bots you plan to run.
"""
import argparse
import glob
import os
import random
import socket
import statistics
import struct
import sys
import threading
import time
import uuid
import wave

import numpy as np

SR, FRAME = 8000, 160                      # 20 ms of 8 kHz mono
KIND_HANGUP, KIND_UUID, KIND_AUDIO = 0x00, 0x01, 0x10
SILENCE = np.zeros(FRAME, dtype="<i2").tobytes()


def load_turns(logs_dir, limit=400):
    """Customer turns from recorded calls, as 8 kHz int16 bytes (1-8 s long)."""
    out = []
    files = glob.glob(os.path.join(logs_dir, "call_*", "*_customer.wav"))
    random.shuffle(files)
    for p in files:
        try:
            with wave.open(p) as w:
                sr, n = w.getframerate(), w.getnframes()
                a = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32)
                if w.getnchannels() > 1:
                    a = a.reshape(-1, w.getnchannels()).mean(axis=1)
        except Exception:
            continue
        if not 1.0 <= n / sr <= 8.0:
            continue
        if sr != SR:                                       # simple resample to the phone rate
            x = np.linspace(0, len(a) - 1, int(len(a) * SR / sr))
            a = np.interp(x, np.arange(len(a)), a)
        out.append(np.clip(a, -32768, 32767).astype("<i2").tobytes())
        if len(out) >= limit:
            break
    return out


class FakeCall:
    def __init__(self, host, port, turns, n_turns, results):
        self.host, self.port, self.turns, self.n_turns, self.results = host, port, turns, n_turns, results
        self.last_bot = 0.0                 # when the bot last sent audio that wasn't silence
        self.first_bot_after = None
        self.closed = False
        self.lock = threading.Lock()

    def _reader(self, s):
        buf = b""
        try:
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                buf += chunk
                while len(buf) >= 3:
                    kind, ln = struct.unpack(">BH", buf[:3])
                    if len(buf) < 3 + ln:
                        break
                    payload, buf = buf[3:3 + ln], buf[3 + ln:]
                    if kind == KIND_HANGUP:
                        raise EOFError
                    if kind == KIND_AUDIO and ln and np.abs(np.frombuffer(payload, "<i2")).max() > 300:
                        now = time.time()
                        with self.lock:
                            self.last_bot = now
                            if self.first_bot_after is not None and self.first_bot_after < 0:
                                self.first_bot_after = now
        except (OSError, EOFError):
            pass
        self.closed = True

    def _send(self, s, kind, payload=b""):
        s.sendall(struct.pack(">BH", kind, len(payload)) + payload)

    def _stream(self, s, pcm, seconds_silence=0.0):
        """Real-time pacing, like a phone line."""
        frames = [pcm[i:i + FRAME * 2] for i in range(0, len(pcm), FRAME * 2)]
        frames += [SILENCE] * int(seconds_silence * 50)
        t = time.time()
        for i, f in enumerate(frames):
            if self.closed:
                return
            if len(f) < FRAME * 2:
                f = f + b"\0" * (FRAME * 2 - len(f))
            self._send(s, KIND_AUDIO, f)
            delay = t + (i + 1) * 0.02 - time.time()
            if delay > 0:
                time.sleep(delay)

    def _wait_bot_quiet(self, s, quiet_s=1.5, max_s=40):
        """Keep sending silence until the bot has stopped talking for `quiet_s`."""
        end = time.time() + max_s
        while time.time() < end and not self.closed:
            self._stream(s, b"", 0.1)
            with self.lock:
                if self.last_bot and time.time() - self.last_bot > quiet_s:
                    return True
        return False

    def run(self):
        try:
            s = socket.create_connection((self.host, self.port), timeout=10)
        except OSError as e:
            self.results.append({"error": f"connect: {e}"})
            return
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(None)
        threading.Thread(target=self._reader, args=(s,), daemon=True).start()
        try:
            self._send(s, KIND_UUID, uuid.uuid4().bytes)
            # answer like a person: a short "hello?", then let the whole greeting play
            # (1.5 s of bot silence = it finished; the pauses between its sentences are shorter)
            self._stream(s, min(self.turns, key=len), 0.2)
            with self.lock:
                self.last_bot = 0.0
            end = time.time() + 15
            while not self.last_bot and time.time() < end and not self.closed:
                self._stream(s, b"", 0.1)          # wait for the greeting to start
            self._wait_bot_quiet(s)
            for _ in range(self.n_turns):
                if self.closed:
                    break
                with self.lock:
                    self.first_bot_after = None
                self._stream(s, random.choice(self.turns))
                spoke_end = time.time()
                with self.lock:
                    self.first_bot_after = -1.0
                # silence while waiting for the answer (the bot needs ~0.6 s of quiet to know we're done)
                deadline = spoke_end + 15
                while time.time() < deadline and not self.closed:
                    self._stream(s, b"", 0.1)
                    with self.lock:
                        got = self.first_bot_after
                    if got and got > 0:
                        self.results.append({"delay": got - spoke_end})
                        break
                else:
                    self.results.append({"timeout": True} if not self.closed else {"hung_up": True})
                    break
                self._wait_bot_quiet(s)
        except OSError as e:
            self.results.append({"error": str(e)})
        finally:
            try:
                self._send(s, KIND_HANGUP)
                s.close()
            except OSError:
                pass


def step(host, port, turns, n_calls, n_turns):
    results = []
    calls = [FakeCall(host, port, turns, n_turns, results) for _ in range(n_calls)]
    threads = [threading.Thread(target=c.run, daemon=True) for c in calls]
    t0 = time.time()
    for th in threads:
        th.start()
        time.sleep(0.15)                   # calls arrive spread out a little, like a dialer
    for th in threads:
        th.join(timeout=180)
    d = sorted(r["delay"] for r in results if "delay" in r)
    bad = sum(1 for r in results if "delay" not in r)
    q = lambda p: d[min(len(d) - 1, int(p * len(d)))] if d else float("nan")
    ok = d and q(.95) < 1.5 and bad == 0
    print(f"{n_calls:>4} calls | turns {len(d):>4} | reply delay p50 {q(.5):5.2f}s  p95 {q(.95):5.2f}s  "
          f"max {d[-1] if d else float('nan'):5.2f}s | failed {bad:>3} | {time.time() - t0:5.0f}s  "
          f"{'OK' if ok else 'TOO SLOW' if d else 'NO ANSWERS'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7788)
    ap.add_argument("--calls", type=int, default=10)
    ap.add_argument("--ramp", default="", help="e.g. 5,10,20,30: run each step in turn, stop at the first failure")
    ap.add_argument("--turns", type=int, default=3, help="customer turns per call")
    ap.add_argument("--logs", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs"))
    a = ap.parse_args()
    turns = load_turns(a.logs)
    if not turns:
        sys.exit(f"no customer recordings found in {a.logs}")
    print(f"{len(turns)} customer recordings loaded; target {a.host}:{a.port}")
    steps = [int(x) for x in a.ramp.split(",") if x.strip()] or [a.calls]
    for n in steps:
        if not step(a.host, a.port, turns, n, a.turns) and len(steps) > 1:
            print(f"stopped: {n} calls at once is past this server's limit")
            break
        time.sleep(3)


if __name__ == "__main__":
    main()
