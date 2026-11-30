"""Runs a call: greet → listen → assess → reply → speak, until the call ends."""
import datetime
import json
import os
import re
import time

import numpy as np

from .config import load_script
from .flow import FlowScript
from .script import CallScript

MOOD_ICON = {"neutral": "😐", "satisfied": "🙂", "frustrated": "😠", "anxious": "😟", "confused": "🤔"}


class CallLog:
    """One folder per call: transcript.txt, transcript.jsonl and (optionally) every turn's audio."""

    def __init__(self, logs_dir, save_audio=True):
        base = datetime.datetime.now().strftime("call_%Y%m%d_%H%M%S")
        os.makedirs(logs_dir, exist_ok=True)
        for i in range(1, 1000):          # calls starting in the same second get _2, _3 ... (own folder each)
            self.call_id = base if i == 1 else f"{base}_{i}"
            self.dir = os.path.join(logs_dir, self.call_id)
            try:
                os.makedirs(self.dir)
                break
            except FileExistsError:
                continue
        self.save_audio = save_audio
        self.n = 0
        self.txt = open(os.path.join(self.dir, "transcript.txt"), "w", encoding="utf-8")
        self.jsonl = open(os.path.join(self.dir, "transcript.jsonl"), "w", encoding="utf-8")

    def write(self, role, text, audio=None, sr=16000, info=None):
        self.n += 1
        rec = {"turn": self.n, "time": datetime.datetime.now().isoformat(timespec="seconds"),
               "role": role, "text": text, **(info or {})}
        if audio is not None and self.save_audio and len(audio):
            import soundfile as sf
            name = f"{self.n:02d}_{role}.wav"
            sf.write(os.path.join(self.dir, name), np.asarray(audio, dtype=np.float32), sr)
            rec["audio"] = name
        mood = f" [{info['state']} {info.get('confidence', 0):.0%}]" if info and "state" in info else ""
        self.txt.write(f"{role.upper()}{mood}: {text}\n")
        self.jsonl.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self.txt.flush(); self.jsonl.flush()

    def close(self, summary):
        self.txt.write(f"\n--- {summary}\n")
        self.txt.close(); self.jsonl.close()


def print_agent(text, ms=None):
    t = f"  ({ms:.0f} ms)" if ms is not None else ""
    print(f"\n🤖 AGENT{t}: {text}")


def print_customer(a):
    s = a.get("state", "neutral")
    print(f"\n🗣  CUSTOMER {MOOD_ICON.get(s, '•')} {s} {a.get('confidence', 0):.0%}: {a.get('transcript') or '(silence)'}")


class Conversation:
    def __init__(self, cfg, assessor=None, voice=None, mic=None, speaker=None, vehicle=None):
        self.cfg = cfg
        self.assessor = assessor
        self.voice = voice
        self.mic = mic
        self.speaker = speaker
        self.script_data = load_script(cfg["call"]["script"])
        self.vehicle = vehicle or cfg["call"]["vehicle"]

    def new_script(self, call_id=""):
        c, l = self.cfg["call"], self.cfg["logs"]
        cls = FlowScript if "nodes" in self.script_data else CallScript    # graph made on the /flow page
        return cls(self.script_data, company=c["company_name"], agent=c["agent_name"],
                          vehicle=self.vehicle, leads_file=l["leads_file"], dnc_file=l["dnc_file"],
                          call_id=call_id)

    def prepare_voice(self, vehicle=None):
        """Make the script's lines ahead of time. With `vehicle` (a lead about to be called), only the lines
        that mention that lead's car, since the rest are already made for the default vehicle."""
        if not self.voice:
            return None
        lines = self.new_script().all_fixed_lines()
        if vehicle and vehicle != self.vehicle:
            s = self.new_script()
            s.vehicle = vehicle
            default = set(lines)
            lines = [ln for ln in s.all_fixed_lines() if ln not in default]
            if not lines:
                return None
        return self.voice.prewarm(lines, background=True)

    # ---------------- shared turn logic ----------------
    def _apply_call_rules(self, a, history):
        """Rules that look at the whole call, not just this turn."""
        fr = [h.get("state_scores", {}).get("frustrated", 0) for h in history] + \
             [a.get("state_scores", {}).get("frustrated", 0)]
        if len(fr) >= 3 and fr[-1] > fr[-2] > fr[-3] and fr[-1] > 0.35:
            a["escalate_to_human"] = True
            a["escalation_reason"] = "frustration rising over the call"
        return a

    def _speak(self, reply, log, play=True, listen_for_barge_in=False):
        t0 = time.time()
        audio, sr = self.voice.render(reply.segments) if self.voice else (None, None)
        print_agent(reply.text, (time.time() - t0) * 1000 if self.voice else None)
        log.write("agent", reply.text, audio, sr or 16000, {"stage": reply.stage, "outcome": reply.outcome})
        if play and self.speaker is not None and audio is not None:
            return self.speaker.play(audio, sr, mic=self.mic, barge_in=listen_for_barge_in)
        return None

    def _summary(self, script, history, outcome):
        moods = " → ".join(h.get("state", "?") for h in history) or "-"
        details = ", ".join(f"{k}: {v}" for k, v in script.data.items()) or "-"
        return f"Call {script.call_id} | turns: {len(history)} | mood: {moods} | outcome: {outcome} | {details}"

    def _finish(self, script, history, log, last_reply):
        outcome = (last_reply.outcome if last_reply and last_reply.outcome else
                   "ended" if script.ended else "hung up / stopped")
        summary = self._summary(script, history, outcome)
        log.close(summary)
        print(f"\n📋 {summary}\n📁 Saved to {log.dir}")
        return summary

    # ---------------- live microphone call ----------------
    def run_live(self):
        if self.mic is None or self.assessor is None:
            raise RuntimeError("run_live needs a microphone and an assessor")
        mic, assessor = self.mic, self.assessor
        a_cfg = self.cfg["audio"]
        log = CallLog(self.cfg["logs"]["dir"], self.cfg["logs"]["save_audio"])
        script = self.new_script(log.call_id)
        history, reply = [], None
        print(f"\n📞 Call started ({log.call_id}). Speak into the microphone. Ctrl+C to hang up.")
        try:
            heard = self._speak(script.greeting(), log, listen_for_barge_in=a_cfg["barge_in"])
            while not script.ended:
                print("\n🎧 listening...", end="", flush=True)
                y = mic.listen(timeout=a_cfg["no_answer_seconds"], initial=heard,
                                    on_speech_start=lambda: print(" 🔴 customer speaking...", end="", flush=True))
                heard = None
                if y is None:
                    a = {"transcript": "", "state": "neutral", "confidence": 0.0, "state_scores": {}}
                else:
                    print(" ⏳ thinking...", end="", flush=True)
                    a = assessor.assess(y)
                a = self._apply_call_rules(a, history)
                history.append(a)
                print_customer(a)
                log.write("customer", a.get("transcript", ""), y, 16000,
                          {k: a.get(k) for k in ("state", "confidence", "state_scores", "urgency",
                                                 "escalate_to_human", "latency_s")})
                reply = script.respond(a)
                heard = self._speak(reply, log, listen_for_barge_in=a_cfg["barge_in"] and not reply.end)
                if heard:
                    print("\n✋ customer interrupted", end="")
        except KeyboardInterrupt:
            print("\n\n☎️  Hung up.")
        return self._finish(script, history, log, reply)

    # ---------------- test with recorded customer turns ----------------
    def run_files(self, paths, play=False):
        from .tts import load_audio
        if self.assessor is None:
            raise RuntimeError("run_files needs an assessor")
        assessor = self.assessor
        log = CallLog(self.cfg["logs"]["dir"], self.cfg["logs"]["save_audio"])
        script = self.new_script(log.call_id)
        history, reply = [], None
        print(f"\n📞 Simulated call with {len(paths)} customer recordings ({log.call_id})")
        self._speak(script.greeting(), log, play=play)
        for p in paths:
            if script.ended:
                break
            y = load_audio(p, 16000)
            a = self._apply_call_rules(assessor.assess(y), history)
            history.append(a)
            print(f"\n   ({os.path.basename(p)})", end="")
            print_customer(a)
            log.write("customer", a["transcript"], y, 16000,
                      {k: a.get(k) for k in ("state", "confidence", "state_scores", "latency_s")})
            reply = script.respond(a)
            self._speak(reply, log, play=play)
        return self._finish(script, history, log, reply)

    # ---------------- type the customer's words (no microphone, no models needed) ----------------
    def run_text(self, play=False):
        log = CallLog(self.cfg["logs"]["dir"], save_audio=False)
        script = self.new_script(log.call_id)
        history, reply = [], None
        print("\n⌨️  Text mode: type what the customer says. Start a line with a mood to test it, e.g.\n"
              "   [frustrated] I told you I'm not interested     [confused] what do you mean?\n"
              "   Empty line = silence.  Ctrl+C or 'quit' to stop.")
        self._speak(script.greeting(), log, play=play)
        try:
            while not script.ended:
                line = input("\n🗣  CUSTOMER: ").strip()
                if line.lower() in ("quit", "exit"):
                    break
                m = re.match(r"\[(\w+)\]\s*(.*)", line)
                state, text = (m.group(1).lower(), m.group(2)) if m else ("neutral", line)
                a = {"transcript": text, "state": state, "confidence": 0.8 if m else 0.5,
                     "state_scores": {state: 0.8 if m else 0.5}}
                a = self._apply_call_rules(a, history)
                history.append(a)
                log.write("customer", text, info={"state": state, "confidence": a["confidence"]})
                reply = script.respond(a)
                self._speak(reply, log, play=play)
        except (KeyboardInterrupt, EOFError):
            print("\n☎️  Stopped.")
        return self._finish(script, history, log, reply)
