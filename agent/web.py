"""Local web app: a dashboard of past calls and a page to talk to the agent from the browser.

    python main.py --mode web          # then open http://localhost:8000

Uses only the standard library HTTP server. The browser records the microphone, detects when the
customer stops talking, and sends 16 kHz float32 audio for each turn; the agent's reply comes back
as text, mood analysis and a WAV to play.
"""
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

from .config import PROJECT_DIR, load_script
from .conversation import CallLog, Conversation
from .flow import CONDITIONS, NODE_TYPES, validate

SCRIPTS_DIR = os.path.join(PROJECT_DIR, "scripts")
FLOW_NAME = re.compile(r"^[\w-]{1,60}$")
LINE_KEY = re.compile(r"^[\w-]{1,80}$")
WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
CALL_ID_RE = re.compile(r"^call_\d{8}_\d{6}$")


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
    return {"call_id": call_id, "turns": turns, "summary": summary,
            "outcome": m.group(1).strip() if m else ("in progress" if not summary else ""),
            "customer_turns": sum(t.get("role") == "customer" for t in turns),
            "moods": moods, "last_mood": moods[-1] if moods else ""}


def wav_bytes(audio, sr):
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, dtype=np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class WebCall:
    """One browser call: the same script, rules and logs as a live microphone call."""

    def __init__(self, conv, vehicle, source="browser", meta=None):
        self.conv = conv
        self.log = CallLog(conv.cfg["logs"]["dir"], conv.cfg["logs"]["save_audio"])
        self.script = conv.new_script(self.log.call_id)
        self.script.vehicle = vehicle or conv.cfg["call"]["vehicle"]    # per call, safe with parallel calls
        self.history, self.reply, self.done = [], None, False
        self.audio = {}           # n -> wav bytes of the agent's replies (browser calls)
        self.last_audio = (None, None)
        self.lock = threading.Lock()
        self.mood_memo = {}       # the voice model's result for this call, scored in the background
        self.vehicle = self.script.vehicle
        self.source, self.meta, self.started = source, meta or {}, time.time()
        with open(os.path.join(self.log.dir, "call.json"), "w", encoding="utf-8") as f:
            json.dump({"source": source, "vehicle": self.vehicle, **self.meta}, f)

    def _agent(self, reply):
        t0 = time.time()
        audio, sr = self.conv.voice.render(reply.segments) if self.conv.voice else (None, None)
        self.log.write("agent", reply.text, audio, sr or 16000, {"stage": reply.stage, "outcome": reply.outcome})
        self.last_audio = (audio, sr)
        n = None
        if audio is not None and len(audio) and self.source == "browser":
            n = self.log.n
            self.audio[n] = wav_bytes(audio, sr)
        self.reply = reply
        return {"text": reply.text, "stage": reply.stage, "outcome": reply.outcome, "end": reply.end,
                "audio": f"/api/call/{self.log.call_id}/audio/{n}" if n else None,
                "tts_ms": round((time.time() - t0) * 1000)}

    def start(self):
        return self._agent(self.script.greeting())

    def turn(self, y=None, text=None, state=None):
        if self.script.ended:
            raise ValueError("call already ended")
        if y is not None:
            if len(y) < 1600:            # under 0.1 s: treat as silence
                y = None
            a = self.conv.assessor.assess(y, self.mood_memo) if y is not None else \
                {"transcript": "", "state": "neutral", "confidence": 0.0, "state_scores": {}}
        else:
            state = (state or "neutral").lower()
            a = {"transcript": text or "", "state": state, "confidence": 0.8,
                 "state_scores": {state: 0.8}}
        a = self.conv._apply_call_rules(a, self.history)
        self.history.append(a)
        self.log.write("customer", a.get("transcript", ""), y, 16000,
                       {k: a.get(k) for k in ("state", "confidence", "state_scores", "urgency",
                                              "escalate_to_human", "latency_s")})
        agent = self._agent(self.script.respond(a))
        if self.script.ended:
            self.finish()
        return {"customer": {k: a.get(k) for k in ("transcript", "state", "confidence", "state_scores",
                                                   "urgency", "escalate_to_human", "latency_s", "acoustics")},
                "agent": agent, "stage": self.script.stage, "data": self.script.data,
                "ended": self.script.ended, "summary": self.summary if self.done else None}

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
        self.status = {"models": "loading", "error": None}
        self.conv = Conversation(cfg)
        self.conv.voice = build_voice(cfg)
        self._set_rec_folder()
        self.conv.prepare_voice()
        self._build_assessor = build_assessor
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            self.conv.assessor = self._build_assessor(self.cfg)
            self.status = {"models": "ready", "error": None,
                           "moods": list(self.conv.assessor.emotion.labels)}
        except Exception as e:      # the page still works in typed mode
            self.status = {"models": "failed", "error": str(e)}
            print(f"[web] models failed to load: {e}")

    def new_call(self, vehicle=None, source="browser", meta=None):
        call = WebCall(self.conv, vehicle, source, meta)
        self.calls[call.log.call_id] = call
        return call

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

    def _set_rec_folder(self):
        """Flows keep their recordings in recordings/<flow name>/; the old fixed script uses recordings/."""
        if self.conv.voice is not None:
            script = self.cfg["call"]["script"]
            self.conv.voice.recorded_sub = (os.path.splitext(os.path.basename(script))[0]
                                            if script.endswith(".json") else "")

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
        cur = {"voice": self.cfg["tts"]["voice"], "rate": self.cfg["tts"]["rate"], "engine": self.cfg["tts"]["engine"]}
        try:
            import asyncio
            import edge_tts
            vs = asyncio.run(edge_tts.list_voices())
            vs = [{"name": v["ShortName"], "gender": v.get("Gender", ""), "locale": v.get("Locale", "")}
                  for v in vs if v.get("Locale", "").startswith("en-")]
        except Exception:                     # offline: a few well-known voices
            vs = [{"name": n, "gender": g, "locale": n[:5]} for n, g in (
                ("en-US-GuyNeural", "Male"), ("en-US-JennyNeural", "Female"), ("en-US-AriaNeural", "Female"),
                ("en-US-ChristopherNeural", "Male"), ("en-US-EricNeural", "Male"), ("en-US-MichelleNeural", "Female"),
                ("en-GB-RyanNeural", "Male"), ("en-GB-SoniaNeural", "Female"), ("en-AU-WilliamNeural", "Male"))]
        return {**cur, "voices": sorted(vs, key=lambda v: (v["locale"] != "en-US", v["locale"], v["name"]))}

    def preview_voice(self, voice, rate, text):
        from .tts import Voice
        tc = self.cfg["tts"]
        v = Voice("edge", voice, rate, None, tc["cache_dir"])
        return wav_bytes(v.sentence(None, text[:300]), 24000)

    def set_voice(self, voice, rate):
        if not re.match(r"^[a-z]{2}-[A-Z]{2}-\w+$", voice or "") or not re.match(r"^[+-]\d{1,3}%$", rate or ""):
            raise ValueError("bad voice or speed")
        self.cfg["tts"]["voice"], self.cfg["tts"]["rate"] = voice, rate
        if self.conv.voice:
            self.conv.voice.voice, self.conv.voice.rate = voice, rate
            self.conv.prepare_voice()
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
                 "stage": c.script.stage, "turns": len(c.history),
                 "mood": c.history[-1].get("state") if c.history else "",
                 "seconds": round(time.time() - c.started)}
                for c in self.calls.values() if not c.done]

    # ---- data for the dashboard ----
    def list_calls(self):
        d = self.cfg["logs"]["dir"]
        if not os.path.isdir(d):
            return []
        ids = sorted((n for n in os.listdir(d) if CALL_ID_RE.match(n)), reverse=True)
        out = []
        for cid in ids:
            c = read_call(d, cid)
            c.pop("turns")
            out.append(c)
        return out

    def stats(self):
        calls = self.list_calls()
        leads = read_csv(self.cfg["logs"]["leads_file"])
        dnc = read_csv(self.cfg["logs"]["dnc_file"])
        outcomes, moods = {}, {}
        for c in calls:
            outcomes[c["outcome"] or "unknown"] = outcomes.get(c["outcome"] or "unknown", 0) + 1
            for m in c["moods"]:
                moods[m] = moods.get(m, 0) + 1
        return {"calls": len(calls), "leads": len(leads), "dnc": len(dnc),
                "turns": sum(c["customer_turns"] for c in calls),
                "outcomes": outcomes, "moods": moods, "status": self.status, "live": self.live_calls(),
                "phone": {"enabled": bool(self.cfg["telephony"]["enabled"]), "port": self.cfg["telephony"]["port"],
                          "transfer": self.cfg["telephony"]["transfer"]},
                "config": {"company": self.cfg["call"]["company_name"], "agent": self.cfg["call"]["agent_name"],
                           "vehicle": self.cfg["call"]["vehicle"], "asr": self.cfg["asr"]["model"],
                           "tts": f"{self.cfg['tts']['engine']} / {self.cfg['tts']['voice']}"}}


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, default=str).encode("utf-8")
            elif isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path, ctype):
            if not os.path.isfile(path):
                return self._send(404, {"error": "not found"})
            with open(path, "rb") as f:
                self._send(200, f.read(), ctype)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else b""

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
                if uuid:
                    app.pending[uuid] = {k: q[k] for k in ("phone", "lead_id", "vehicle", "campaign", "name")
                                         if q.get(k)}
                return self._send(200, "OK", "text/plain")
            r = app.phone_result(uuid)
            if path == "/api/phone/result_full":     # action,did,caller_id_name for the dialplan's CUT()
                return self._send(200, f"{r['action']},{r.get('did', '')},{r.get('caller_id_name', '')}",
                                  "text/plain")
            return self._send(200, r["action"], "text/plain")

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            logs = app.cfg["logs"]["dir"]
            if path in ("/", "/dashboard"):
                return self._file(os.path.join(WEB_DIR, "dashboard.html"), "text/html; charset=utf-8")
            if path == "/talk":
                return self._file(os.path.join(WEB_DIR, "talk.html"), "text/html; charset=utf-8")
            if path == "/flow":
                return self._file(os.path.join(WEB_DIR, "flow.html"), "text/html; charset=utf-8")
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
            if path == "/api/stats":
                return self._send(200, app.stats())
            if path == "/api/calls":
                return self._send(200, app.list_calls())
            if path == "/api/leads":
                return self._send(200, read_csv(app.cfg["logs"]["leads_file"]))
            if path == "/api/dnc":
                return self._send(200, read_csv(app.cfg["logs"]["dnc_file"]))
            m = re.match(r"^/api/calls/(call_\d{8}_\d{6})$", path)
            if m and os.path.isdir(os.path.join(logs, m.group(1))):
                return self._send(200, read_call(logs, m.group(1)))
            m = re.match(r"^/api/calls/(call_\d{8}_\d{6})/([\w.-]+\.wav)$", path)
            if m:
                return self._file(os.path.join(logs, m.group(1), m.group(2)), "audio/wav")
            m = re.match(r"^/api/call/([\w-]+)/audio/(\d+)$", path)
            if m and m.group(1) in app.calls and int(m.group(2)) in app.calls[m.group(1)].audio:
                return self._send(200, app.calls[m.group(1)].audio[int(m.group(2))], "audio/wav")
            self._send(404, {"error": "not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                if path == "/api/call/start":
                    body = self._json()
                    vehicle = (body.get("vehicle") or "").strip() or app.cfg["call"]["vehicle"]
                    call = app.new_call(vehicle)
                    with call.lock:
                        greeting = call.start()
                    return self._send(200, {"call_id": call.log.call_id, "agent": greeting,
                                            "stage": call.script.stage, "models": app.status})
                if path == "/api/voice":
                    body = self._json()
                    return self._send(200, app.set_voice(body.get("voice"), body.get("rate", "+0%")))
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
                m = re.match(r"^/api/call/([\w-]+)/(turn|text|end)$", path)
                if not m or m.group(1) not in app.calls:
                    return self._send(404, {"error": "no such call"})
                call, action = app.calls[m.group(1)], m.group(2)
                with call.lock:
                    if action == "end":
                        self._body()
                        return self._send(200, {"summary": call.finish()})
                    if action == "turn":
                        if app.status["models"] != "ready":
                            return self._send(409, {"error": f"models are {app.status['models']}"
                                                    + (f": {app.status['error']}" if app.status["error"] else "")})
                        y = np.frombuffer(self._body(), dtype=np.float32).copy()
                        return self._send(200, call.turn(y=y))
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
