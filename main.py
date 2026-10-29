"""Real-time voice agent.

    python main.py                      # live call through your microphone and speakers
    python main.py --vehicle "2015 Honda Civic"
    python main.py --mode text          # type the customer's side (tests the script, no models needed)
    python main.py --mode files turn1.wav turn2.wav ...   # test with recorded customer turns
    python main.py --mode web           # dashboard + talk to the agent in the browser (http://localhost:8000)
    python main.py --check              # check that everything is installed and the model loads
    python main.py --list-devices       # show microphone / speaker numbers for config.yaml
"""
import argparse
import os
import sys
import time

from agent.config import load_config

for _stream in (sys.stdout, sys.stderr):      # emoji-safe output on older Windows consoles
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def pick_device(pref):
    if pref in ("cpu", "cuda"):
        return pref
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def build_assessor(cfg):
    from agent.asr import Transcriber
    from agent.assess import Assessor
    from agent.emotion import EmotionModel

    device = pick_device(cfg["model"]["device"])
    t = time.time()
    print(f"⏳ Loading your trained voice model from {cfg['model']['emotion_model_dir']} ({device})...")
    emotion = EmotionModel(cfg["model"]["emotion_model_dir"], device=device)
    print(f"   moods it detects: {', '.join(emotion.labels)}")
    print(f"⏳ Loading speech-to-text ({cfg['asr']['model']})...")
    from agent.memory import keep_resident, physical_cores
    asr = Transcriber(cfg["asr"]["model"], device=device, language=cfg["asr"]["language"],
                      compute_type=cfg["asr"]["compute_type"],
                      cpu_threads=cfg["asr"]["cpu_threads"] or physical_cores())
    print(f"   using {asr.backend}")
    sentiment = None
    if cfg["sentiment"]["enabled"]:
        from transformers import pipeline
        print("⏳ Loading text sentiment...")
        sentiment = pipeline("sentiment-analysis", model=cfg["sentiment"]["model"],
                             device=0 if device == "cuda" else -1)
    assessor = Assessor(emotion, asr, sentiment, mood_wait_s=cfg["model"]["mood_wait_ms"] / 1000,
                        mood=cfg["model"]["mood"])
    # warm-up so the first real turn isn't slow
    import numpy as np
    assessor.assess(np.random.randn(16000).astype("float32") * 0.01)
    if cfg["model"]["keep_in_memory"]:
        mb = keep_resident()
        print(f"   kept in RAM: {mb} MB (not swapped to disk)" if mb else "   could not pin the models in RAM")
    print(f"✅ Models ready in {time.time() - t:.1f}s")
    return assessor


def build_voice(cfg):
    from agent.tts import Voice
    tc = cfg["tts"]
    return Voice(tc["engine"], tc["voice"], tc["rate"], tc["recorded_lines_dir"], tc["cache_dir"])


def check(cfg):
    ok = True
    print("Checking setup...\n")
    for mod, why in [("numpy", "core"), ("yaml", "config"), ("pandas", "logs"), ("torch", "models"),
                     ("transformers", "your trained model"), ("librosa", "audio loading"),
                     ("soundfile", "saving audio"), ("sounddevice", "microphone / speakers"),
                     ("faster_whisper", "fast speech-to-text (optional, recommended)"),
                     ("edge_tts", "natural voice (optional)"), ("pyttsx3", "offline voice (optional)"),
                     ("webrtcvad", "better speech detection (optional)")]:
        try:
            __import__(mod)
            print(f"  ✅ {mod:15s} {why}")
        except Exception as e:
            optional = "optional" in why
            ok = ok and optional
            hint = "  ← pip install -r requirements.txt"
            if "PortAudio" in str(e):
                hint = "  ← PortAudio missing (Linux: sudo apt install portaudio19-dev; Mac: brew install portaudio)"
            print(f"  {'⚪' if optional else '❌'} {mod:15s} {why}{'' if optional else hint}")
    md = cfg["model"]["emotion_model_dir"]
    print()
    if os.path.isdir(md) and os.path.exists(os.path.join(md, "config.json")):
        from agent.emotion import model_info
        info = model_info(md)
        print(f"  ✅ trained model found: {md}\n     {info['architecture']}, moods: {', '.join(info['labels'])}")
        has_weights = any(f.endswith((".safetensors", ".bin")) for f in info["files"])
        if not has_weights:
            ok = False
            print("  ❌ no model.safetensors / pytorch_model.bin in that folder")
    else:
        ok = False
        print(f"  ❌ trained model not found at {md}\n     Put your 'customer_state_model' folder there (see README).")
    if not os.path.exists(cfg["call"]["script"]):
        ok = False
        print(f"  ❌ call script not found: {cfg['call']['script']}")
    else:
        print(f"  ✅ call script: {cfg['call']['script']}")
    if ok:
        try:
            build_assessor(cfg)
        except Exception as e:
            ok = False
            print(f"  ❌ model failed to load: {e}")
    print("\n" + ("All good, run: python main.py" if ok else "Fix the ❌ items above, then run --check again."))
    return ok


def main():
    ap = argparse.ArgumentParser(description="Real-time voice agent")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", choices=["live", "text", "files", "web"], default="live")
    ap.add_argument("files", nargs="*", help="customer audio files for --mode files")
    ap.add_argument("--vehicle", help="vehicle on file for this customer, e.g. '2015 Honda Civic'")
    ap.add_argument("--play", action="store_true", help="in text/files mode, also speak the agent's replies")
    ap.add_argument("--port", type=int, default=8000, help="port for --mode web")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    cfg = load_config(args.config)

    if args.list_devices:
        from agent.audio_io import list_devices
        list_devices()
        return
    if args.check:
        sys.exit(0 if check(cfg) else 1)

    if args.mode == "web":
        from agent.web import serve
        serve(cfg, build_assessor, build_voice, port=args.port)
        return

    from agent.conversation import Conversation

    if args.mode == "text":
        voice = build_voice(cfg) if args.play else None
        speaker = None
        if args.play:
            from agent.audio_io import Speaker
            speaker = Speaker(cfg["audio"]["output_device"])
        conv = Conversation(cfg, voice=voice, speaker=speaker, vehicle=args.vehicle)
        conv.prepare_voice()
        conv.run_text(play=args.play)
        return

    if args.mode == "files":
        if not args.files:
            ap.error("give the customer audio files: python main.py --mode files a.wav b.wav")
        speaker = None
        if args.play:
            from agent.audio_io import Speaker
            speaker = Speaker(cfg["audio"]["output_device"])
        conv = Conversation(cfg, assessor=build_assessor(cfg), voice=build_voice(cfg), speaker=speaker,
                            vehicle=args.vehicle)
        conv.run_files(args.files, play=args.play)
        return

    # ---- live ----
    from agent.audio_io import Microphone, Speaker
    a = cfg["audio"]
    assessor = build_assessor(cfg)
    voice = build_voice(cfg)
    conv = Conversation(cfg, assessor=assessor, voice=voice, vehicle=args.vehicle)
    print("⏳ Preparing the agent's voice lines...")
    voice.prewarm(conv.new_script().all_fixed_lines()[:3], background=False)  # greeting ready before we start
    conv.prepare_voice()                                                        # the rest in the background

    mic = Microphone(a["sample_rate"], a["input_device"], a["end_of_speech_ms"], a["min_speech_ms"],
                     a["max_turn_seconds"], a["vad_sensitivity"], a["energy_factor"]).start()
    conv.mic, conv.speaker = mic, Speaker(a["output_device"])
    print("🤫 Measuring room noise, stay quiet for a second...")
    noise = mic.calibrate(1.0)
    print(f"   noise level {noise:.4f}" + ("  (noisy room: raise energy_factor in config.yaml if the agent "
                                           "hears speech that isn't there)" if noise > 0.02 else ""))
    if a["barge_in"]:
        print("   barge-in is ON: use headphones, otherwise the agent will hear itself")
    try:
        while True:
            conv.run_live()
            again = input("\nPress Enter to start another call, or type q to quit: ").strip().lower()
            if again == "q":
                break
            v = input(f"Vehicle for this customer [{conv.vehicle}]: ").strip()
            if v:
                conv.vehicle = v
                conv.prepare_voice()
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        mic.stop()
        print("\nBye.")


if __name__ == "__main__":
    main()
