"""Load config.yaml, fill in defaults and make paths relative to the project folder."""
import copy
import os

import yaml

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS = {
    "model": {"emotion_model_dir": "models/customer_state_model", "device": "auto", "mood_wait_ms": 600,
              "mood": "background", "keep_in_memory": True},
    "asr": {"model": "base.en", "language": "en", "compute_type": "auto", "cpu_threads": 0, "workers": 1},
    "sentiment": {"enabled": False, "model": "cardiffnlp/twitter-roberta-base-sentiment-latest"},
    "tts": {"engine": "edge", "voice": "en-US-GuyNeural", "rate": "+0%",
            "recorded_lines_dir": "recordings", "cache_dir": "cache/tts"},
    "audio": {"input_device": None, "output_device": None, "sample_rate": 16000,
              "end_of_speech_ms": 600, "min_speech_ms": 250, "max_turn_seconds": 12,
              "no_answer_seconds": 8, "vad_sensitivity": 2, "energy_factor": 3.0, "barge_in": False},
    "call": {"script": "scripts/warranty_call.yaml", "company_name": "USA Autocare",
             "agent_name": "Michael", "vehicle": "2006 Toyota Camry"},
    "telephony": {"enabled": False, "host": "0.0.0.0", "port": 7788, "max_call_seconds": 90,
                  "ring_hangup_ms": 0,
                  "amd": {"enabled": False, "initial_silence_ms": 2000, "after_greeting_silence_ms": 800,
                          "long_greeting_ms": 2200, "machine_speech_ms": 5000, "max_analysis_ms": 7000,
                          "voicemail": {"enabled": False, "callback_number": "", "message": "",
                                        "beep_wait_ms": 30000, "beep_silence_ms": 2000, "beep_min_ms": 200}},
                  "transfer": {"enabled": False, "did": "", "ingroup": "", "caller_id_name": "AI-QUALIFIED",
                               "outcomes": ["transferred to specialist", "asked for a person"]}},
    "logs": {"dir": "logs", "save_audio": True,
             "leads_file": "data/qualified_leads.csv", "dnc_file": "data/do_not_call.csv"},
}

PATH_KEYS = [("model", "emotion_model_dir"), ("tts", "recorded_lines_dir"), ("tts", "cache_dir"),
             ("call", "script"), ("logs", "dir"), ("logs", "leads_file"), ("logs", "dnc_file")]


def _merge(base, extra):
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def project_path(p):
    if p is None or os.path.isabs(p):
        return p
    return os.path.join(PROJECT_DIR, p)


def load_config(path="config.yaml"):
    cfg = copy.deepcopy(DEFAULTS)
    full = project_path(path)
    if os.path.exists(full):
        with open(full, encoding="utf-8") as f:
            _merge(cfg, yaml.safe_load(f) or {})
    else:
        print(f"[config] {full} not found, using defaults")
    for section, key in PATH_KEYS:
        cfg[section][key] = project_path(cfg[section][key])
    return cfg


def load_script(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
