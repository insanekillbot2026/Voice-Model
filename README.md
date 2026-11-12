# Real-time Voice Agent

A voice agent that holds a live phone-style conversation through your microphone and speakers.
It uses **your trained customer-state model** (from the Colab notebook) to hear *how* the customer sounds,
Whisper to hear *what* they say, and a call script to decide what to say next. **No LLM, no retraining.**

```
 microphone ──► speech detection ──► customer turn ──┬─► your trained voice model ─► mood ─┐
                (when they stop talking)              └─► speech-to-text ─► words ──────────┤
                                                                                           ▼
 speakers ◄── agent voice (cached TTS or your recordings) ◄── call script decides the reply
```

## 1. Install

Python 3.10 – 3.12.

```bash
cd voice_agent
python -m venv .venv
# Windows:  .venv\Scripts\activate        Mac/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```
*Have an NVIDIA GPU?* Install torch from https://pytorch.org first, then the line above.
*Linux:* `sudo apt install portaudio19-dev espeak` (microphone access and the offline voice).

## 2. Add your trained model

Copy the `customer_state_model` folder you saved in Colab into `models/`:

```
models/customer_state_model/config.json
models/customer_state_model/model.safetensors
models/customer_state_model/preprocessor_config.json
```
(In Colab: `!zip -r customer_state_model.zip customer_state_model`, then download it and unzip here.)

## 3. Check and run

```bash
python main.py --check          # verifies libraries + loads your model
python main.py                  # start a live call
```
The first run downloads the Whisper speech-to-text model (~150 MB for `base.en`).

Stay quiet for one second while it measures room noise, then the agent greets you. Talk as the customer;
when you stop talking, it answers. **Ctrl+C** hangs up.

## Other modes

| Command | What it does |
|---|---|
| `python main.py --vehicle "2015 Honda Civic"` | live call for a customer with this vehicle |
| `python main.py --mode text` | type the customer's side: tests the script instantly, no models needed. Put a mood first to test it: `[frustrated] stop calling me` |
| `python main.py --mode text --play` | same, and the agent speaks |
| `python main.py --mode files a.wav b.wav c.wav` | run a call with recorded customer turns |
| `python main.py --list-devices` | microphone and speaker numbers for `config.yaml` |

## What gets saved

* `logs/call_YYYYMMDD_HHMMSS/`: `transcript.txt`, `transcript.jsonl` (with mood scores per turn), and each turn's audio
* `data/qualified_leads.csv`: one row per call: mileage, current warranty, ZIP, outcome, last mood
* `data/do_not_call.csv`: customers who asked not to be called again

## Changing what the agent says

Everything the agent says is in **`scripts/warranty_call.yaml`**. Edit any sentence; no code changes needed.
Company name, agent name and the default vehicle are in **`config.yaml`** (`call:` section).

To use real recorded voice lines, save them as `recordings/<line_key>.wav` (see `recordings/README.txt`).

## Tuning

| Problem | Fix in `config.yaml` |
|---|---|
| Agent cuts the customer off mid-sentence | raise `audio.end_of_speech_ms` (e.g. 1000) |
| Agent waits too long before answering | lower `audio.end_of_speech_ms` (e.g. 600) |
| Agent reacts to background noise | raise `audio.energy_factor` (e.g. 4–5), or `pip install webrtcvad-wheels` |
| Agent doesn't hear quiet speakers | lower `audio.energy_factor` (e.g. 2) |
| Speech-to-text makes mistakes | `asr.model: small.en` (slower) |
| Replies are slow | `asr.model: tiny.en`, use a GPU, keep `sentiment.enabled: false` |
| Want to interrupt the agent | `audio.barge_in: true` **with headphones** |
| No internet | `tts.engine: pyttsx3` |

Typical response time after the customer stops talking: about 1–2 s on a modern CPU, under 1 s with a GPU.

## How the agent decides

1. **Mood** (your trained model, plus loudness and pitch): confused → it repeats the question more simply;
   frustrated → it offers to call back or take the number off the list; frustration rising for 3 turns → same.
2. **Words**: yes / no / mileage numbers / ZIP move the script forward; "not interested", "stop calling",
   "call me later", "let me talk to a person" end the call politely; "who is this?", "are you a robot?",
   "how much is it?" get answered, then the question is asked again.
3. Silence: it asks again, and after 3 unanswered tries it ends the call.

## Before calling real customers

This runs on your computer's microphone. Connecting it to real phone lines (e.g. Twilio or a SIP dialer) is a
separate step. If you place automated sales calls in the US, the FCC treats AI-generated voices as
"artificial voice" calls under the TCPA, which generally means prior express written consent, identifying
your business at the start, and an opt-out on every call. The script already identifies the company, says it's
a virtual assistant, and honours opt-outs. Check the rest with a lawyer before going live.

## Project layout

```
voice_agent/
├── main.py                  start here
├── config.yaml              settings
├── scripts/warranty_call.yaml   what the agent says
├── models/                  your trained model goes here
├── recordings/              optional recorded voice lines
└── agent/
    ├── audio_io.py          microphone, speech detection, playback, barge-in
    ├── asr.py               speech-to-text (faster-whisper / Whisper)
    ├── emotion.py           loads your trained model
    ├── assess.py            combines voice model + words + acoustics into a mood
    ├── script.py            the call flow
    ├── tts.py               agent voice with caching
    └── conversation.py      runs the call and saves logs
```

## Customer state model

`model.safetensors`, `config.json`, `preprocessor_config.json` and `training_args.bin` at the repo root are the trained customer state model (from the original Voice-Model repo: Remote Agent for Rehamn Tech).
