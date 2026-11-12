"""Scenario: the customer interrupts the agent in the middle of its question.

Runs the real call script and the same interruption rules as a phone call (WebCall.interrupted), with typed
words instead of audio, so no models, microphone or phone line are needed.

    python simulate_interrupts.py                    # the built-in scenario
    python simulate_interrupts.py --script scripts/Newcar.json
"""
import argparse
import re
import tempfile

import numpy as np

from agent.config import load_config
from agent.conversation import Conversation
from agent.web import WebCall

WORDS_PER_SEC = 2.6          # roughly how fast the agent's voice speaks

# (where the customer cuts in: 0.0 = start of the agent's line .. 1.0 = end, or None = waits for the question,
#  what the customer says)
SCENARIO = [
    (None, "hi yes who is this"),
    (0.35, "uh huh"),                         # backchannel: the agent carries on from its sentence
    (0.50, "what"),                           # didn't hear: the agent repeats the sentence
    (0.40, "hold on one second"),             # the agent waits quietly...
    (None, "okay i'm back"),                  # ...and carries on when the caller is back
    (0.40, "the blue one by the garage"),     # makes no sense here: "sorry, what was that?"...
    (None, "never mind carry on"),            # ...still nothing to answer: carries on where it left off
    (0.30, "wait who did you say you were"),  # a question mid-line: the script answers it, then re-asks
    (0.45, "yes it's still running fine"),    # answers before the question is finished
    (0.60, "i'm not interested"),             # objection mid-line
    (None, "no thanks bye"),
]


class TypedAssessor:
    """Stands in for speech-to-text: the 'audio' turn is whatever the scenario says next."""
    def __init__(self):
        self.next = ""

    def assess(self, y, memo=None):
        return {"transcript": self.next, "state": "neutral", "confidence": 0.8, "state_scores": {"neutral": 0.8}}


def cut_at(text, frac):
    """The agent's line up to where the customer cut in, and the sentence it was cut off in."""
    words = text.split()
    n = max(1, int(len(words) * frac))
    said = " ".join(words[:n])
    starts = [m.end() for m in re.finditer(r"[.?!]\s+", said)]
    sentence_start = starts[-1] if starts else 0
    return said, text[sentence_start:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", help="call script to use (default: call.script in config.yaml)")
    args = ap.parse_args()
    cfg = load_config()
    if args.script:
        cfg["call"]["script"] = args.script
    tmp = tempfile.mkdtemp(prefix="interrupt_sim_")          # keep test calls out of the real logs/leads
    cfg["logs"].update(dir=tmp, leads_file=f"{tmp}/leads.csv", dnc_file=f"{tmp}/dnc.csv", save_audio=False)

    assessor = TypedAssessor()
    call = WebCall(Conversation(cfg, assessor=assessor), vehicle=None, source="simulation")
    y = np.zeros(16000, np.float32)                           # one second of 'audio' per customer turn
    line = call.start()["text"]
    on_hold, asked = False, False
    print(f"\n🤖 AGENT: {line}")

    for frac, said in SCENARIO:
        if call.script.ended:
            break
        assessor.next = said
        length = len(line.split()) / WORDS_PER_SEC
        if on_hold or frac is None:
            # after "hold on" the next words count as part of the same interruption; otherwise a normal turn
            print(f"🙂 CUSTOMER: {said}")
            if on_hold:
                result = call.interrupted(y, length * 0.4, length, asked=asked)
            else:
                line = call.turn(y=y)["agent"]["text"]
                print(f"🤖 AGENT: {line}")
                continue
        else:
            heard, sentence = cut_at(line, frac)
            print(f"🤖 AGENT: {heard} —")
            print(f"   ✋ CUSTOMER (cuts in at {frac:.0%}): {said}")
            result = call.interrupted(y, length * frac, length)

        on_hold, asked = result in ("hold", "ask"), result == "ask"
        if result == "ask":
            print(f"🤖 AGENT (asks): {call.ask_audio[3]}")
        elif on_hold:
            print("   ⏸  agent goes quiet and waits for the caller")
        elif result is True:
            line = call.last_audio and call.reply.text
            print(f"🤖 AGENT (answers): {line}")
        else:
            _, sentence = cut_at(line, frac if frac is not None else 0.4)
            print(f"🤖 AGENT (carries on): {sentence}")

    print(f"\n📋 Outcome: {call.finish()}")
    print(f"   logs: {tmp}")


if __name__ == "__main__":
    main()
