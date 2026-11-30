"""The call script: decides what the agent says next from the customer's words and mood.

No language model is used. Each customer turn is matched against simple patterns (yes / no / numbers /
"not interested" / "who is this?" ...) and the customer's mood from the trained voice model decides
how to respond (simpler wording when confused, offer a call-back when frustrated).
"""
import datetime
import os
import random
import re
from dataclasses import dataclass, field

import pandas as pd

# ---- what the customer's words mean ----
WHAT_WAS_THAT = "Sorry, what was that?"     # asked when the caller cut in with something the script can't use
YES = r"\b(yes|yeah|yep|yup|ya|correct|(?<!be )right(?! (back|now|away|there|here|after|later))|sure|i am(?! not)|(?<!can )(?<!what )i do(?! for| not)|i have(?! (what|no\b|nothing|to\b|a question))|i still|uh-huh|mm-hmm|of course|definitely|absolutely|still do|that's right|i own|i guess so|several|a couple)\b"
NO = r"\b(no|nope|nah|not anymore|i don't|i do not|i'm not|sold it|traded|don't have|do not have)\b"
DNC = (r"(not interested|no interest|don't call|do not call|stop calling|remove (me|my number)|take me off|"
       r"put me on.*do not call|unsubscribe|leave me alone|scam|lose my number|"
       # complaints: "why do you people keep calling", "quit calling me", "don't want to talk"
       r"keep (on )?calling|quit calling|stop (calling|bothering)|calling (me )?(every|all) ?day|"
       r"(don't|do not) (want|wanna) (to )?(talk|hear|it|this|any)|not buying|"
       r"f\W*\w*k (off|you)|go to hell|piss off|\bcall list\b)")
# voicemail / answering machine greetings and menus: the call is over, say nothing
VOICEMAIL = (r"(press (the )?(pound|star|hash|\d|one|two)|leave (a|your) message|record your message|"
             r"re-?record|after the (tone|beep)|mailbox|voice ?mail|not available to take|"
             r"message has been sent|at the tone|please record)")
# "hello?" / "can you hear me?": the caller can't hear the bot or just picked up
HELLO = r"^((hello|hi|hey|hola|halo)\W*)+$|can you hear me|are you (still )?there|anybody there|is anyone there|who'?s there"
# the caller can't hear the bot: apologise and ask again (never "I can hear you")
CANT_HEAR = r"can\'?t (hear|understand)|breaking up|bad (line|connection)|you\'?re cutting out"
# a polite word with no answer in it ("thank you", "good", "okay")
ACK = r"^((thank you|thanks|good|okay|ok|alright|all right|fine|great|cool|mhm|uh huh|sure thing)\W*)+$"
WHO = (r"(who is this|who are you|who's calling|who is calling|what company|which company|"
       r"who did you say|what('?s| is| was) your name|who('?s| is) this again|"
       r"where are you calling from|how did you get my number|what is this about|"
       r"what are you selling|what('?s| is) this( call)?( for| regarding)?\b|what do you want|why are you calling|"
       r"what are you talking about|what do you mean|what (did )?you call(ing)? (me )?(about|for)|why (did|do) you call|"
       r"what can i do for you|how can i help you|what do you say|(name of|what('?s| is)) (your|the) company|company name|"
       r"who do you (work|represent)|where are you (from|located))")
AI = r"(are you a (robot|bot|machine|computer)|is this a (robot|recording|bot)|are you (human|real|a real person))"
HUMAN = (r"\b(speak|talk|connect|transfer)\b.*\b(person|someone|human|representative|agent|manager|supervisor)\b|"
         r"(somebody|someone) (to|i can) talk to")
# "pardon?" / "say that again": repeat the question, without "sorry, I didn't catch that"
SAY_AGAIN = r"^(pardon|pardon me|come again|what did you say|say (that|it) again|repeat (that|it|yourself)|excuse me|sorry|what)\W*$"
LATER = r"(busy|call (me )?(back|later)|bad time|not a good time|i'm at work|in a meeting|can't talk|i'?m sick|(in|at) (the )?hospital|i'?m driving|at the doctor)"
PRICE = r"(how much (is|does|would|will)|what does it cost|what's the price|what is the price|how expensive)"
DONT_KNOW = r"(don't know|do not know|not sure|no idea|no clue|can't remember|offhand|off hand)"
LESS = r"\b(less|under|below|fewer|lower)\b"
MORE = r"\b(more|over|above|higher)\b"
GOODBYE_WORDS = r"\b(bye|goodbye|have a good day)\b"
NEGATIVE_MOOD = r"(not (good|great|well)|bad|terrible|awful|sick)"
REMOVE = r"(off|remove|list|don't|do not)"
CONTINUE = r"(go ahead|continue|it's fine|it's okay|that's okay|fine|okay|carry on|now is good)"


def has(pattern, text):
    return re.search(pattern, text) is not None


def parse_miles(text):
    m = re.search(r"(\d[\d,\.]*)\s*(k\b|thousand)?", text)
    if not m:
        return None
    n = float(m.group(1).replace(",", "").rstrip("."))
    if m.group(2) or n < 1000:  # "85k", "85 thousand", "about 90" -> thousands
        n *= 1000
    return int(n)


@dataclass
class Reply:
    segments: list                 # [(line_key, text), ...] spoken one after another
    end: bool = False              # True = hang up / transfer after speaking
    outcome: str = ""
    stage: str = ""

    @property
    def text(self):
        return " ".join(t for _, t in self.segments)


LEAD_COLUMNS = ["time", "call_id", "vehicle", "vehicle_note", "mileage", "has_warranty",
                "current_price", "zip", "outcome", "last_mood", "turns"]


@dataclass
class CallScript:
    script: dict
    company: str
    agent: str
    vehicle: str
    leads_file: str = None
    dnc_file: str = None
    call_id: str = ""
    stage: str = "intro"
    data: dict = field(default_factory=dict)
    tries: int = 0
    bad_time: bool = False
    turns: int = 0
    ended: bool = False

    # ---------- text helpers ----------
    def fill(self, text):
        p = self.script.get("plan", {})
        return text.format(company=self.company, agent=self.agent, vehicle=self.vehicle,
                           years=p.get("years", ""), miles=p.get("miles", ""), parts=p.get("parts", ""),
                           limit=f"{int(p.get('mileage_limit', 100000)):,}")

    @property
    def limit(self):
        return int(self.script.get("plan", {}).get("mileage_limit", 100000))

    def line(self, key):
        return (key, self.fill(self.script["lines"][key]))

    cut_in = False            # this turn's answer came by cutting in on the agent's line

    def side(self, key):
        return (key, self.fill(self.script["side"][key]))

    def side_or(self, key, default):
        """A side line, or `default` when this script doesn't have one."""
        return (key, self.fill(self.script.get("side", {}).get(key) or default))

    def interruptible(self, stage):
        """May the caller talk over the agent's line at this step? (flows can switch it off per node)"""
        return True

    def question(self, stage, confused=False):
        if stage == "intro":
            return ("how_are_you", "How are you doing today?")
        if confused and stage in self.script.get("simple", {}):
            return (f"simple_{stage}", self.fill(self.script["simple"][stage]))
        return self.line(stage if stage in self.script["lines"] else "vehicle")

    def all_fixed_lines(self):
        """Every sentence that doesn't change between turns (pre-generated at start-up so replies are instant)."""
        out = [("greeting", self.fill(self.script["greeting"])), ("goodbye", self.fill(self.script["goodbye"])),
               ("how_are_you", "How are you doing today?")]
        out += [(f"opener_{i}", o) for i, o in enumerate(self.script["opener_good"] + self.script["opener_bad"])]
        out += [self.line(k) for k in self.script["lines"]]
        out += [(f"simple_{k}", self.fill(v)) for k, v in self.script.get("simple", {}).items()]
        out += [self.side(k) for k in self.script["side"]]
        return out + self.default_side_lines()

    def default_side_lines(self):
        """Lines the agent can say even when the script doesn't define them."""
        return [] if "what_was_that" in self.script["side"] else [("what_was_that", WHAT_WAS_THAT)]

    # ---------- logging ----------
    def _save(self, path, row, columns=None):
        if not path:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        df = pd.DataFrame([row])
        if columns:
            df = df.reindex(columns=columns)
        df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)

    def _now(self):
        return datetime.datetime.now().isoformat(timespec="seconds")

    def log_dnc(self):
        self._save(self.dnc_file, {"time": self._now(), "call_id": self.call_id, "vehicle": self.vehicle})

    # ---------- the conversation ----------
    def greeting(self):
        return Reply([("greeting", self.fill(self.script["greeting"]))], stage="intro")

    def finish(self, segments, outcome, mood):
        self._save(self.leads_file, {"time": self._now(), "call_id": self.call_id, "vehicle": self.vehicle,
                                     **self.data, "outcome": outcome, "last_mood": mood, "turns": self.turns},
                   LEAD_COLUMNS)
        self.stage, self.ended = "done", True
        return Reply(segments, end=True, outcome=outcome, stage="done")

    def resume_question(self):
        """The question to repeat after answering a side question."""
        # after a side question at the very start, carry on with the offer instead of "how are you?"
        if self.stage == "intro":
            self.stage = "vehicle"
            return self.line("offer")
        return self.question(self.stage)

    def reask(self, confused=False):
        return self.question(self.stage, confused)

    def check_triggers(self, t, mood):
        return None             # the fixed script has no triggers

    def handle_common(self, t, a, mood):
        """Things the customer can say at any point (silence, opt-out, side questions). None = not handled."""
        def say(*segs):
            return Reply(list(segs), stage=self.stage)

        # 0. a voicemail greeting or menu: hang up without leaving anything on the recording
        if has(VOICEMAIL, t):
            return self.finish([], "answering machine", mood)

        # 1. silence / nothing understood
        if len(re.sub(r"[^a-z0-9]", "", t)) < 2:
            self.tries += 1
            if self.tries >= 3:
                return self.finish([self.side("lost")], "no response", mood)
            return say(self.side("repeat"), self.reask())

        # 2. the customer wants to stop
        if has(DNC, t):
            self.log_dnc()
            return self.finish([self.side("dnc")], "do not call", mood)
        if self.bad_time:  # answer to "call back later, or take you off the list?"
            self.bad_time = False
            if has(REMOVE, t):
                self.log_dnc()
                return self.finish([self.side("dnc")], "do not call", mood)
            if has(CONTINUE, t):
                return say(self.side("resume"), self.resume_question())
            return self.finish([self.side("callback")], "call back later", mood)
        if has(HUMAN, t):
            return self.finish([self.side("human")], "asked for a person", mood)
        if has(LATER, t):
            return self.finish([self.side("callback")], "call back later", mood)
        if has(GOODBYE_WORDS, t) and not has(YES, t):
            return self.finish([self.side("no_vehicle")], "customer ended call", mood)
        if a.get("escalate_to_human") or (mood == "frustrated" and a.get("confidence", 0) > 0.5):
            self.bad_time = True
            return say(self.side("bad_time"))

        # 3. answers that jump to another part of the call from any step (Trigger nodes in a flow)
        jumped = self.check_triggers(t, mood)
        if jumped:
            return jumped

        # 4. questions in the middle of the call: answer, then repeat the current question
        if has(WHO, t):
            return say(self.side("identify"), self.resume_question())
        if has(AI, t):
            return say(self.side("ai"), self.resume_question())

        # 5. "hello?" / "can you hear me?": reassure them and ask again, plainly (not "didn't catch that")
        if has(CANT_HEAR, t):
            self.hellos = getattr(self, "hellos", 0) + 1
            if self.hellos >= 4:
                return self.finish([self.side_or("bad_line", "I'm having trouble with the line. "
                                                 "We'll try again another time. Goodbye!")], "no response", mood)
            return say(self.side_or("cant_hear", "Sorry about that, the line isn't great."), self.reask(confused=True))
        if has(HELLO, t):
            self.hellos = getattr(self, "hellos", 0) + 1
            if self.hellos >= 4:                       # they never hear us: the line is bad
                return self.finish([self.side_or("bad_line", "I'm having trouble with the line. "
                                                 "We'll try again another time. Goodbye!")], "no response", mood)
            return say(self.side_or("hello_back", "Yes, I'm here."), self.reask(confused=True))
        if has(SAY_AGAIN, t):
            return say(self.side_or("say_again", "Sure."), self.reask(confused=True))
        # 6. "thank you" / "good": carry on with the question instead of "didn't catch that"
        if has(ACK, t) and not has(YES, t):
            return say(self.side_or("okay", "Okay."), self.reask(confused=True))
        if has(PRICE, t) and self.stage != "current_price":
            return say(self.side("price"), self.resume_question())
        return None

    def respond(self, a):
        """a = assessment dict: transcript, state, confidence, escalate_to_human ..."""
        self.turns += 1
        t = (a.get("transcript") or "").lower().strip()
        mood = a.get("state", "neutral")
        confused = mood == "confused"
        stage = self.stage

        def say(*segs, end=False, outcome=""):
            return Reply(list(segs), end=end, outcome=outcome, stage=self.stage)

        def go(next_stage, *prefix):
            self.stage, self.tries = next_stage, 0
            return say(*prefix, self.question(next_stage, confused))

        def retry():
            self.tries += 1
            return say(self.side("repeat"), self.question(stage, confused=True))

        if stage == "done":
            return Reply([("goodbye", self.fill(self.script["goodbye"]))], end=True, stage="done")
        handled = self.handle_common(t, a, mood)
        if handled:
            return handled

        yes = has(YES, t) and not has(DONT_KNOW, t)
        no = has(NO, t) and not has(YES, t) and not has(DONT_KNOW, t)
        lim = f"{self.limit:,}"

        # 4. the script, step by step
        if stage == "intro":  # reply to "How are you doing today?"
            negative = has(NEGATIVE_MOOD, t) or mood in ("anxious", "frustrated")
            pool = self.script["opener_bad"] if negative else self.script["opener_good"]
            all_openers = self.script["opener_good"] + self.script["opener_bad"]
            op = random.choice(pool)
            self.stage = "vehicle"
            return say((f"opener_{all_openers.index(op)}", op), self.line("offer"))

        if stage == "vehicle":
            if yes:
                return go("mileage")
            if no:
                return go("other_vehicle")
            return retry() if self.tries < 2 else go("mileage")

        if stage == "other_vehicle":
            if yes:
                self.data["vehicle_note"] = "another vehicle"
                return go("mileage", self.side("another"))
            if no or self.tries >= 2:
                return self.finish([self.side("no_vehicle")], "no vehicle", mood)
            return retry()

        if stage == "mileage":
            miles = parse_miles(t)
            if miles:
                self.data["mileage"] = miles
                return go("current_warranty", ("dyn", f"{miles:,} miles, okay."))
            if has(LESS, t) and not has(DONT_KNOW, t):
                self.data["mileage"] = f"under {lim}"
                return go("current_warranty", ("dyn", f"Less than {lim}, okay."))
            if has(MORE, t) and not has(DONT_KNOW, t):
                self.data["mileage"] = f"over {lim}"
                return go("current_warranty", ("dyn", f"Above {lim}, okay."))
            if has(DONT_KNOW, t) or self.tries >= 1:
                return go("mileage_range")
            return retry()

        if stage == "mileage_range":
            if has(LESS, t) or (yes and confused):
                self.data["mileage"] = f"under {lim}"
                return go("current_warranty", ("dyn", f"Less than {lim}, okay."))
            if has(MORE, t):
                self.data["mileage"] = f"over {lim}"
                return go("current_warranty", ("dyn", f"Above {lim}, okay."))
            self.data["mileage"] = "unknown"
            return go("current_warranty", self.side("thats_fine"))

        if stage == "current_warranty":
            if yes:
                self.data["has_warranty"] = "yes"
                return go("current_price")
            if no:
                self.data["has_warranty"] = "no"
                return go("zip", self.side("no_problem"))
            if self.tries >= 2:
                self.data["has_warranty"] = "unknown"
                return go("zip")
            return retry()

        if stage == "current_price":
            self.data["current_price"] = a.get("transcript", "")
            return go("zip", self.side("thanks"))

        if stage == "zip":
            digits = re.sub(r"\D", "", t)
            if len(digits) >= 5 or self.tries >= 2:
                self.data["zip"] = digits[:5] if len(digits) >= 5 else "not given"
                m = self.data.get("mileage")
                high = (isinstance(m, int) and m > self.limit) or m == f"over {lim}"
                return self.finish([self.line("transfer_high" if high else "transfer")],
                                   "transferred to specialist", mood)
            return retry()

        return Reply([("goodbye", self.fill(self.script["goodbye"]))], end=True, stage="done")
