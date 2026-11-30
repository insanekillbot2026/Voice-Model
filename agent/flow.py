"""Call scripts drawn as a graph (made on the /flow page) instead of the fixed step-by-step script.

A flow is a JSON file in scripts/ with "nodes". Each node is one step of the call:
    ask     say the text, wait for the customer, then follow the first route whose condition matches
    say     say the text and go straight on along its first route
    branch  say nothing, pick a route from what was saved earlier (e.g. mileage over the limit)
    end     say the text and finish the call with `outcome` (outcomes listed in config.yaml
            telephony.transfer.outcomes are transferred to a live agent)
    trigger not part of the sequence: at ANY step, if the customer says one of its answers, the call
            jumps along that route (a matching answer route on the current step still wins)

Routes: {"when": condition, "to": node id, "say": optional text before the next node, "save": optional value}
Conditions: yes no dont_know number zip less more negative positive mood answer match data interrupted any else
("answer" = the customer says one of the listed answers, e.g. ["leased", "it's a lease"])
("interrupted" = the customer cut in while this node's text was still being said)
Node "interrupt": true (default) lets the caller talk over the node's text; false plays it to the end
(e.g. a disclosure that must be heard in full).
("else" is used once the node's retries are used up). Opt-out, "who is this?", asking for a person,
silence and frustration are handled on every node exactly like the fixed script.
"""
import random
import re
from collections import defaultdict

from .script import (CallScript, DONT_KNOW, LESS, MORE, NEGATIVE_MOOD, NO, YES, Reply, has, parse_miles)

CONDITIONS = ["yes", "no", "dont_know", "number", "zip", "less", "more", "negative", "positive",
              "mood", "answer", "match", "data", "interrupted", "any", "else"]
NODE_TYPES = ["ask", "say", "branch", "end", "trigger"]
TRIGGER_CONDITIONS = ("answer", "match")


def _num(v):
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d[\d,]*\.?\d*", str(v or ""))
    return float(m.group(0).replace(",", "")) if m else None


def _answers(route):
    a = route.get("answers") or []
    return [x.strip() for x in ([a] if isinstance(a, str) else a) if x and x.strip()]


def _words(text):
    return " " + re.sub(r"[^a-z0-9']+", " ", str(text).lower()).strip() + " "


def validate(flow):
    """List of problems that would break a call (empty = fine)."""
    errs = []
    nodes = flow.get("nodes") or {}
    if not nodes:
        return ["the flow has no nodes"]
    if flow.get("start") not in nodes:
        errs.append("pick a start node")
    for nid, n in nodes.items():
        if n.get("type", "ask") not in NODE_TYPES:
            errs.append(f"{nid}: unknown type {n.get('type')}")
        if n.get("type") == "trigger":
            if nid == flow.get("start"):
                errs.append(f"{nid}: a trigger can't be the start node")
            if any(r.get("when") not in TRIGGER_CONDITIONS for r in n.get("routes") or []):
                errs.append(f"{nid}: trigger routes must be 'answer' or 'match'")
        elif n.get("type") != "branch" and not (n.get("text") or "").strip():
            errs.append(f"{nid}: no text to say")
        routes = n.get("routes") or []
        if n.get("type", "ask") != "end" and not routes:
            errs.append(f"{nid}: no route out (add a link, or make it an end node)")
        for r in routes:
            if r.get("to") not in nodes:
                errs.append(f"{nid}: a route goes to missing node '{r.get('to')}'")
            elif nodes[r["to"]].get("type") == "trigger":
                errs.append(f"{nid}: a route can't go into trigger '{r['to']}' (triggers start by themselves)")
            if r.get("when", "any") not in CONDITIONS:
                errs.append(f"{nid}: unknown condition {r.get('when')}")
            if r.get("when") == "answer" and not _answers(r):
                errs.append(f"{nid}: an 'answer' route has no answers listed")
            if r.get("when") == "match":
                try:
                    re.compile(r.get("match") or "")
                except re.error as e:
                    errs.append(f"{nid}: bad pattern '{r.get('match')}': {e}")
    return errs


class FlowScript(CallScript):
    """Runs a graph flow with the same interface as CallScript (greeting / respond / all_fixed_lines)."""

    @property
    def nodes(self):
        return self.script["nodes"]

    # ---------- text ----------
    def fill(self, text, answer=""):
        p = self.script.get("plan", {})
        vals = defaultdict(str, {k: (f"{v:,}" if isinstance(v, int) else v) for k, v in self.data.items()})
        vals.update(company=self.company, agent=self.agent, vehicle=self.vehicle, answer=answer,
                    limit=f"{int(p.get('mileage_limit', 100000)):,}",
                    **{k: v for k, v in p.items() if k != "mileage_limit"})
        if isinstance(answer, int):
            vals["answer"] = f"{answer:,}"
        return str(text).format_map(vals)

    def side(self, key):
        return (key, self.fill(self.script["side"][key]))

    def node(self, nid=None):
        return self.nodes[nid or self.stage]

    def interruptible(self, stage):
        return self.nodes.get(stage, {}).get("interrupt", True) is not False

    def question(self, nid, confused=False):
        n = self.node(nid)
        if confused and n.get("simple"):
            return (f"{nid}_simple", self.fill(n["simple"]))
        return (nid, self.fill(n["text"]))

    def reask(self, confused=False):
        n = self.node()
        if confused and n.get("simple"):
            return (f"{self.stage}_simple", self.fill(n["simple"]))
        if n.get("reask"):
            return (f"{self.stage}_reask", self.fill(n["reask"]))
        return self.question(self.stage)

    def resume_question(self):
        return self.reask()

    def all_fixed_lines(self):
        out = [("goodbye", self.fill(self.script["goodbye"]))]
        for nid, n in self.nodes.items():
            for field, key in (("text", nid), ("simple", f"{nid}_simple"), ("reask", f"{nid}_reask")):
                if n.get(field) and "{answer}" not in n[field]:
                    out.append((key, self.fill(n[field])))
            for i, r in enumerate(n.get("routes") or []):
                for j, s in enumerate(self._says(r)):
                    if "{answer}" not in s:
                        out.append((f"{nid}_r{i}_{j}", self.fill(s)))
        out += [self.side(k) for k in self.script["side"]]
        return out + self.default_side_lines()

    @staticmethod
    def _says(route):
        s = route.get("say") or []
        return [x for x in ([s] if isinstance(s, str) else s) if x and x.strip()]

    # ---------- conditions ----------
    def _test(self, r, t, mood, exhausted):
        """(matched, captured answer)"""
        w = r.get("when", "any")
        lim = self.limit
        dk = has(DONT_KNOW, t)
        if w == "yes":
            # a real "yes" is short. A long stream of talk that happens to contain "yes" is usually a TV,
            # radio or someone else talking in the background, not an answer: don't treat it as yes.
            if len(t.split()) > 15:
                return False, "yes"
            return has(YES, t) and not dk, "yes"
        if w == "no":
            return has(NO, t) and not has(YES, t) and not dk, "no"
        if w == "dont_know":
            return dk, "unknown"
        if w == "number":
            n = parse_miles(t)
            return n is not None, n
        if w == "zip":
            d = re.sub(r"\D", "", t)
            return len(d) >= 5, d[:5]
        if w == "less":
            return has(LESS, t) and not dk, f"under {lim:,}"
        if w == "more":
            return has(MORE, t) and not dk, f"over {lim:,}"
        if w == "negative":
            return has(NEGATIVE_MOOD, t) or mood in ("anxious", "frustrated"), t
        if w == "positive":
            return not has(NEGATIVE_MOOD, t) and mood not in ("anxious", "frustrated"), t
        if w == "mood":
            return mood == r.get("value"), mood
        if w == "answer":     # whole words/phrases, so "no" doesn't match "know"
            said = _words(t)
            hit = next((x for x in _answers(r) if _words(x) != "  " and _words(x) in said), None)
            return hit is not None, hit
        if w == "match":
            m = re.search(r.get("match") or "$^", t, re.I)
            return m is not None, (m.group(0) if m else "")
        if w == "data":
            v = self.data.get(r.get("key"))
            want = self.fill(r.get("value", ""))
            op = r.get("op", "=")
            if op == "set":
                return v not in (None, "", "unknown", "not given"), v
            if op in (">", "<"):
                a, b = _num(v), _num(want)
                ok = a is not None and b is not None and (a > b if op == ">" else a < b)
                return ok, v
            if op == "contains":
                return want.lower() in str(v or "").lower(), v
            if op == "!=":
                return str(v or "").lower() != want.lower(), v
            return str(v or "").lower() == want.lower(), v
        if w == "interrupted":
            return self.cut_in, t
        if w == "any":
            return True, t
        if w == "else":
            return exhausted, t
        return False, None

    # ---------- moving through the graph ----------
    def _take(self, nid, r, answer, prefix, mood, confused, transcript):
        n = self.node(nid)
        if n.get("save_as"):
            if r.get("save"):
                self.data[n["save_as"]] = self.fill(r["save"], answer)
            elif r.get("when") in ("any", "else", "match", "negative", "positive") or answer in (None, ""):
                self.data[n["save_as"]] = transcript if r.get("when") != "else" else "unknown"
            else:
                self.data[n["save_as"]] = answer
        says = self._says(r)
        if says:
            i = (n.get("routes") or []).index(r)
            j = random.randrange(len(says))
            key = f"{nid}_r{i}_{j}" if "{answer}" not in says[j] else "dyn"
            prefix = prefix + [(key, self.fill(says[j], answer))]
        return self._enter(r["to"], prefix, mood, confused)

    def _enter(self, nid, prefix, mood, confused=False, hops=0):
        if hops > 25:
            raise RuntimeError(f"flow loops without asking anything (at '{nid}')")
        n = self.node(nid)
        typ = n.get("type", "ask")
        self.stage, self.tries = nid, 0
        if typ == "end":
            return self.finish(prefix + [(nid, self.fill(n["text"]))], n.get("outcome") or "ended", mood)
        if typ == "ask":
            return Reply(prefix + [self.question(nid, confused)], stage=nid)
        if typ == "say":
            prefix = prefix + [(nid, self.fill(n["text"]))]
        for r in n.get("routes") or []:
            ok, ans = self._test(r, "", mood, exhausted=True) if typ == "branch" else (True, "")
            if ok:
                return self._take_hop(nid, r, ans, prefix, mood, confused, hops)
        return self.finish(prefix + [("goodbye", self.fill(self.script["goodbye"]))], "ended", mood)

    def _take_hop(self, nid, r, ans, prefix, mood, confused, hops):
        says = self._says(r)
        if says:
            prefix = prefix + [("dyn", self.fill(random.choice(says), ans))]
        return self._enter(r["to"], prefix, mood, confused, hops + 1)

    # ---------- the conversation ----------
    def greeting(self):
        return self._enter(self.script["start"], [], "neutral")

    def check_triggers(self, t, mood):
        """Trigger nodes listen at every step; the current step's own answer routes take priority."""
        if self.stage not in self.nodes:
            return None
        for r in self.node().get("routes") or []:
            if r.get("when") in TRIGGER_CONDITIONS and self._test(r, t, mood, False)[0]:
                return None
        for tid, n in self.nodes.items():
            if n.get("type") != "trigger":
                continue
            for r in n.get("routes") or []:
                if r.get("when") in TRIGGER_CONDITIONS and r.get("to") in self.nodes:
                    ok, ans = self._test(r, t, mood, False)
                    if ok:
                        return self._take(tid, r, ans, [], mood, mood == "confused", t)
        return None

    def respond(self, a):
        self.turns += 1
        t = (a.get("transcript") or "").lower().strip()
        mood = a.get("state", "neutral")
        confused = mood == "confused"
        self.cut_in = a.get("interrupted_at_s") is not None
        if self.stage == "done":
            return Reply([("goodbye", self.fill(self.script["goodbye"]))], end=True, stage="done")
        handled = self.handle_common(t, a, mood)
        if handled:
            return handled

        n = self.node()
        exhausted = self.tries >= int(n.get("max_tries", 2))
        for r in n.get("routes") or []:
            ok, ans = self._test(r, t, mood, exhausted)
            if ok:
                return self._take(self.stage, r, ans, [], mood, confused, a.get("transcript", ""))
        self.tries += 1
        if self.tries >= 3 and not any(r.get("when") == "else" for r in n.get("routes") or []):
            return self.finish([self.side("lost")], "no response", mood)
        return Reply([self.side("repeat"), self.reask(confused=True)], stage=self.stage)
