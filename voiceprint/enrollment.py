"""Enrolling a person through the device itself: "repeat after me".

A session starts either from the web page or by voice ("learn my voice",
"learn my voice, my name is Sam"). The device then says one short sentence at a
time and listens, and the person repeats it. No wake word is needed after the
first. Each repeat is a "take". VoicePrint keeps its embedding after checking
that:

  - it isn't too short,
  - Whisper heard roughly that sentence (so TV, another person or a real
    command doesn't slip in), and
  - from the second take on, it sounds like the same voice as the others.

After enough good takes the voiceprint is saved for that device. No audio is
stored; only the embeddings are.

This module decides what happens; the STT proxy carries it out. Each step
returns an Action:
  reply  what the device says as the answer to this command
  ask    what it says next, before listening again (None = stop listening)
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .embed import normalize
from .store import Store

# Our own sentences, written for VoicePrint: short, with no commas to pause at,
# and a wide spread of sounds between them.
SENTENCES = [
    "The kitchen light was still on when I came home.",
    "Please set an alarm for half past six tomorrow.",
    "Every summer we drive north to the quiet lake.",
    "The children counted red barns and tall windmills.",
    "Remind me to buy fresh bread and a dozen eggs.",
    "A gray cat watched the birds jump between branches.",
    "The radio played an old song about rain in the city.",
    "Water the tomato plants before it gets too hot outside.",
]
# For devices with no screen: short enough to remember after hearing it once.
SHORT_SENTENCES = [
    "Turn on the porch light.",
    "The red kite flew high.",
    "Buy milk and fresh bread.",
    "My dog likes the snow.",
    "Call me after lunch.",
    "The bus was late again.",
    "Six green apples please.",
    "We walked along the river.",
    "Close the garage door.",
    "The soup is too hot.",
    "A quiet night at home.",
    "Play some music softly.",
]
MIN_TAKE_S = 0.8
MIN_TEXT_MATCH = 0.6  # share of the sentence's words Whisper must hear
MIN_SAME_VOICE = 0.45  # cosine of a take with the mean of the others
MAX_MISSES = 3  # refused takes in a row before it gives up
TIMEOUT_S = 10 * 60

LABEL_RE = re.compile(r"^[A-Za-z][A-Za-z '-]{0,31}$")
_START_RE = re.compile(r"\b(learn|remember|recognize|record|enroll|save)\s+(my|our)\s+voice", re.I)
_NAME_RE = re.compile(r"\b(?:my name is|my name's|i am|i'm|call me|it's|it is|this is)\s+([a-z][a-z'-]*)", re.I)
_STOP_RE = re.compile(r"^\W*(stop|cancel|never mind|nevermind|quit|that's enough|enough)\b", re.I)
_FILLER = {"um", "uh", "it's", "its", "i'm", "im", "my", "name", "is", "the", "a", "and", "okay", "ok",
           "yes", "yeah", "well", "so", "hi", "hello", "call", "me", "this", "it"}


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z']+", s.lower())


def text_match(heard: str, expected: str) -> float:
    exp = _words(expected)
    got = set(_words(heard))
    return sum(w in got for w in exp) / len(exp) if exp else 0.0


def wants_to_enroll(text: str) -> bool:
    return bool(_START_RE.search(text or ""))


def name_in(text: str, alone: bool = False) -> str | None:
    """A name from "... my name is Sam" or, when it's the answer to "What's your name?", "Sam"."""
    m = _NAME_RE.search(text or "")
    if m:
        return m.group(1).capitalize()
    if alone:
        words = [w for w in _words(text) if w not in _FILLER]
        if len(words) == 1:
            return words[0].capitalize()
    return None


@dataclass
class Action:
    reply: str
    ask: str | None = None
    take: dict | None = None  # the take's verdict, for the log
    started: bool = False  # a session began (raise the device's end-of-speech pause)
    ended: bool = False  # a session ended (put the pause back)
    show: tuple[str, str] | None = None  # (title, words) to put on the device's screen


def _card(s: "Session") -> tuple[str, str] | None:
    if s.sentences is SHORT_SENTENCES:
        return None  # no screen to show it on
    return (f"Repeat after me ({s.step + 1} of {len(s.sentences)})", s.sentences[s.step])


@dataclass
class Take:
    n: int
    ok: bool
    why: str
    seconds: float
    text_match: float
    same_voice: float | None = None
    heard: str = ""  # what Whisper heard (one of our sentences, or near it), to tune the checks


@dataclass
class Session:
    label: str | None  # None while waiting for the person to say their name
    device: str
    started: float = field(default_factory=time.time)
    takes: list[Take] = field(default_factory=list)
    embs: list[np.ndarray] = field(default_factory=list)
    misses: int = 0
    note: str = ""
    sentences: list[str] = field(default_factory=lambda: SENTENCES)

    @property
    def step(self) -> int:
        return len(self.embs)

    def view(self) -> dict:
        return {
            "label": self.label, "device": self.device, "note": self.note,
            "step": self.step, "of": len(self.sentences),
            "sentence": self.sentences[self.step] if self.label and self.step < len(self.sentences) else None,
            "takes": [t.__dict__ for t in self.takes],
        }


class Enrollment:
    """At most one session per device; thread-safe, called from the STT handler and the web page."""

    def __init__(self, store: Store, threshold: float = 0.45, has_screen=None) -> None:
        self.store = store
        self.threshold = threshold
        self.has_screen = has_screen or (lambda device: True)
        self.sessions: dict[str, Session] = {}
        self.last: dict[str, dict] = {}  # last finished session per device, for the page
        self._lock = threading.Lock()

    # --- starting ------------------------------------------------------------
    def may_enroll(self, label: str, speaker: str | None) -> bool:
        """Anyone may enroll a new name; an existing person only in their own voice."""
        known = {p["label"].lower() for p in self.store.summary()}
        return label.lower() not in known or (speaker or "").lower() == label.lower()

    def _new(self, label: str | None, device: str) -> Session:
        return Session(label=label, device=device,
                       sentences=SENTENCES if self.has_screen(device) else SHORT_SENTENCES)

    def start(self, label: str, device: str) -> Action:
        """Start from the web page (the person is standing at the device)."""
        with self._lock:
            s = self._new(label, device)
            self.sessions[device] = s
            self.last.pop(device, None)
        return Action(reply="", ask=f"Okay {label}. Repeat each sentence after me. {s.sentences[0]}",
                      started=True, show=_card(s))

    def _begin(self, device: str, label: str, speaker: str | None) -> Action:
        if not self.may_enroll(label, speaker):
            self.sessions.pop(device, None)
            return Action(reply=f"Sorry, only {label} can update {label}'s voice.", ended=True,
                          show=("VoicePrint", f"Only {label} can update {label}'s voice."))
        s = self.sessions.get(device) or self._new(label, device)
        s.label = label
        self.sessions[device] = s
        return Action(reply=f"Okay {label}. Repeat each sentence after me.", ask=s.sentences[0], show=_card(s))

    # --- one command from a device -------------------------------------------
    def handle(self, device: str | None, emb: np.ndarray | None, text: str, seconds: float,
               speaker: str | None) -> Action | None:
        """What to do with this command, or None if enrollment has nothing to do with it."""
        if not device:
            return None
        with self._lock:
            s = self._live(device)
            if s is None:
                if not wants_to_enroll(text):
                    return None
                name = name_in(text) or (speaker if speaker and speaker != "unknown" else None)
                if name is None:
                    self.sessions[device] = self._new(None, device)
                    return Action(reply="Sure.", ask="What's your name?", started=True,
                                  show=("VoicePrint", "Say your first name.") if self.has_screen(device) else None)
                a = self._begin(device, name, speaker)
                a.started = not a.ended
                return a

            if _STOP_RE.search(text or ""):
                self._finish(s, "stopped; nothing saved")
                return Action(reply="Okay, stopped. Nothing was saved.", ended=True,
                              show=("VoicePrint", "Stopped. Nothing was saved."))

            if s.label is None:  # this should be their name
                name = name_in(text, alone=True)
                if name is None or not LABEL_RE.match(name):
                    s.misses += 1
                    if s.misses >= MAX_MISSES:
                        self._finish(s, "no name heard; nothing saved")
                        return Action(reply="Let's stop here. Say learn my voice to try again.", ended=True,
                                      show=("VoicePrint", "Stopped. Say \"learn my voice\" to try again."))
                    return Action(reply="Sorry, I didn't catch your name.", ask="Just say your first name.",
                                  show=("VoicePrint", "Say your first name."))
                s.misses = 0
                a = self._begin(device, name, speaker)
                if a.ended:
                    self._finish(s, a.reply)
                return a

            return self._take(s, emb, text, seconds)

    def _take(self, s: Session, emb, text: str, seconds: float) -> Action:
        n = len(s.takes) + 1
        expected = s.sentences[s.step]
        tm = round(text_match(text or "", expected), 2)
        same = None
        if emb is None or seconds < MIN_TAKE_S:
            t = Take(n, False, f"too short ({seconds:.1f} s)", seconds, tm)
        elif tm < MIN_TEXT_MATCH:
            t = Take(n, False, "didn't match the sentence", seconds, tm)
        else:
            if s.embs:
                same = round(float(np.dot(emb, normalize(np.mean(np.stack(s.embs), axis=0)))), 3)
            if same is not None and same < MIN_SAME_VOICE:
                t = Take(n, False, "didn't sound like the earlier takes", seconds, tm, same)
            else:
                t = Take(n, True, "good", seconds, tm, same)
                s.embs.append(emb)
        t.heard = (text or "")[:120]
        s.takes.append(t)

        if not t.ok:
            s.misses += 1
            if s.misses >= MAX_MISSES:
                self._finish(s, "stopped after three misses; nothing saved")
                return Action(reply="Let's stop here. Nothing was saved. Say learn my voice to try again.",
                              take=t.__dict__, ended=True,
                              show=("VoicePrint", "Stopped. Say \"learn my voice\" to try again."))
            return Action(reply="Once more.", ask=expected, take=t.__dict__, show=_card(s))

        s.misses = 0
        if s.step >= len(s.sentences):
            self.store.enroll(s.label, s.embs, device=s.device, source=f"{len(s.embs)} takes on the device")
            self.store.save()
            self._finish(s, "saved")
            return Action(reply=f"All done, {s.label}. I'll know your voice now.", take=t.__dict__, ended=True,
                          show=("VoicePrint", f"All done, {s.label}. Your voice is saved."))
        return Action(reply="Got it.", ask=s.sentences[s.step], take=t.__dict__, show=_card(s))

    # --- ending ----------------------------------------------------------------
    def _finish(self, s: Session, note: str) -> None:
        s.note = note
        self.last[s.device] = s.view()
        self.sessions.pop(s.device, None)

    def _live(self, device: str) -> Session | None:
        s = self.sessions.get(device)
        if s and time.time() - s.started > TIMEOUT_S:
            self._finish(s, "timed out; nothing saved")
            return None
        return s

    def cancel(self, device: str) -> bool:
        with self._lock:
            s = self.sessions.get(device)
            if s:
                self._finish(s, "canceled; nothing saved")
            return s is not None

    def active(self, device: str | None) -> Session | None:
        if not device:
            return None
        with self._lock:
            return self._live(device)

    def expired(self) -> list[str]:
        """Devices whose session just timed out (so their pause can be put back)."""
        with self._lock:
            out = [d for d, s in self.sessions.items() if time.time() - s.started > TIMEOUT_S]
            for d in out:
                self._finish(self.sessions[d], "timed out; nothing saved")
            return out
