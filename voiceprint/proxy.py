"""Wyoming speech-to-text proxy.

Home Assistant sends a command's audio here. Every event goes on to the real
STT server unchanged as it arrives, so the STT starts work at the same moment
it would without VoicePrint. The audio is also kept in memory for this one
command. When the audio ends, the speaker is identified while the STT works,
and the transcript is returned once both are done. The audio is then dropped.

With trimming on (trim.py), the audio is held instead: when it ends, the
speaker is named first, the command is cut to their words, and only that goes
to the STT. That costs the naming and the cut (about a tenth of a second) in
front of an STT that only starts at the end of the audio anyway, as Whisper does.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info
from wyoming.server import AsyncEventHandler

from .embed import SAMPLE_RATE, Embedder, pcm16_to_float
from .enrollment import Enrollment
from .shadow import name_by_norm
from .store import Store
from . import trim as trimming

_LOG = logging.getLogger("voiceprint")

ATTRIBUTION = Attribution(name="VoicePrint", url="")


@dataclass
class Config:
    upstream_host: str
    upstream_port: int
    embedder: Embedder
    store: Store
    threshold: float
    log_path: Path
    # Optional hook: (started_wall, stopped_wall) -> device guess dict (see devices.py)
    device_guess: Callable[[float, float], dict] | None = None
    enrollment: "Enrollment | None" = None
    # Optional hook: (device, Match-like dict) -> awaitable; publishes the speaker to HA
    publish: Callable | None = None
    # Optional: carries out enrollment actions on the device (see conduct.py)
    conductor: "object | None" = None
    # Optional: AS-norm cohort for the live model (it then names the speaker), and a second model logged alongside
    cohort: "object | None" = None
    shadow: "object | None" = None
    # Optional: trim.Windows; when set, commands are trimmed to the named speaker before the STT
    windows: "object | None" = None
    # Optional: answer.Answer; who each device answers
    answer: "object | None" = None
    info_cache: dict = field(default_factory=dict)


async def upstream_info(cfg: Config) -> Info:
    """The real STT's Info, renamed so HA shows it as VoicePrint."""
    if "info" not in cfg.info_cache:
        async with AsyncTcpClient(cfg.upstream_host, cfg.upstream_port) as c:
            await c.write_event(Describe().event())
            while True:
                ev = await c.read_event()
                if ev is None:
                    raise ConnectionError("STT server closed before Info")
                if Info.is_type(ev.type):
                    info = Info.from_event(ev)
                    break
        for prog in info.asr:
            prog.name = f"voiceprint ({prog.name})"
            prog.description = f"VoicePrint in front of {prog.description or prog.name}"
            prog.attribution = ATTRIBUTION
        cfg.info_cache["info"] = Info(asr=info.asr)
    return cfg.info_cache["info"]


class Handler(AsyncEventHandler):
    def __init__(self, cfg: Config, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.cfg = cfg
        self.up: AsyncTcpClient | None = None
        self._reset()

    def _reset(self) -> None:
        self.pcm = bytearray()
        self.fmt: tuple[int, int, int] | None = None
        self.t_start = self.t_start_wall = 0.0

    async def _connect(self) -> AsyncTcpClient:
        if self.up is None:
            self.up = AsyncTcpClient(self.cfg.upstream_host, self.cfg.upstream_port)
            await self.up.connect()
        return self.up

    async def disconnect(self) -> None:
        if self.up is not None:
            await self.up.disconnect()
            self.up = None

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event((await upstream_info(self.cfg)).event())
            return True

        if Transcribe.is_type(event.type):
            self._reset()
            await (await self._connect()).write_event(event)
            return True

        if AudioStart.is_type(event.type):
            st = AudioStart.from_event(event)
            self.fmt = (st.rate, st.width, st.channels)
            self.t_start, self.t_start_wall = time.monotonic(), time.time()
            await (await self._connect()).write_event(event)
            return True

        if AudioChunk.is_type(event.type):
            if self.fmt is None:
                ch = AudioChunk.from_event(event)
                self.fmt = (ch.rate, ch.width, ch.channels)
                self.t_start, self.t_start_wall = time.monotonic(), time.time()
            self.pcm += event.payload or b""
            if self.cfg.windows is None:
                await (await self._connect()).write_event(event)
            return True

        if AudioStop.is_type(event.type):
            await self._finish(event)
            return False  # one command per connection, as HA uses it

        # Anything else goes through untouched.
        await (await self._connect()).write_event(event)
        return True

    async def _finish(self, stop: Event) -> None:
        t_stop, t_stop_wall = time.monotonic(), time.time()
        up = await self._connect()
        loop = asyncio.get_running_loop()
        pcm, fmt = bytes(self.pcm), self.fmt
        cut = None
        if self.cfg.windows is None:
            await up.write_event(stop)
            embed_task = loop.run_in_executor(None, self._identify, pcm, fmt)
        else:
            # Name first, cut, then send: the STT hears only what is kept.
            ident = await loop.run_in_executor(None, self._identify, pcm, fmt)
            sent, cut = await loop.run_in_executor(None, self._trim, pcm, fmt, ident[0])
            for i in range(0, len(sent), 2048):
                await up.write_event(AudioChunk(rate=fmt[0], width=fmt[1], channels=fmt[2],
                                                audio=sent[i:i + 2048]).event())
            await up.write_event(stop)
            embed_task = asyncio.get_running_loop().create_future()
            embed_task.set_result(ident)

        transcript_ev: Event | None = None
        while True:
            ev = await up.read_event()
            if ev is None:
                break
            if Transcript.is_type(ev.type):
                transcript_ev = ev
                break
            await self.write_event(ev)  # transcript-start / chunks, if streamed
        t_text = time.monotonic()

        who, embed_ms, emb = await embed_task
        t_who = time.monotonic()

        device = None
        if self.cfg.device_guess is not None:
            try:
                device = self.cfg.device_guess(self.t_start_wall, t_stop_wall)
            except Exception as e:  # never let device matching break STT
                device = {"error": str(e)}

        text = Transcript.from_event(transcript_ev).text if transcript_ev else ""
        action = None
        dev_name = (device or {}).get("guess")
        if self.cfg.enrollment is not None:
            action = self.cfg.enrollment.handle(dev_name, emb, text, len(pcm) / 2 / SAMPLE_RATE,
                                                who.get("label"))
            if action is not None:
                # Not a command for the assistant: HA gets the fixed text "VoicePrint reply",
                # and an automation speaks input_text.voiceprint_reply (docs/ha-automation.yaml).
                if self.cfg.publish is not None:
                    try:
                        await asyncio.wait_for(self.cfg.publish.say(action.reply), timeout=0.5)
                    except Exception as e:
                        _LOG.warning("reply not set: %s", e)
                transcript_ev = Transcript(text="VoicePrint reply").event()

        refused = False
        if action is None and self.cfg.answer is not None and transcript_ev is not None \
                and not self.cfg.answer.allows(dev_name, who.get("label")):
            # This device answers only some people, and this isn't one of them: the assistant doesn't get
            # the command; the device says so instead (the spoken-reply route enrollment uses).
            from .answer import REFUSED
            refused = True
            if self.cfg.publish is not None:
                try:
                    await asyncio.wait_for(self.cfg.publish.say(REFUSED), timeout=0.5)
                except Exception as e:
                    _LOG.warning("reply not set: %s", e)
            transcript_ev = Transcript(text="VoicePrint reply").event()

        if action is None and self.cfg.publish is not None and dev_name and who.get("label"):
            # Set the Speaker sensor before HA sees the text, so the agent can read it.
            try:
                await asyncio.wait_for(self.cfg.publish(dev_name, who), timeout=0.3)
            except Exception as e:  # never let HA trouble break STT
                _LOG.warning("speaker sensor not set: %s", e)

        if transcript_ev is not None:
            await self.write_event(transcript_ev)
        t_reply = time.monotonic()
        await self.disconnect()

        rec = {
            "at": round(t_stop_wall, 3),
            "audio_s": round(len(pcm) / 2 / SAMPLE_RATE, 2) if fmt else 0,
            "format": fmt,
            "speaker": who.get("label"),
            "score": who.get("score"),
            "scores": who.get("scores"),
            "device": device,
            "text": text,
            "stt_ms": round((t_text - t_stop) * 1000, 1),
            "embed_ms": embed_ms,
            "added_ms": round(max(0.0, t_who - t_text) * 1000 + (t_reply - t_who) * 1000, 1),
        }
        for k in ("norm", "shadow"):
            if k in who:
                rec[k] = who[k]
        if cut is not None:
            rec["trim"] = cut
        if refused:
            rec["refused"] = True
            rec["text"] = None  # not acted on; not kept
        if action is not None:
            rec["enroll"] = {"reply": action.reply, "ask": action.ask, "take": action.take,
                             "started": action.started, "ended": action.ended}
            rec["text"] = None  # an enrollment step isn't a command; don't keep it
            if self.cfg.conductor is not None:
                asyncio.get_running_loop().create_task(self.cfg.conductor.carry_out(dev_name, action))
        _LOG.info(
            "speaker=%s score=%s stt_ms=%s embed_ms=%s added_ms=%s device=%s",
            rec["speaker"], rec["score"], rec["stt_ms"], rec["embed_ms"], rec["added_ms"],
            (device or {}).get("guess"),
        )
        with self.cfg.log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        self._reset()

    def _identify(self, pcm: bytes, fmt) -> tuple[dict, float, "np.ndarray | None"]:
        t0 = time.monotonic()
        if fmt is None or fmt != (SAMPLE_RATE, 2, 1):
            return {"label": None, "note": f"format {fmt} not 16 kHz/16-bit/mono"}, 0.0, None
        samples = pcm16_to_float(pcm)
        emb = self.cfg.embedder.embed(samples)
        if emb is None:
            return {"label": None, "note": "too short"}, round((time.monotonic() - t0) * 1000, 1), None
        m = self.cfg.store.match(emb, self.cfg.threshold)
        ms = round((time.monotonic() - t0) * 1000, 1)
        who = {"label": m.label, "score": round(m.score, 4),
               "scores": {k: round(v, 4) for k, v in m.scores.items()}}
        # With a cohort, the normalized scores name the speaker; if they fail, the raw rule's name stands.
        if self.cfg.cohort is not None:
            try:
                who["norm"] = self.cfg.cohort.scores(emb, self.cfg.store)
                who["label"] = name_by_norm(who["norm"])
            except Exception as e:
                who["norm_error"] = str(e)
        # A shadow model is logged only. A failure here must not cost the command.
        if self.cfg.shadow is not None:
            try:
                who["shadow"] = self.cfg.shadow.score(samples, self.cfg.threshold)
            except Exception as e:
                who["shadow_error"] = str(e)
        return who, ms, emb


def _trim_of(self, pcm: bytes, fmt, who: dict) -> tuple[bytes, dict]:
    """The audio to send (cut to the speaker when they're known) and what was done."""
    t0 = time.monotonic()
    if fmt != (SAMPLE_RATE, 2, 1) or len(pcm) < SAMPLE_RATE:
        return pcm, {"note": "not cut: format or length"}
    try:
        samples = pcm16_to_float(pcm)
        w, starts = self.cfg.windows.embed(samples)
        people = {label: np.array([v["embedding"] for v in p["prints"].values()], np.float32)
                  for label, p in self.cfg.store.people.items() if p["prints"]}
        label = who.get("label")
        how = "named"
        if label not in people:
            label, top = trimming.pick(w, people)
            how = "picked"
            if label is None:
                return pcm, {"note": "not cut: no speaker", "top": top,
                             "ms": round((time.monotonic() - t0) * 1000, 1)}
        y, info = trimming.trim(samples, w, starts, people[label])
        out = (np.clip(y, -1, 32767 / 32768) * 32768).astype("<i2").tobytes()
        return out, info | {"to": label, "how": how, "ms": round((time.monotonic() - t0) * 1000, 1)}
    except Exception as e:  # trimming must never cost the command
        return pcm, {"note": f"not cut: {e}"}


Handler._trim = _trim_of


def handler_factory(cfg: Config):
    def make(*args, **kwargs):
        return Handler(cfg, *args, **kwargs)
    return make


__all__ = ["Config", "Handler", "handler_factory", "upstream_info"]
