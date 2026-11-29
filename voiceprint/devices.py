"""Which device did a command come from?

STT requests carry no device. Home Assistant does change each voice satellite's
state as a command moves through the pipeline (idle -> listening -> processing
-> responding). VoicePrint follows those changes over HA's WebSocket API and
matches them to the command's own timing:

  - the device went to "listening" shortly before the audio started, and
  - it was still "listening" when the audio stopped. A device that moved on
    before then was running a command of its own.

If several devices fit, the one that started listening closest to the audio's
start is picked. The end of "listening" can't be used: HA leaves it only after
VoicePrint has returned the transcript. Times are taken on receipt here, so
the HA box's clock doesn't need to agree with ours.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass

import websockets

from .hass import ws_url

_LOG = logging.getLogger("voiceprint.devices")

DOMAIN = "assist_satellite."
START_BEFORE_S = 3.0  # device may go "listening" this long before our AudioStart
START_AFTER_S = 0.5


@dataclass
class Change:
    at: float  # local wall-clock time of receipt
    entity: str
    old: str
    new: str


class DeviceWatcher:
    def __init__(self, url: str, token: str, keep_s: float = 120.0) -> None:
        self.ws_url = ws_url(url)
        self.token = token
        self.keep_s = keep_s
        self.changes: deque[Change] = deque()
        self.connected = False
        self.known: dict[str, str] = {}  # short device name -> friendly name, for the web page
        self.state: dict[str, str] = {}  # short device name -> current satellite state
        self.models: dict[str, str] = {}  # short device name -> device model, e.g. "Echo Dot 2 (biscuit)"
        self.pause_entity: dict[str, str] = {}  # short device name -> its End of speech pause number
        # Called (from this watcher's thread) with the short device name whenever a device starts listening.
        self.on_listening = None
        self._lock = threading.Lock()

    # --- background thread -------------------------------------------------
    def start(self) -> None:
        threading.Thread(target=lambda: asyncio.run(self._run()), daemon=True,
                         name="voiceprint-devices").start()

    async def _run(self) -> None:
        while True:
            try:
                await self._session()
            except Exception as e:
                _LOG.warning("HA WebSocket: %s; retrying in 10 s", e)
            self.connected = False
            await asyncio.sleep(10)

    async def _session(self) -> None:
        async with websockets.connect(self.ws_url, max_size=None) as ws:
            json.loads(await ws.recv())  # auth_required
            await ws.send(json.dumps({"type": "auth", "access_token": self.token}))
            if json.loads(await ws.recv()).get("type") != "auth_ok":
                raise PermissionError("HA refused the token")
            await ws.send(json.dumps({"id": 1, "type": "subscribe_events", "event_type": "state_changed"}))
            await ws.send(json.dumps({"id": 2, "type": "get_states"}))
            await ws.send(json.dumps({"id": 3, "type": "config/device_registry/list"}))
            await ws.send(json.dumps({"id": 4, "type": "config/entity_registry/list"}))
            devices: dict[str, str] = {}
            parent: dict[str, str] = {}  # sub-device (a device's "Microphone" part) -> its device
            self.connected = True
            _LOG.info("following voice satellite states")
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("id") == 2 and msg.get("type") == "result":
                    for st in msg.get("result") or []:
                        self._know(st)
                    continue
                if msg.get("id") == 3 and msg.get("type") == "result":
                    devices = {d["id"]: d.get("model") or "" for d in msg.get("result") or []}
                    parent = {d["id"]: d["via_device_id"] for d in msg.get("result") or [] if d.get("via_device_id")}
                    continue
                if msg.get("id") == 4 and msg.get("type") == "result":
                    ents = msg.get("result") or []
                    by_device: dict[str, str] = {}
                    for e in ents:
                        if e["entity_id"].startswith(DOMAIN) and e.get("device_id") in devices:
                            short = e["entity_id"].removeprefix(DOMAIN).removesuffix("_assist_satellite")
                            self.models[short] = devices[e["device_id"]]
                            by_device[e["device_id"]] = short
                    # The setting's entity id doesn't always follow the satellite's (a renamed device
                    # can give "number.kitchen_kitchen_..."), so find it by device.
                    for e in ents:
                        if not (e["entity_id"].startswith("number.")
                                and e["entity_id"].endswith("microphone_end_of_speech_pause")):
                            continue
                        dev = e.get("device_id")
                        owner = dev if dev in by_device else parent.get(dev)
                        if owner in by_device:
                            self.pause_entity[by_device[owner]] = e["entity_id"]
                    _LOG.info("%d voice devices (%d with a pause setting); without a screen: %s",
                              len(self.models), len(self.pause_entity),
                              ", ".join(sorted(d for d in self.models if not self.has_screen(d))) or "none")
                    continue
                if msg.get("type") != "event":
                    continue
                if msg["event"]["data"].get("new_state"):
                    self._know(msg["event"]["data"]["new_state"])
                d = msg["event"]["data"]
                ent = d.get("entity_id", "")
                if not ent.startswith(DOMAIN):
                    continue
                old = (d.get("old_state") or {}).get("state", "")
                new = (d.get("new_state") or {}).get("state", "")
                if old != new:
                    self._add(Change(time.time(), ent, old, new))
                    if new == "listening" and self.on_listening is not None:
                        try:
                            self.on_listening(ent.removeprefix(DOMAIN).removesuffix("_assist_satellite"))
                        except Exception as e:
                            _LOG.warning("on_listening: %s", e)

    def has_screen(self, device: str) -> bool:
        """Dots, the Input and the Echo 2nd gen have none; anything unknown is assumed to."""
        m = self.models.get(device, "")
        return not any(k in m for k in ("Echo Dot", "Echo Input", "Echo 2nd gen"))

    def _know(self, st: dict) -> None:
        ent = st.get("entity_id", "")
        if ent.startswith(DOMAIN) and st.get("state") != "unavailable":
            short = ent.removeprefix(DOMAIN).removesuffix("_assist_satellite")
            self.known[short] = (st.get("attributes") or {}).get("friendly_name", short)
        if ent.startswith(DOMAIN):
            self.state[ent.removeprefix(DOMAIN).removesuffix("_assist_satellite")] = st.get("state", "")

    def _add(self, c: Change) -> None:
        with self._lock:
            self.changes.append(c)
            cutoff = c.at - self.keep_s
            while self.changes and self.changes[0].at < cutoff:
                self.changes.popleft()

    async def wait_idle(self, device: str, timeout: float = 20.0, settle: float = 0.5) -> bool:
        """Wait until the device's satellite is idle (and stays so for `settle` s)."""
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        since = None
        while loop.time() < end:
            if self.state.get(device) == "idle":
                since = since or loop.time()
                if loop.time() - since >= settle:
                    return True
            else:
                since = None
            await asyncio.sleep(0.1)
        return False

    # --- matching ----------------------------------------------------------
    def guess(self, started: float, stopped: float) -> dict:
        """Best device for a command whose audio ran from `started` to `stopped` (wall clock)."""
        with self._lock:
            cs = list(self.changes)
        began: dict[str, float] = {}
        for c in cs:
            if c.new == "listening" and started - START_BEFORE_S <= c.at <= started + START_AFTER_S:
                began[c.entity] = c.at
        # Drop devices that left "listening" before our audio stopped.
        moved_on = {c.entity for c in cs
                    if c.entity in began and c.old == "listening" and began[c.entity] < c.at < stopped}
        live = {e: t for e, t in began.items() if e not in moved_on}
        pick = min(live, key=lambda e: abs(live[e] - started)) if live else None
        out = {
            "guess": pick.removeprefix(DOMAIN).removesuffix("_assist_satellite") if pick else None,
            "began": sorted(e.removeprefix(DOMAIN) for e in began),
            "moved_on": sorted(e.removeprefix(DOMAIN) for e in moved_on),
            "connected": self.connected,
        }
        if pick:
            out["start_offset_ms"] = round((live[pick] - started) * 1000)
            out["tie"] = len(live) > 1
        return out
