"""Publishing who spoke to Home Assistant.

VoicePrint keeps text helpers in HA (real entities, so they survive restarts and
can be exposed to Assist), and sets them before the transcript goes back so a
conversation agent can read them while it answers:

  input_text.voiceprint_last_speaker        who last spoke to any device
  input_text.voiceprint_last_device         which device that was
  input_text.voiceprint_<device>_speaker    who last spoke to that device

Each holds the enrolled name, or "unknown". VoicePrint creates them on first use.
"""

from __future__ import annotations

import json
import logging

import websockets

from .hass import ws_url

_LOG = logging.getLogger("voiceprint.publish")


class Publisher:
    def __init__(self, url: str, token: str, names: dict[str, str]) -> None:
        self.ws_url = ws_url(url)
        self.token = token
        self.names = names  # short device name -> friendly name
        self._ws = None
        self._id = 0
        self._have: set[str] | None = None
        self._lock = None  # one request at a time on the shared WebSocket

    async def _call(self, msg: dict):
        import asyncio
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            return await self._call_locked(msg)

    async def _call_locked(self, msg: dict):
        if self._ws is None:
            ws = await websockets.connect(self.ws_url, max_size=None)
            await ws.recv()
            await ws.send(json.dumps({"type": "auth", "access_token": self.token}))
            if json.loads(await ws.recv()).get("type") != "auth_ok":
                raise PermissionError("HA refused the token")
            self._ws = ws
        self._id += 1
        try:
            await self._ws.send(json.dumps({"id": self._id, **msg}))
            while True:
                r = json.loads(await self._ws.recv())
                if r.get("id") == self._id and r.get("type") == "result":
                    if not r.get("success"):
                        raise RuntimeError(r.get("error"))
                    return r.get("result")
        except Exception:
            await self._ws.close()
            self._ws = None
            raise

    async def say(self, text: str) -> None:
        """Hold the device's next reply where the HA automation reads it (punctuation intact)."""
        await self._helper("voiceprint_reply", "VoicePrint reply", maximum=255)
        await self._set("input_text.voiceprint_reply", text[:255])

    async def _helper(self, object_id: str, name: str, maximum: int = 64) -> str:
        if self._have is None:
            items = await self._call({"type": "input_text/list"})
            self._have = {i["id"] for i in items}
        if object_id not in self._have:
            await self._call({"type": "input_text/create", "name": name, "max": maximum,
                              "icon": "mdi:account-voice"})
            self._have.add(object_id)
            _LOG.info("created input_text.%s", object_id)
        return f"input_text.{object_id}"

    async def _set(self, entity: str, value: str) -> None:
        await self._call({"type": "call_service", "domain": "input_text", "service": "set_value",
                          "service_data": {"entity_id": entity, "value": value}})

    async def ensure(self, device: str) -> None:
        """Create the helpers ahead of time, so the first command doesn't pay for it."""
        await self._helper(f"voiceprint_{device}_speaker", f"VoicePrint {device} speaker")
        await self._helper("voiceprint_last_speaker", "VoicePrint last speaker")
        await self._helper("voiceprint_last_device", "VoicePrint last device")

    async def prompt(self, device: str, message: str = "VoicePrint is ready. Read the first paragraph.") -> None:
        """Have the device ask for the first enrollment paragraph and listen for it.

        Sent over REST in the background: the service only returns once the
        conversation is over, and it must not share the helpers' WebSocket."""
        import asyncio

        import aiohttp

        url = self.ws_url.replace("ws", "http", 1).removesuffix("/api/websocket").removesuffix("/websocket")
        body = {"entity_id": f"assist_satellite.{device}_assist_satellite",
                "start_message": message,
                "preannounce": False}

        async def send() -> None:
            try:
                async with aiohttp.ClientSession(headers={"Authorization": "Bearer " + self.token}) as s:
                    async with s.post(f"{url}/api/services/assist_satellite/start_conversation",
                                      json=body, timeout=aiohttp.ClientTimeout(total=60)) as r:
                        if r.status >= 400:
                            _LOG.warning("start_conversation: HTTP %s %s", r.status, await r.text())
            except asyncio.TimeoutError:
                pass  # still going: the conversation outlasts the request
            except Exception as e:
                _LOG.warning("start_conversation: %s", e)

        asyncio.get_running_loop().create_task(send())

    def _friendly(self, device: str) -> str:
        return self.names.get(device, device).removesuffix(" Assist satellite")

    async def forget(self) -> None:
        """A new command has begun somewhere: until VoicePrint knows who said it, nobody is speaking."""
        await self.ensure_last()
        await self._set("input_text.voiceprint_last_speaker", "unknown")

    async def ensure_last(self) -> None:
        await self._helper("voiceprint_last_speaker", "VoicePrint last speaker")

    async def __call__(self, device: str, who: dict) -> None:
        await self.ensure(device)
        name = who.get("label") or "unknown"
        await self._set(f"input_text.voiceprint_{device}_speaker", name)
        await self._set("input_text.voiceprint_last_device", self._friendly(device))
        await self._set("input_text.voiceprint_last_speaker", name)
