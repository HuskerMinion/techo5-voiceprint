"""Carrying out enrollment on a device through Home Assistant.

- While a session runs, the device's "End of speech pause" is raised, so a
  natural pause between words doesn't end a take. It is put back when the
  session ends. The original is also written to the data directory, so a
  restart of VoicePrint in the middle still puts it back.
- After the device has said its reply and gone idle, it says the next sentence
  and listens (assist_satellite.start_conversation), so no wake word is needed.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import aiohttp

_LOG = logging.getLogger("voiceprint.enroll")

ENROLL_PAUSE_S = 1.5


class Conductor:
    def __init__(self, url: str, token: str, wait_idle, data_dir: Path, has_screen=None,
                 pause_entities: dict[str, str] | None = None) -> None:
        self.has_screen = has_screen or (lambda device: True)
        self.pause_entities = pause_entities if pause_entities is not None else {}
        self.url = url.rstrip("/")
        self.headers = {"Authorization": "Bearer " + token}
        self.wait_idle = wait_idle
        self.restore_path = data_dir / "restore-pause.json"

    def _pause_entity(self, device: str) -> str:
        return self.pause_entities.get(device) or f"number.{device}_microphone_end_of_speech_pause"

    async def _get(self, s: aiohttp.ClientSession, entity: str):
        async with s.get(f"{self.url}/api/states/{entity}") as r:
            return (await r.json()).get("state") if r.status == 200 else None

    async def _service(self, s: aiohttp.ClientSession, domain: str, service: str, data: dict,
                       wait: float = 10) -> None:
        try:
            async with s.post(f"{self.url}/api/services/{domain}/{service}", json=data,
                              timeout=aiohttp.ClientTimeout(total=wait)) as r:
                if r.status >= 400:
                    _LOG.warning("%s.%s: HTTP %s %s", domain, service, r.status, await r.text())
        except asyncio.TimeoutError:
            pass  # start_conversation only returns once the conversation is over

    def _saved(self) -> dict:
        try:
            return json.loads(self.restore_path.read_text())
        except (OSError, ValueError):
            return {}

    def _save(self, d: dict) -> None:
        self.restore_path.write_text(json.dumps(d))

    async def raise_pause(self, s: aiohttp.ClientSession, device: str) -> None:
        ent = self._pause_entity(device)
        saved = self._saved()
        if ent not in saved:
            now = await self._get(s, ent)
            if now is None:
                _LOG.warning("no End of speech pause found for %s (%s); enrolling at its usual pause", device, ent)
                return
            saved[ent] = now
            self._save(saved)
        await self._service(s, "number", "set_value", {"entity_id": ent, "value": ENROLL_PAUSE_S})

    async def restore(self, s: aiohttp.ClientSession, device: str | None = None) -> None:
        saved = self._saved()
        for ent in list(saved):
            if device is None or ent == self._pause_entity(device):
                old = float(saved.pop(ent))
                await self._service(s, "number", "set_value", {"entity_id": ent, "value": old})
                _LOG.info("put %s back to %s", ent, old)
        self._save(saved)

    async def restore_all(self) -> None:
        async with aiohttp.ClientSession(headers=self.headers) as s:
            await self.restore(s)

    async def show(self, s: aiohttp.ClientSession, device: str, title: str, words: str, seconds: int) -> None:
        """A silent, large notification card on the device's screen (TECHO5's notify service)."""
        await self._service(s, "esphome", f"{device}_notify_sized", {
            "message": words, "title": title, "icon": "", "chime": "off", "speak": "off",
            "tag": "voiceprint", "seconds": seconds, "size": "large"})

    async def clear_later(self, device: str, after: float = 3.0) -> None:
        """Take the last card down a few seconds after the end, whatever the card's own timer does."""
        await asyncio.sleep(after)
        try:
            async with aiohttp.ClientSession(headers=self.headers) as s:
                await self._service(s, "esphome", f"{device}_notify_clear", {"tag": "voiceprint"})
        except Exception as e:
            _LOG.warning("clearing the card on %s: %s", device, e)

    async def carry_out(self, device: str, action) -> None:
        try:
            async with aiohttp.ClientSession(headers=self.headers) as s:
                if action.show and self.has_screen(device):
                    # The sentence stays up while the person repeats it; the next card replaces it.
                    await self.show(s, device, *action.show, seconds=3 if action.ended else 120)
                if action.ended and self.has_screen(device):
                    asyncio.get_running_loop().create_task(self.clear_later(device))
                if action.started:
                    await self.raise_pause(s, device)
                if action.ended:
                    await self.restore(s, device)
                if action.ask:
                    if not await self.wait_idle(device):
                        _LOG.warning("enrollment: %s never went idle; not asking", device)
                        return
                    await self._service(s, "assist_satellite", "start_conversation", {
                        "entity_id": f"assist_satellite.{device}_assist_satellite",
                        "start_message": action.ask, "preannounce": False}, wait=3)
        except Exception as e:
            _LOG.warning("enrollment step on %s: %s", device, e)
