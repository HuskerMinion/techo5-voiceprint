"""Setting VoicePrint up in Home Assistant from its web page.

Every step can be checked and run again safely:

  connect    a Wyoming entry in HA that points at VoicePrint
  replies    the automation that speaks enrollment replies, and the helpers
  pipeline   a "<name> VoicePrint" copy of a pipeline, with only its STT changed
  devices    which assistant slot of which device uses a VoicePrint copy (and back)

The line for the assistant's instructions is shown for the person to paste;
VoicePrint never edits an assistant's instructions itself.
"""

from __future__ import annotations

import asyncio
import socket

from .hass import Hass

AUTOMATION_ID = "voiceprint_enrollment_replies"
AUTOMATION = {
    "alias": "VoicePrint replies",
    "description": "Speaks VoicePrint's replies during voice enrollment",
    "mode": "queued",
    "triggers": [{"trigger": "conversation", "command": "VoicePrint reply"}],
    "conditions": [],
    "actions": [{"set_conversation_response": "{{ states('input_text.voiceprint_reply') }}"}],
}
HELPERS = {  # object id -> (name, max length)
    "voiceprint_last_speaker": ("VoicePrint last speaker", 64),
    "voiceprint_last_device": ("VoicePrint last device", 64),
    "voiceprint_reply": ("VoicePrint reply", 255),
}
EXPOSED = ["input_text.voiceprint_last_speaker", "input_text.voiceprint_last_device"]
SUFFIX = " VoicePrint"
AGENT_LINE = (
    "The person speaking to you right now is {{ states('input_text.voiceprint_last_speaker') }} "
    "(recognized by voice; \"unknown\" means not recognized). When they say \"I\", \"me\" or \"my\", "
    "it means that person. Don't mention who is speaking unless asked."
)


def own_address(ha_url: str) -> str:
    """This machine's address as Home Assistant would reach it (the interface toward HA)."""
    host = ha_url.split("://", 1)[-1].split("/", 1)[0].rsplit(":", 1)[0] or "8.8.8.8"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((host if host != "supervisor" else "8.8.8.8", 9))
            return s.getsockname()[0]
    except OSError:
        return ""


class Setup:
    def __init__(self, hass: Hass, port: int, advertise: str = "") -> None:
        self.hass = hass
        self.port = port
        self.advertise = advertise or own_address(hass.url)

    # --- what is there ---------------------------------------------------------
    async def _stt_entity(self) -> str | None:
        entries = await self.hass.rest("GET", "/api/config/config_entries/entry") or []
        ids = {e["entry_id"] for e in entries if e["domain"] == "wyoming" and e["title"].lower().startswith("voiceprint")}
        if not ids:
            return None
        (ents,) = await self.hass.ws({"type": "config/entity_registry/list"})
        return next((e["entity_id"] for e in ents
                     if e.get("config_entry_id") in ids and e["entity_id"].startswith("stt.")), None)

    async def status(self) -> dict:
        stt = await self._stt_entity()
        automation = await self.hass.rest("GET", f"/api/config/automation/config/{AUTOMATION_ID}")
        helpers, (pipes,), states = await asyncio.gather(
            self.hass.ws({"type": "input_text/list"}),
            self.hass.ws({"type": "assist_pipeline/pipeline/list"}),
            self.hass.rest("GET", "/api/states"),
        )
        have = {h["id"] for h in helpers[0]}
        pipelines = pipes["pipelines"]
        preferred = next((p["name"] for p in pipelines if p["id"] == pipes.get("preferred_pipeline")), None)
        names = {p["name"] for p in pipelines}
        copies = [p["name"] for p in pipelines if p.get("stt_engine") == stt and stt]
        devices = []
        for s in states or []:
            e = s["entity_id"]
            if not (e.startswith("select.") and (e.endswith("_assistant") or e.endswith("_assistant_2"))):
                continue
            wake = next((x["state"] for x in states if x["entity_id"] == e.replace("_assistant", "_wake_word", 1)), None)
            if wake in (None, "no_wake_word", "unavailable"):
                continue  # a slot nobody wakes
            devices.append({"select": e, "name": s["attributes"].get("friendly_name", e), "pipeline": s["state"],
                            "wake": wake, "options": s["attributes"].get("options", []),
                            "voiceprint": s["state"] in copies})
        return {
            "connect": {"done": bool(stt), "stt": stt, "address": self.advertise, "port": self.port},
            "replies": {"done": bool(automation) and set(HELPERS) <= have},
            "pipelines": [{"name": p["name"], "copy": any(n.startswith(p["name"] + SUFFIX) for n in names),
                           "is_copy": p["name"] in copies} for p in pipelines],
            "devices": sorted(devices, key=lambda d: d["name"].lower()),
            "preferred": preferred,
            "suffix": SUFFIX,
            "agent_line": AGENT_LINE,
        }

    # --- doing it -------------------------------------------------------------
    async def connect(self) -> str:
        if await self._stt_entity():
            return "already connected"
        if not self.advertise:
            raise RuntimeError("couldn't tell this machine's address; set the advertise option")
        flow = await self.hass.rest("POST", "/api/config/config_entries/flow", {"handler": "wyoming"})
        r = await self.hass.rest("POST", f"/api/config/config_entries/flow/{flow['flow_id']}",
                                 {"host": self.advertise, "port": self.port})
        if r.get("type") != "create_entry":
            raise RuntimeError(f"Home Assistant said: {r.get('reason') or r.get('errors')}")
        return f"connected at {self.advertise}:{self.port}"

    async def replies(self) -> str:
        await self.hass.rest("POST", f"/api/config/automation/config/{AUTOMATION_ID}", AUTOMATION)
        (items,) = await self.hass.ws({"type": "input_text/list"})
        have = {i["id"] for i in items}
        for oid, (name, maximum) in HELPERS.items():
            if oid not in have:
                await self.hass.ws({"type": "input_text/create", "name": name, "max": maximum,
                                    "icon": "mdi:account-voice"})
        await self.hass.ws({"type": "homeassistant/expose_entity", "assistants": ["conversation"],
                            "entity_ids": EXPOSED, "should_expose": True})
        return "automation and helpers ready"

    async def copy_pipeline(self, name: str) -> str:
        stt = await self._stt_entity()
        if not stt:
            raise RuntimeError("connect VoicePrint to Home Assistant first")
        (pipes,) = await self.hass.ws({"type": "assist_pipeline/pipeline/list"})
        src = next((p for p in pipes["pipelines"] if p["name"] == name), None)
        if src is None:
            raise RuntimeError(f"no pipeline named {name}")
        target = name + SUFFIX
        new = {k: v for k, v in src.items() if k != "id"}
        new.update(name=target, stt_engine=stt)
        existing = next((p for p in pipes["pipelines"] if p["name"] == target), None)
        if existing:
            await self.hass.ws({"type": "assist_pipeline/pipeline/update", "pipeline_id": existing["id"], **new})
            return f"{target} updated"
        await self.hass.ws({"type": "assist_pipeline/pipeline/create", **new})
        return f"{target} created"

    async def use(self, select: str, option: str) -> str:
        await self.hass.rest("POST", "/api/services/select/select_option", {"entity_id": select, "option": option})
        return f"{select} -> {option}"
