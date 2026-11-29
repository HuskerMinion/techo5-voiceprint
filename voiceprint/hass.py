"""A small Home Assistant client for the setup page: REST calls and one-shot WebSocket commands."""

from __future__ import annotations

import json

import aiohttp
import websockets



def ws_url(url: str) -> str:
    """Home Assistant's WebSocket for an HTTP base URL. Through the Supervisor (an app on HA OS), the
    proxy serves it at /core/websocket; everywhere else it is /api/websocket."""
    base = url.replace("http", "ws", 1).rstrip("/")
    return base + "/websocket" if base.endswith("://supervisor/core") else base + "/api/websocket"


class Hass:
    def __init__(self, url: str, token: str) -> None:
        self.url = url.rstrip("/")
        self.token = token

    @property
    def _headers(self) -> dict:
        return {"Authorization": "Bearer " + self.token, "Content-Type": "application/json"}

    async def rest(self, method: str, path: str, body=None):
        async with aiohttp.ClientSession(headers=self._headers) as s:
            async with s.request(method, self.url + path, json=body,
                                 timeout=aiohttp.ClientTimeout(total=20)) as r:
                if r.status == 404:
                    return None
                r.raise_for_status()
                return await r.json(content_type=None)

    @property
    def ws_url(self) -> str:
        return ws_url(self.url)

    async def ws(self, *msgs: dict) -> list:
        """Send WebSocket commands in order; return each one's result (raises on a failed one)."""
        out = []
        async with websockets.connect(self.ws_url, max_size=None) as ws:
            await ws.recv()
            await ws.send(json.dumps({"type": "auth", "access_token": self.token}))
            if json.loads(await ws.recv()).get("type") != "auth_ok":
                raise PermissionError("Home Assistant refused the token")
            for i, m in enumerate(msgs, 1):
                await ws.send(json.dumps({"id": i, **m}))
                while True:
                    r = json.loads(await ws.recv())
                    if r.get("id") == i and r.get("type") == "result":
                        if not r.get("success"):
                            raise RuntimeError(f"{m['type']}: {r.get('error')}")
                        out.append(r.get("result"))
                        break
        return out


async def app_hostname(token: str) -> str:
    """As a Home Assistant app: this app's hostname on HA's internal network, which is how Home Assistant
    reaches its Wyoming port (the Supervisor's /addons/self/info). Empty if it can't be had."""
    try:
        async with aiohttp.ClientSession(headers={"Authorization": f"Bearer {token}"}) as s:
            async with s.get("http://supervisor/addons/self/info", timeout=aiohttp.ClientTimeout(total=10)) as r:
                return ((await r.json(content_type=None)).get("data") or {}).get("hostname", "") or ""
    except Exception:
        return ""
