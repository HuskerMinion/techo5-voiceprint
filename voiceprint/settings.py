"""VoicePrint's settings, from (later wins):

  1. defaults
  2. /data/options.json, when running as a Home Assistant add-on
  3. VOICEPRINT_* environment variables (a plain container)
  4. command-line flags

As an add-on, Home Assistant's address and token come from the Supervisor
(SUPERVISOR_TOKEN), and the web page is reached through Home Assistant's
sidebar (ingress), behind its login.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class Settings:
    stt_host: str = ""  # the real speech-to-text (Wyoming), e.g. the faster-whisper host
    stt_port: int = 10300
    port: int = 10301  # VoicePrint's own Wyoming port, which HA's Wyoming integration points at
    web_port: int = 10302  # 0 = no web page
    host: str = "0.0.0.0"
    threshold: float = 0.45
    threads: int = 2
    model: str = "/app/models/campplus_en.onnx"
    data: str = "/data"
    ha_url: str = ""  # e.g. http://homeassistant.local:8123
    ha_token: str = ""  # a long-lived access token
    publish: bool = True  # keep the speaker helpers in HA up to date
    web_password: str = ""  # a container's page: optional password (user "voiceprint")
    ingress: bool = False  # an add-on: the page only answers HA's ingress proxy
    advertise: str = ""  # the address HA should use for VoicePrint (default: found automatically)
    cohort: str = "/app/models/cohort-campplus_en.npy"  # AS-norm cohort for the model; "" = raw scores name
    shadow_model: str = ""  # a second model scored alongside, logged only (data/voiceprints-shadow.json)
    shadow_cohort: str = ""  # AS-norm cohort (.npy) for the shadow model
    trim: bool = False  # cut each command to the named speaker's words before the STT (trim.py)

    @property
    def ha(self) -> bool:
        return bool(self.ha_url and self.ha_token)


_BOOL = {"1", "true", "yes", "on"}


def _coerce(kind, value):
    if kind is bool:
        return value if isinstance(value, bool) else str(value).strip().lower() in _BOOL
    if kind is int:
        return int(value)
    if kind is float:
        return float(value)
    return str(value)


def normalize_url(url: str) -> str:
    """A bare host or IP becomes http://host:8123; a full URL is taken as it is."""
    url = url.strip().rstrip("/")
    if url and "://" not in url:
        url = "http://" + url + ("" if ":" in url else ":8123")
    return url


def load(overrides: dict | None = None, options_path: str = "/data/options.json",
         env: dict | None = None) -> Settings:
    env = os.environ if env is None else env
    s = Settings()
    kinds = {f.name: type(getattr(s, f.name)) for f in fields(s)}

    def apply(d: dict) -> None:
        for k, v in d.items():
            if k in kinds and v is not None and v != "":
                setattr(s, k, _coerce(kinds[k], v))

    if Path(options_path).exists():  # a Home Assistant add-on
        apply(json.loads(Path(options_path).read_text()))
    if env.get("SUPERVISOR_TOKEN"):
        s.ha_url, s.ha_token, s.ingress = "http://supervisor/core", env["SUPERVISOR_TOKEN"], True
    apply({k.removeprefix("VOICEPRINT_").lower(): v for k, v in env.items() if k.startswith("VOICEPRINT_")})
    apply(overrides or {})
    s.ha_url = normalize_url(s.ha_url) if s.ha_url and "supervisor" not in s.ha_url else s.ha_url
    return s


def read_ha_file(path: str) -> dict:
    """The older ha_url= / ha_token= file, still accepted with --ha."""
    kv = dict(line.strip().split("=", 1) for line in Path(path).expanduser().read_text().splitlines() if "=" in line)
    return {"ha_url": kv.get("ha_url", ""), "ha_token": kv.get("ha_token", "")}
