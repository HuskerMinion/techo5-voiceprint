"""Who each device answers.

By default every device answers everyone. A device can be set to answer only some of the people enrolled
(the web page, "Who each device answers"): a command from anyone else on it, or from a voice VoicePrint
can't name, isn't handed to the assistant. The device says REFUSED instead, through the same spoken-reply
route enrollment uses. Learning a voice ("learn my voice") always works, so a new person can still enroll.

Kept in DATA/answer.json as {device: [names]}; a device not in it answers everyone.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

REFUSED = "Sorry, I only answer certain people here."


class Answer:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.rules: dict[str, list[str]] = {}
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text())
                self.rules = {str(k): [str(x) for x in v] for k, v in raw.items() if isinstance(v, list) and v}
            except (ValueError, OSError):
                self.rules = {}

    def only(self, device: str | None) -> list[str] | None:
        """The people this device answers, or None for everyone."""
        return self.rules.get(device) if device else None

    def allows(self, device: str | None, speaker: str | None) -> bool:
        people = self.only(device)
        return people is None or (speaker is not None and speaker in people)

    def set(self, device: str, people: list[str] | None) -> None:
        """people None or empty: everyone."""
        with self._lock:
            if people:
                self.rules[device] = sorted(set(people))
            else:
                self.rules.pop(device, None)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.rules, indent=1))
            tmp.replace(self.path)

    def forget(self, person: str) -> None:
        """Someone's voiceprints were removed: they drop out of every list. A device that answered only them
        keeps its rule (it doesn't quietly start answering everyone); enrolling them again under the same
        name brings it back."""
        with self._lock:
            changed = False
            for dev, people in list(self.rules.items()):
                if person in people and len(people) > 1:
                    self.rules[dev] = [p for p in people if p != person]
                    changed = True
            if changed:
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.rules, indent=1))
                tmp.replace(self.path)
