"""Enrolled voiceprints.

Each label (a person) can have one print per device it was enrolled on, plus
one from recorded clips ("clips"). A command is scored against all of a
person's prints and the best one counts, since a Dot and a Show hear the
same voice differently. Stored as JSON in the data directory, never in the repo.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embed import normalize


@dataclass
class Match:
    label: str  # best label, or "unknown"
    score: float  # cosine with the best label
    scores: dict[str, float]  # best cosine with each label


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.people: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.path.exists():
            raw = json.loads(self.path.read_text())
            for label, p in raw.items():
                if "prints" not in p:  # first format: one embedding per label
                    p = {"prints": {"clips": {"embedding": p["embedding"], "n": p.get("clips", 0),
                                              "source": p.get("source", "")}}}
                self.people[label] = p

    def save(self) -> None:
        with self._lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.people, indent=1))
            os.replace(tmp, self.path)

    def enroll(self, label: str, embeddings: list[np.ndarray], source: str = "",
               device: str | None = None) -> None:
        mean = normalize(np.mean(np.stack(embeddings), axis=0))
        with self._lock:
            p = self.people.setdefault(label, {"prints": {}})
            p["prints"][device or "clips"] = {"embedding": mean.tolist(), "n": len(embeddings), "source": source}

    def remove(self, label: str) -> None:
        with self._lock:
            self.people.pop(label, None)

    def summary(self) -> list[dict]:
        with self._lock:
            return [{"label": k, "prints": {d: {"n": v["n"], "source": v["source"]} for d, v in p["prints"].items()}}
                    for k, p in sorted(self.people.items())]

    def match(self, emb: np.ndarray, threshold: float, min_score: float = 0.35,
              min_lead: float = 0.10) -> Match:
        """Best label if it reaches `threshold`, or if it reaches `min_score` and leads
        every other enrolled person by `min_lead`. Short commands heard through a
        device score lower than enrollment clips, but the right person still leads."""
        with self._lock:
            scores = {
                label: max(float(np.dot(emb, np.asarray(v["embedding"], dtype=np.float32)))
                           for v in p["prints"].values())
                for label, p in self.people.items() if p["prints"]
            }
        if not scores:
            return Match("unknown", 0.0, {})
        best = max(scores, key=scores.get)
        others = [v for k, v in scores.items() if k != best]
        lead = scores[best] - max(others) if others else 0.0
        ok = scores[best] >= threshold or (others and scores[best] >= min_score and lead >= min_lead)
        label = best if ok else "unknown"
        return Match(label, scores[best], scores)
