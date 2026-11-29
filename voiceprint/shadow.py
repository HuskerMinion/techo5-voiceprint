"""Score normalization, and a second model scored alongside the live one ("shadow").

AS-norm: a cosine is compared with how the clip and the print each score against a cohort of
public speakers (a .npy of unit vectors, one per cohort speaker, made with the same model), so
a print that is close to many voices counts for less. Scores become z-like numbers, not cosines.
With a cohort, these numbers name the speaker (name_by_norm); without one, the raw cosine rule does.

A shadow is a second model with its own prints file. Every command is scored by it too and the
result is only logged; the live model still names the speaker. It's how a new model is compared on
real commands, since VoicePrint keeps no audio to score later.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .embed import Embedder
from .store import Store


# Normalized naming rule: a score of NORM_THRESHOLD, or NORM_MIN with a lead of NORM_LEAD over every
# other enrolled person. Set on the household clips and public strangers with CAM++ en (2026-11-26):
# the same household clips named as the raw rule, none wrong, and a quarter as many strangers named.
NORM_THRESHOLD = 3.0
NORM_MIN = 2.0
NORM_LEAD = 2.0


def name_by_norm(norm: dict[str, float]) -> str:
    """The name the normalized scores give, or "unknown"."""
    if not norm:
        return "unknown"
    best = max(norm, key=norm.get)
    others = [v for k, v in norm.items() if k != best]
    lead = norm[best] - max(others) if others else 0.0
    ok = norm[best] >= NORM_THRESHOLD or (others and norm[best] >= NORM_MIN and lead >= NORM_LEAD)
    return best if ok else "unknown"


class Cohort:
    def __init__(self, path: str | Path, top: int = 200) -> None:
        self.c = np.load(path).astype(np.float32)
        self.top = top
        self._prints: dict[bytes, tuple[float, float]] = {}

    def stats(self, v: np.ndarray) -> tuple[float, float]:
        s = np.sort(self.c @ v)[-self.top:]
        return float(s.mean()), float(s.std()) + 1e-6

    def _print_stats(self, v: np.ndarray) -> tuple[float, float]:
        key = v.tobytes()
        if key not in self._prints:
            self._prints[key] = self.stats(v)
        return self._prints[key]

    def scores(self, emb: np.ndarray, store: Store) -> dict[str, float]:
        """Best normalized score of each enrolled person over their prints."""
        me, se = self.stats(emb)
        out = {}
        for label, p in store.people.items():
            best = None
            for v in p["prints"].values():
                pv = np.asarray(v["embedding"], dtype=np.float32)
                s = float(emb @ pv)
                mp, sp = self._print_stats(pv)
                n = 0.5 * ((s - me) / se + (s - mp) / sp)
                best = n if best is None else max(best, n)
            if best is not None:
                out[label] = round(best, 3)
        return out


class Shadow:
    def __init__(self, model: str | Path, prints: str | Path, cohort: str | Path | None, threads: int = 2) -> None:
        self.embedder = Embedder(model, threads=threads)
        self.store = Store(prints)
        self.cohort = Cohort(cohort) if cohort else None
        self.name = Path(model).stem

    def score(self, samples: np.ndarray, threshold: float) -> dict:
        emb = self.embedder.embed(samples)
        if emb is None:
            return {"model": self.name, "note": "too short"}
        m = self.store.match(emb, threshold)
        out = {"model": self.name, "label": m.label, "scores": {k: round(v, 4) for k, v in m.scores.items()}}
        if self.cohort is not None:
            out["norm"] = self.cohort.scores(emb, self.store)
            out["label"] = name_by_norm(out["norm"])
        return out
