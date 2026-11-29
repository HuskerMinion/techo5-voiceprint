"""Trimming: hand the speech-to-text only the named speaker's words.

A command heard in a room with a TV, or with someone else talking, carries their words too, before, between
and after the speaker's. Once VoicePrint has named who spoke, trimming cuts out the stretches that are
someone else and shortens long pauses, so "turn on the (TV talking) kitchen lights" reaches the STT as
"turn on the kitchen lights". Where the speaker and another voice overlap, the audio is kept as it is:
trimming only ever removes stretches, it never alters what it keeps.

Cheap by construction: CAM++ runs once over the whole command (the same pass that names the speaker); the
frame features before its pooling are then pooled over one-second windows every quarter second and put
through only its last layer. That is about 1 ms for a 6 s command on top of naming it.

Each quarter second ("hop") is kept when any one-second window over it sounds like the speaker (cosine
with their best print at least KEEP), or when it is quiet. Kept speech is padded by PAD on both sides.
Quiet stretches longer than MAX_PAUSE are shortened to it, and anything after the speaker's last words is
dropped. If too little of the command sounds like the speaker, nothing is cut.
"""

from __future__ import annotations

import numpy as np
import onnx
import onnx.utils
import onnxruntime as ort

from .embed import SAMPLE_RATE, fbank, normalize

FRAMES_OUT = "/xvector/out_nonlinear/relu/Relu_output_0"  # CAM++'s frame features, just before StatsPool
STATS_IN = "/xvector/stats/Concat_output_0"  # StatsPool's output, what the last layer reads

HOP = 0.25  # seconds per decision
WINDOW = 1.0  # seconds per window scored
KEEP = 0.22  # cosine with the speaker's best print that keeps a window (set on held-out test scenes)
PAD = 0.15  # seconds kept around the speaker's speech
MAX_PAUSE = 0.6  # longest quiet stretch kept between words
QUIET_DB = 30.0  # a hop this far under the command's loudest is quiet
MIN_SPEAKER = 0.6  # seconds of the command that must sound like the speaker, or nothing is cut
FADE = 0.01  # seconds of crossfade at each cut


def _pool(h: np.ndarray) -> np.ndarray:
    """StatsPool as CAM++ does it: mean and unbiased standard deviation over time, (C, T) -> (2C,)."""
    n = h.shape[-1]
    m = h.mean(-1)
    v = ((h - m[..., None]) ** 2).mean(-1) * n / max(n - 1, 1)
    return np.concatenate([m, np.sqrt(v)], -1)


class Windows:
    """CAM++ split at its pooling: frame features once per command, then many window embeddings."""

    def __init__(self, model_path: str, threads: int = 2) -> None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        m = onnx.shape_inference.infer_shapes(onnx.load(model_path))  # the extractor needs the inner shapes
        frames = onnx.utils.Extractor(m).extract_model(["fbank"], [FRAMES_OUT])
        head = onnx.utils.Extractor(m).extract_model([STATS_IN], ["embedding"])
        self._frames = ort.InferenceSession(frames.SerializeToString(), so, providers=["CPUExecutionProvider"])
        self._head = ort.InferenceSession(head.SerializeToString(), so, providers=["CPUExecutionProvider"])

    def frames(self, samples: np.ndarray) -> np.ndarray:
        """CAM++'s frame features (512, T), one per 20 ms, for 16 kHz float samples."""
        return self._frames.run(None, {"fbank": fbank(samples)[None]})[0][0]

    def embed(self, samples: np.ndarray, h: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(window embeddings (N, 512), window start times in s) for 16 kHz float samples."""
        h = self.frames(samples) if h is None else h  # (C, T')
        per_s = h.shape[-1] / (len(samples) / SAMPLE_RATE)
        w, s = max(2, round(WINDOW * per_s)), max(1, round(HOP * per_s))
        starts = list(range(0, max(1, h.shape[-1] - w + 1), s))
        stats = np.stack([_pool(h[:, a: a + w]) for a in starts]).astype(np.float32)
        e = self._head.run(None, {STATS_IN: stats})[0]
        return e / np.linalg.norm(e, axis=1, keepdims=True), np.array(starts) / per_s


PICK_TOP = 4  # windows (a second of speech, at a quarter-second hop) that pick the speaker
PICK_MIN = 0.40  # their mean cosine must reach this ...
PICK_LEAD = 0.10  # ... and lead every other enrolled person by this


def pick(emb: np.ndarray, people: dict[str, np.ndarray]) -> tuple[str | None, dict]:
    """Who the command's clearest second of speech belongs to, when the whole command was too mixed to name.

    people: {label: prints (k, 512)}. Returns (label or None, per-person top-window means)."""
    top = {}
    for label, pr in people.items():
        sc = np.sort((emb @ pr.T).max(1))[::-1][:PICK_TOP]
        top[label] = float(sc.mean()) if len(sc) else -1.0
    if not top:
        return None, top
    ranked = sorted(top.items(), key=lambda kv: -kv[1])
    best, s = ranked[0]
    lead = s - ranked[1][1] if len(ranked) > 1 else s
    return (best if s >= PICK_MIN and lead >= PICK_LEAD else None), {k: round(v, 3) for k, v in top.items()}


def plan(samples: np.ndarray, emb: np.ndarray, starts: np.ndarray, prints: np.ndarray) -> dict:
    """Which hops to keep. prints: the speaker's prints, (k, 512) unit vectors."""
    n_hops = int(np.ceil(len(samples) / (HOP * SAMPLE_RATE)))
    score = (emb @ prints.T).max(1)  # per window, against the speaker's best print
    best = np.full(n_hops, -1.0)
    for sc, t in zip(score, starts):
        a, b = int(round(t / HOP)), int(round((t + WINDOW) / HOP))
        best[a:b] = np.maximum(best[a:b], sc)
    hop_n = int(HOP * SAMPLE_RATE)
    e = np.array([np.mean(samples[i * hop_n:(i + 1) * hop_n] ** 2) for i in range(n_hops)]) + 1e-12
    db = 10 * np.log10(e)
    quiet = db < db.max() - QUIET_DB
    speaker = (best >= KEEP) & ~quiet
    return {"best": best, "quiet": quiet, "speaker": speaker, "hop_n": hop_n}


def trim(samples: np.ndarray, emb: np.ndarray, starts: np.ndarray, prints: np.ndarray) -> tuple[np.ndarray, dict]:
    """The command with only the speaker's stretches (decided on one-second windows), and what was done."""
    p = plan(samples, emb, starts, prints)
    return cut(samples, p["speaker"], p["quiet"], p["hop_n"])


def quiet_of(samples: np.ndarray, step_n: int) -> np.ndarray:
    n = int(np.ceil(len(samples) / step_n))
    e = np.array([np.mean(samples[i * step_n:(i + 1) * step_n] ** 2) for i in range(n)]) + 1e-12
    db = 10 * np.log10(e)
    return db < db.max() - QUIET_DB


def cut(samples: np.ndarray, sp: np.ndarray, quiet: np.ndarray, step_n: int) -> tuple[np.ndarray, dict]:
    """Keep the steps marked sp (padded), and quiet ones up to MAX_PAUSE in a row; drop the rest."""
    step_s = step_n / SAMPLE_RATE
    n = min(len(sp), len(quiet))
    sp, quiet = sp[:n], quiet[:n]
    info = {"speaker_s": round(float(sp.sum()) * step_s, 2), "in_s": round(len(samples) / SAMPLE_RATE, 2)}
    if sp.sum() * step_s < MIN_SPEAKER:
        info["note"] = "too little of the speaker; not cut"
        return samples, info
    pad = int(round(PAD / step_s))
    keep = sp.copy()
    for i in np.flatnonzero(sp):
        keep[max(0, i - pad): i + pad + 1] = True
    keep |= quiet  # quiet stays (shortened below), so words aren't run together
    last = int(np.flatnonzero(sp).max()) + pad + 1
    keep[last:] = False  # the command is over when the speaker stops
    out, run = [], 0
    max_q = int(round(MAX_PAUSE / step_s))
    for i in range(n):
        if not keep[i]:
            continue
        if quiet[i] and not sp[i]:
            run += 1
            if run > max_q:
                continue
        else:
            run = 0
        out.append(i)
    if not out:
        return samples, info | {"note": "nothing kept; not cut"}
    fade = int(FADE * SAMPLE_RATE)
    pieces, i = [], 0
    while i < len(out):
        j = i
        while j + 1 < len(out) and out[j + 1] == out[j] + 1:
            j += 1
        seg = samples[out[i] * step_n: (out[j] + 1) * step_n].copy()
        if len(seg) > 2 * fade:
            ramp = np.linspace(0, 1, fade, dtype=seg.dtype)
            if out[i] > 0:
                seg[:fade] *= ramp
            if (out[j] + 1) * step_n < len(samples):
                seg[-fade:] *= ramp[::-1]
        pieces.append(seg)
        i = j + 1
    y = np.concatenate(pieces)
    info.update(out_s=round(len(y) / SAMPLE_RATE, 2), cuts=len(pieces) - 1)
    return y, info


class Detector:
    """A trained frame detector (ONNX: frames, prints, mask -> logits): per 20 ms frame, is one of these people
    talking. Experimental, and not shipped: trimming uses the one-second windows above."""

    YES = 0.0  # logit that counts as talking
    SMOOTH = 5  # frames of median smoothing

    def __init__(self, path: str, threads: int = 2) -> None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self._s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def logits(self, h: np.ndarray, prints: np.ndarray) -> np.ndarray:
        """h: CAM++ frame features (512, T); prints (k <= 4, 512). Returns (T,) logits."""
        k = min(len(prints), 4)
        pr = np.zeros((1, 4, 512), np.float32)
        pr[0, :k] = prints[:k]
        mask = (np.arange(4) < k)[None]
        return self._s.run(None, {"frames": h[None].astype(np.float32), "prints": pr, "mask": mask})[0][0]

    def talking(self, h: np.ndarray, prints: np.ndarray) -> np.ndarray:
        y = self.logits(h, prints) > self.YES
        if self.SMOOTH > 1:
            r = self.SMOOTH // 2
            p = np.pad(y.astype(np.int8), r, mode="edge")
            y = np.array([np.median(p[i:i + self.SMOOTH]) > 0.5 for i in range(len(y))])
        return y


FILL_GAP = 0.4  # seconds: a shorter gap between the speaker's frames is theirs too (a word, a breath)
MIN_RUN = 0.25  # seconds: a shorter run of "speaker" frames alone is a speck, not speech


def tidy(sp: np.ndarray, step_s: float) -> np.ndarray:
    """Fill short gaps and drop short specks, so cuts fall between words rather than inside them."""
    sp = sp.copy()
    runs = lambda v: [(a, b) for a, b in zip(*[np.flatnonzero(np.diff(np.r_[0, v.astype(np.int8), 0]) == d) for d in (1, -1)])]
    idx = np.flatnonzero(sp)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= FILL_GAP / step_s:
            sp[a:b] = True
    for a, b in runs(sp):
        if (b - a) * step_s < MIN_RUN:
            sp[a:b] = False
    return sp


def trim_detected(samples: np.ndarray, h: np.ndarray, det: Detector, prints: np.ndarray) -> tuple[np.ndarray, dict]:
    """The command with only the speaker's stretches, decided per 20 ms frame by the detector."""
    sp = det.talking(h, prints)
    sp = tidy(sp, (len(samples) / len(sp)) / SAMPLE_RATE)
    step_n = len(samples) // len(sp)
    quiet = quiet_of(samples, step_n)
    return cut(samples, sp & ~quiet[: len(sp)], quiet, step_n)


def check_split(model_path: str, samples: np.ndarray, embedder) -> float:
    """Cosine between the split model's whole-command embedding and the full model's (should be 1)."""
    w = Windows(model_path)
    h = w._frames.run(None, {"fbank": fbank(samples)[None]})[0][0]
    e = w._head.run(None, {STATS_IN: _pool(h)[None].astype(np.float32)})[0][0]
    return float(normalize(e) @ embedder.embed(samples))
