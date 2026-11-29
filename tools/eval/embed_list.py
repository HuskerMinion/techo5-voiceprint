"""Embed the clips in a list and write one .npz (ids, emb, secs). Only embeddings leave the machine.

usage: embed_list.py model.onnx list.tsv out.npz [--threads N]
list.tsv: "<id>\t<path>" per line. WAV is read with the standard library; other formats need soundfile.
Clips that aren't 16 kHz mono, or are too short, are skipped.
"""
import argparse
import sys
import wave

import numpy as np

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from voiceprint.embed import SAMPLE_RATE, Embedder, pcm16_to_float  # noqa: E402


def load(path: str):
    if path.endswith(".wav"):
        with wave.open(path, "rb") as w:
            if w.getframerate() != SAMPLE_RATE or w.getsampwidth() != 2 or w.getnchannels() != 1:
                return None
            return pcm16_to_float(w.readframes(w.getnframes()))
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x[:, 0] if sr == SAMPLE_RATE else None


ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("listing")
ap.add_argument("out")
ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
emb = Embedder(a.model, threads=a.threads)
ids, vecs, secs = [], [], []
rows = [line.rstrip("\n").split("\t", 1) for line in open(a.listing) if "\t" in line]
for cid, path in rows:
    try:
        x = load(path)
    except Exception:
        continue
    if x is None:
        continue
    e = emb.embed(x)
    if e is not None:
        ids.append(cid)
        vecs.append(e)
        secs.append(len(x) / SAMPLE_RATE)
np.savez(a.out, ids=np.array(ids), emb=np.stack(vecs), secs=np.array(secs, dtype=np.float32))
print(f"embedded {len(ids)} of {len(rows)}")
