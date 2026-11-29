"""Embed many WAV clips and write one .npz (ids, embeddings, seconds).

usage: embed_clips.py model.onnx list.tsv out.npz
list.tsv: one clip per line, "<id>\t<path>". Clips too short to embed are skipped.
Runs on whatever machine holds the audio; only embeddings leave it.
"""

import sys
import wave

import numpy as np

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0])
from voiceprint.embed import SAMPLE_RATE, Embedder, pcm16_to_float  # noqa: E402


def main() -> None:
    model, listing, out = sys.argv[1:4]
    emb = Embedder(model, threads=2)
    ids, vecs, secs = [], [], []
    rows = [line.rstrip("\n").split("\t", 1) for line in open(listing) if "\t" in line]
    for n, (cid, path) in enumerate(rows, 1):
        try:
            with wave.open(path, "rb") as w:
                if w.getframerate() != SAMPLE_RATE or w.getsampwidth() != 2 or w.getnchannels() != 1:
                    continue
                x = pcm16_to_float(w.readframes(w.getnframes()))
        except (OSError, wave.Error):
            continue
        e = emb.embed(x)
        if e is not None:
            ids.append(cid)
            vecs.append(e)
            secs.append(len(x) / SAMPLE_RATE)
        if n % 200 == 0:
            print(f"{n}/{len(rows)}", flush=True)
    np.savez(out, ids=np.array(ids), emb=np.stack(vecs), secs=np.array(secs, dtype=np.float32))
    print(f"embedded {len(ids)} of {len(rows)}")


main()
