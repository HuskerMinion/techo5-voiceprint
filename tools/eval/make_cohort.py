"""Make an AS-norm cohort file for VoicePrint from embed_list.py output.

usage: make_cohort.py cohort.npz OUT.npy

cohort.npz holds embeddings of public clips (cohort.tsv: LibriSpeech and Common Voice training
speakers, made with the model the cohort is for). OUT.npy gets one unit vector per speaker, the
mean of that speaker's clips, the same cohort score.py uses.
"""

import sys

import numpy as np


def speaker(i: str) -> str:
    return "-".join(i.split("-")[:2]) if i.startswith("cv-") else i.split("-")[0] + i.split("-")[1]


def main() -> None:
    src, out = sys.argv[1:3]
    z = np.load(src)
    ids, emb = list(z["ids"]), z["emb"].astype(np.float32)
    spk = np.array([speaker(i) for i in ids])
    c = np.stack([emb[spk == s].mean(0) for s in sorted(set(spk))])
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    np.save(out, c.astype(np.float32))
    print(f"{len(c)} speakers -> {out}")


main()
