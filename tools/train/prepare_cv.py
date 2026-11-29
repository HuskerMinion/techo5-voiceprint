"""Common Voice (CC0) for speaker-embedding training.

usage: prepare_cv.py CV_DIR OUT_AUDIO OUT_LISTS [--min 8] [--max 50] [--workers 16]

CV_DIR is the unpacked corpus folder holding validated.tsv and clips/. Keeps validated clips of speakers
with at least --min of them, at most --max each (chosen at random). Converts them to 16 kHz mono FLAC in
OUT_AUDIO, and writes cv_train.csv and cv_dev.csv (two clips per speaker held out) in OUT_LISTS.

Speakers are labeled cv-000001 and so on, a running number. Common Voice's client ids are only used to
group clips, and are not written anywhere. The dataset's terms forbid trying to identify speakers; nothing
here does.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import soxr

csv.field_size_limit(1 << 24)


def convert(job: tuple[str, str]) -> float:
    src, dst = job
    if os.path.exists(dst):
        try:
            return sf.info(dst).duration
        except Exception:
            pass
    try:
        data, sr = sf.read(src, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if sr != 16000:
            mono = soxr.resample(mono, sr, 16000)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp.flac"
        sf.write(tmp, np.clip(mono, -1, 1), 16000, format="FLAC", subtype="PCM_16")
        os.replace(tmp, dst)
        return len(mono) / 16000
    except Exception:
        return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cv_dir")
    ap.add_argument("out_audio")
    ap.add_argument("out_lists")
    ap.add_argument("--min", type=int, default=8)
    ap.add_argument("--max", type=int, default=50)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    a.out_audio = os.path.abspath(a.out_audio)

    by_client: dict[str, list[str]] = defaultdict(list)
    with open(os.path.join(a.cv_dir, "validated.tsv"), newline="") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            by_client[row["client_id"]].append(row["path"])
    rng = random.Random(0)
    clients = sorted(c for c, clips in by_client.items() if len(clips) >= a.min)
    jobs, meta = [], []
    for n, client in enumerate(clients, 1):
        spk = f"cv-{n:06d}"
        clips = sorted(by_client[client])
        rng.shuffle(clips)
        for clip in clips[: a.max]:
            uid = f"{spk}-{os.path.splitext(clip)[0][-12:]}"
            dst = os.path.join(a.out_audio, spk, uid + ".flac")
            jobs.append((os.path.join(a.cv_dir, "clips", clip), dst))
            meta.append((uid, dst, spk))
    del by_client, clients
    print(f"{len({m[2] for m in meta})} speakers, {len(jobs)} clips to convert", flush=True)

    durs = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, d in enumerate(ex.map(convert, jobs, chunksize=64), 1):
            durs.append(d)
            if i % 50000 == 0:
                print(f"{i}/{len(jobs)}", flush=True)

    per_spk: dict[str, list] = defaultdict(list)
    for (uid, path, spk), d in zip(meta, durs):
        if d >= 1.5:
            per_spk[spk].append((uid, round(d, 3), path, spk))
    train, dev = [], []
    for spk, utts in per_spk.items():
        if len(utts) < a.min:
            continue
        dev += utts[:2]
        train += utts[2:]
    os.makedirs(a.out_lists, exist_ok=True)
    for name, items in (("cv_train.csv", train), ("cv_dev.csv", dev)):
        with open(os.path.join(a.out_lists, name), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ID", "dur", "path", "start", "stop", "spk"])
            for uid, d, path, spk in items:
                w.writerow([uid, d, path, 0, d, spk])
    hours = sum(u[1] for u in train) / 3600
    print(f"done: {len({u[3] for u in train})} speakers, {len(train)} train clips ({hours:.0f} h), {len(dev)} dev")


main()
