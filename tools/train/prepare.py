"""Build 3D-Speaker training lists from openly licensed data.

usage: prepare.py RAW_DIR OUT_DIR [--musan-keep FILE] [--min-utts 8]

Writes into OUT_DIR:
  train.csv    ID,dur,path,start,stop,spk  (LibriSpeech train-*, plus any Common Voice prepared later)
  dev.csv      a few utterances per speaker, held out from train.csv, for checking EER
  musan.scp    noise list (only files kept by the MUSAN license check)
  rirs.scp     room impulse responses (RIRS_NOISES simulated + real)

Speaker labels carry the dataset ("ls-1234"), so sets can be mixed without clashes.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import random
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf


def duration(path: str) -> float:
    try:
        return round(sf.info(path).duration, 3)
    except Exception:
        return 0.0


def librispeech(raw: str) -> list[tuple[str, str, str]]:
    rows = []
    for part in sorted(glob.glob(os.path.join(raw, "LibriSpeech", "train-*"))):
        for path in glob.glob(os.path.join(part, "*", "*", "*.flac")):
            spk = os.path.basename(os.path.dirname(os.path.dirname(path)))
            rows.append((f"ls-{os.path.basename(path)[:-5]}", path, f"ls-{spk}"))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--musan-keep")
    ap.add_argument("--min-utts", type=int, default=8)
    ap.add_argument("--dev-per-spk", type=int, default=2)
    a = ap.parse_args()
    a.raw = os.path.abspath(a.raw)
    os.makedirs(a.out, exist_ok=True)

    rows = librispeech(a.raw)
    with ThreadPoolExecutor(16) as ex:
        durs = list(ex.map(duration, [p for _, p, _ in rows]))
    by_spk: dict[str, list] = {}
    for (uid, path, spk), d in zip(rows, durs):
        if d >= 2.0:
            by_spk.setdefault(spk, []).append((uid, d, path, spk))
    rng = random.Random(0)
    train, dev = [], []
    for spk, utts in sorted(by_spk.items()):
        if len(utts) < a.min_utts:
            continue
        rng.shuffle(utts)
        dev += utts[: a.dev_per_spk]
        train += utts[a.dev_per_spk:]
    for name, items in (("train.csv", train), ("dev.csv", dev)):
        with open(os.path.join(a.out, name), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ID", "dur", "path", "start", "stop", "spk"])
            for uid, d, path, spk in items:
                w.writerow([uid, d, path, 0, d, spk])

    keep = None
    if a.musan_keep:
        keep = {os.path.normpath(line.strip()) for line in open(a.musan_keep) if line.strip()}
    musan = []
    for path in glob.glob(os.path.join(a.raw, "musan", "*", "*", "*.wav")):
        rel = os.path.normpath(os.path.relpath(path, os.path.join(a.raw, "musan")))
        if keep is None or rel in keep:
            musan.append(path)
    rirs = glob.glob(os.path.join(a.raw, "RIRS_NOISES", "simulated_rirs", "*", "*", "*.wav"))
    rirs += glob.glob(os.path.join(a.raw, "RIRS_NOISES", "real_rirs_isotropic_noises", "*rir*.wav"))
    for name, items in (("musan.scp", musan), ("rirs.scp", rirs)):
        with open(os.path.join(a.out, name), "w") as f:
            for i, p in enumerate(sorted(items)):
                f.write(f"{name.split('.')[0]}-{i:06d} {p}\n")

    hours = sum(d for _, d, _, _ in train) / 3600
    print(f"speakers {len({r[3] for r in train})}, train utts {len(train)} ({hours:.0f} h), dev utts {len(dev)}, "
          f"musan {len(musan)}, rirs {len(rirs)}")


main()
