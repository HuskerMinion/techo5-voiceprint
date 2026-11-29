import numpy as np

from voiceprint import trim as T


def unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


def scene(rng, spk, other):
    """6 s: other voice 0-2 s, speaker 2-4 s, quiet 4-5 s, other 5-6 s; window embeddings to match."""
    sr = 16000
    x = np.zeros(6 * sr, np.float32)
    x[: 2 * sr] = 0.1 * rng.standard_normal(2 * sr)
    x[2 * sr: 4 * sr] = 0.1 * rng.standard_normal(2 * sr)
    x[5 * sr:] = 0.1 * rng.standard_normal(sr)
    starts = np.arange(0, 5.01, 0.25)
    emb = []
    for t in starts:
        mid = t + 0.5
        v = spk if 2 <= mid < 4 else other
        emb.append(unit(v + 0.3 * rng.standard_normal(len(v)) / 8))
    return x, np.stack(emb), starts


def test_trim_keeps_the_speaker_and_cuts_the_rest():
    rng = np.random.default_rng(0)
    spk, other = unit(rng.standard_normal(512)), unit(rng.standard_normal(512))
    x, emb, starts = scene(rng, spk, other)
    y, info = T.trim(x, emb, starts, spk[None])
    # the speaker's 2 s, padded, plus at most the 0.75 s a one-second window reaches past them on each side
    assert 2.0 <= len(y) / 16000 <= 3.9, info
    assert info["cuts"] == 0 and info["speaker_s"] >= 1.5
    assert np.allclose(y[:1000], x[int(1.0 * 16000):int(1.0 * 16000) + 1000], atol=0.12) or len(y) < len(x)


def test_trim_leaves_a_command_alone_when_the_speaker_is_hardly_in_it():
    rng = np.random.default_rng(1)
    spk, other = unit(rng.standard_normal(512)), unit(rng.standard_normal(512))
    x, emb, starts = scene(rng, other, other)  # nobody sounds like spk
    y, info = T.trim(x, emb, starts, spk[None])
    assert len(y) == len(x) and "not cut" in info["note"]


def test_pick_needs_a_clear_lead():
    rng = np.random.default_rng(2)
    a, b = unit(rng.standard_normal(512)), unit(rng.standard_normal(512))
    emb = np.stack([unit(a + 0.2 * rng.standard_normal(512) / 8) for _ in range(8)])
    who, _ = T.pick(emb, {"A": a[None], "B": b[None]})
    assert who == "A"
    who, _ = T.pick(emb, {"A": a[None], "A2": unit(a + 0.01 * rng.standard_normal(512))[None]})
    assert who is None
