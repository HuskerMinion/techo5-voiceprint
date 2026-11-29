import numpy as np

from voiceprint.shadow import Cohort, Shadow
from voiceprint.store import Store


def unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_cohort_prefers_the_print_that_stands_apart(tmp_path):
    rng = np.random.default_rng(0)
    crowd = unit(rng.normal(size=16))
    cohort = np.stack([unit(crowd + 0.3 * rng.normal(size=16)) for _ in range(50)])
    np.save(tmp_path / "c.npy", cohort)
    store = Store(tmp_path / "p.json")
    alone = unit(rng.normal(size=16))
    store.enroll("Alex", [crowd])  # sounds like everybody
    store.enroll("Kim", [alone])
    # A clip halfway between scores the same raw cosine with both, but Kim's print is the rarer one.
    clip = unit(crowd + alone)
    n = Cohort(tmp_path / "c.npy", top=10).scores(clip, store)
    assert set(n) == {"Alex", "Kim"}
    assert n["Kim"] > n["Alex"]


def test_shadow_logs_its_own_naming(tmp_path, monkeypatch):
    v = unit(np.arange(1, 17, dtype=np.float32))

    class Fake:
        def __init__(self, *a, **k):
            pass

        def embed(self, x):
            return v if len(x) else None

    monkeypatch.setattr("voiceprint.shadow.Embedder", Fake)
    Store(tmp_path / "s.json").save()
    sh = Shadow(tmp_path / "new.onnx", tmp_path / "s.json", None)
    sh.store.enroll("Sam", [v])
    out = sh.score(np.ones(10, dtype=np.float32), 0.45)
    assert out["model"] == "new" and out["label"] == "Sam" and "norm" not in out
    assert sh.score(np.zeros(0, dtype=np.float32), 0.45)["note"] == "too short"


def test_name_by_norm():
    from voiceprint.shadow import name_by_norm

    assert name_by_norm({}) == "unknown"
    assert name_by_norm({"Kim": 3.1, "Alex": 2.9}) == "Kim"  # high enough on its own
    assert name_by_norm({"Kim": 2.2, "Alex": 0.1}) == "Kim"  # lower, but well ahead
    assert name_by_norm({"Kim": 2.2, "Alex": 1.0}) == "unknown"  # lower and not far enough ahead
    assert name_by_norm({"Kim": 2.9}) == "unknown"  # alone, it has to reach the threshold
    assert name_by_norm({"Kim": 3.0}) == "Kim"
