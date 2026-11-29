from voiceprint.devices import Change, DeviceWatcher

E = "assist_satellite.{}_assist_satellite".format


def watcher(*changes):
    w = DeviceWatcher("http://x", "t")
    for c in changes:
        w._add(Change(*c))
    return w


def test_a_device_that_moved_on_before_the_audio_ended_is_not_the_one():
    # The run from 2026-11-22 15:14Z: two Shows woke; the other one finished its own run first.
    start, stop = 100.0, 102.2
    w = watcher((98.9, E("other"), "idle", "listening"), (100.3, E("show"), "idle", "listening"),
                (100.7, E("other"), "listening", "processing"))
    g = w.guess(start, stop)
    assert g["guess"] == "show" and not g["tie"]


def test_one_device_is_enough_and_nothing_means_none():
    assert watcher((99.5, E("show"), "idle", "listening")).guess(100, 103)["guess"] == "show"
    assert watcher().guess(100, 103)["guess"] is None
    assert watcher((90.0, E("show"), "idle", "listening")).guess(100, 103)["guess"] is None


def test_a_tie_goes_to_the_closest_start():
    w = watcher((98.0, E("far"), "idle", "listening"), (99.8, E("near"), "idle", "listening"))
    g = w.guess(100, 103)
    assert g["guess"] == "near" and g["tie"]


def test_which_devices_have_screens():
    w = DeviceWatcher("http://x", "t")
    w.models = {"kitchen": "Echo Spot (rook)", "garage": "Echo Dot 2 (biscuit)", "input": "Echo Input (cupcake)"}
    assert w.has_screen("kitchen") and not w.has_screen("garage") and not w.has_screen("input")
    assert w.has_screen("never_seen")
