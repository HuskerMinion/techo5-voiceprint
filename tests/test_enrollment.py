import numpy as np

from voiceprint.embed import normalize
from voiceprint.enrollment import SENTENCES, Enrollment, name_in, wants_to_enroll
from voiceprint.store import Store


def voice(seed, jitter=0.0, rng=np.random.default_rng(1)):
    base = np.random.default_rng(seed).standard_normal(512)
    return normalize((base + jitter * rng.standard_normal(512)).astype(np.float32))


def repeat_all(en, dev, seed=7):
    acts = []
    for s in SENTENCES:
        acts.append(en.handle(dev, voice(seed, 0.5), s, 3.0, "unknown"))
    return acts


def test_by_voice_with_a_name_and_eight_good_repeats(tmp_path):
    st = Store(tmp_path / "v.json")
    en = Enrollment(st)
    a = en.handle("kitchen", voice(7), "learn my voice, my name is Sam", 2.5, "unknown")
    assert a.started and "Sam" in a.reply and a.ask == SENTENCES[0]
    acts = repeat_all(en, "kitchen")
    assert [x.reply for x in acts[:-1]] == ["Got it."] * (len(SENTENCES) - 1)
    assert acts[-1].ended and "Sam" in acts[-1].reply and acts[-1].ask is None
    assert en.active("kitchen") is None and en.last["kitchen"]["note"] == "saved"
    assert st.match(voice(7, 0.5), 0.45).label == "Sam"


def test_asks_for_a_name_when_none_is_given_and_nobody_is_recognized(tmp_path):
    en = Enrollment(Store(tmp_path / "v.json"))
    a = en.handle("kitchen", voice(7), "Hey, learn my voice please", 2.0, "unknown")
    assert a.ask == "What's your name?" and a.started
    a = en.handle("kitchen", voice(7), "It's Robin.", 1.0, "unknown")
    assert "Robin" in a.reply and a.ask == SENTENCES[0]


def test_a_recognized_speaker_reenrolls_without_naming_themselves(tmp_path):
    st = Store(tmp_path / "v.json")
    st.enroll("Alex", [voice(7)])
    en = Enrollment(st)
    a = en.handle("kitchen", voice(7), "learn my voice", 2.0, "Alex")
    assert "Alex" in a.reply and a.ask == SENTENCES[0]


def test_nobody_can_take_over_someone_elses_name(tmp_path):
    st = Store(tmp_path / "v.json")
    st.enroll("Alex", [voice(7)])
    en = Enrollment(st)
    a = en.handle("kitchen", voice(9), "learn my voice, my name is Alex", 2.0, "Kim")
    assert a.ended and a.ask is None and "only Alex" in a.reply
    assert en.active("kitchen") is None


def test_misses_ask_again_and_three_in_a_row_give_up(tmp_path):
    en = Enrollment(Store(tmp_path / "v.json"))
    en.start("Sam", "kitchen")
    a = en.handle("kitchen", voice(7), "turn on the lights", 2.0, "unknown")
    assert a.reply == "Once more." and a.ask == SENTENCES[0]
    en.handle("kitchen", None, "", 0.3, "unknown")
    a = en.handle("kitchen", voice(7), SENTENCES[0], 0.5, "unknown")
    assert a.ended and en.active("kitchen") is None


def test_a_different_voice_midway_is_refused(tmp_path):
    en = Enrollment(Store(tmp_path / "v.json"))
    en.start("Sam", "kitchen")
    assert en.handle("kitchen", voice(7), SENTENCES[0], 3.0, "unknown").reply == "Got it."
    assert en.handle("kitchen", voice(8), SENTENCES[1], 3.0, "unknown").reply == "Once more."


def test_stop_ends_it_and_other_devices_are_left_alone(tmp_path):
    en = Enrollment(Store(tmp_path / "v.json"))
    en.start("Sam", "kitchen")
    assert en.handle("bathroom", voice(7), SENTENCES[0], 3.0, "unknown") is None
    a = en.handle("kitchen", voice(7), "Stop.", 0.8, "unknown")
    assert a.ended and en.active("kitchen") is None


def test_ordinary_commands_are_not_enrollment():
    assert not wants_to_enroll("what's the weather")
    assert wants_to_enroll("Hey, could you learn my voice?")
    assert name_in("learn my voice, my name is kim") == "Kim"
    assert name_in("um, Robin", alone=True) == "Robin"
    assert name_in("turn on the lights", alone=True) is None


def test_old_store_format_still_loads(tmp_path):
    p = tmp_path / "v.json"
    p.write_text('{"S1": {"embedding": %s, "clips": 1, "source": "x"}}' % list(map(float, voice(3))))
    assert Store(p).match(voice(3), 0.45).label == "S1"


def test_a_clear_lead_names_the_speaker_below_the_threshold(tmp_path):
    st = Store(tmp_path / "v.json")
    a, b = voice(1), voice(2)
    st.enroll("A", [a]); st.enroll("B", [b])
    near_a = normalize(a * 0.4 + 0.9 * voice(50))
    m = st.match(near_a, 0.45)
    assert m.label == "A" and m.score < 0.45
    assert st.match(voice(60), 0.45).label == "unknown"


def test_every_sentence_goes_on_the_screen(tmp_path):
    en = Enrollment(Store(tmp_path / "v.json"))
    a = en.start("Sam", "kitchen")
    assert a.show == ("Repeat after me (1 of 8)", SENTENCES[0])
    a = en.handle("kitchen", voice(7), SENTENCES[0], 3.0, "unknown")
    assert a.show == ("Repeat after me (2 of 8)", SENTENCES[1])
    a = en.handle("kitchen", voice(7), "something else", 3.0, "unknown")
    assert a.show == ("Repeat after me (2 of 8)", SENTENCES[1])


def test_a_device_without_a_screen_gets_short_phrases_and_no_cards(tmp_path):
    from voiceprint.enrollment import SHORT_SENTENCES
    en = Enrollment(Store(tmp_path / "v.json"), has_screen=lambda d: d != "dot")
    a = en.handle("dot", voice(7), "learn my voice, my name is Sam", 2.0, "unknown")
    assert a.ask == SHORT_SENTENCES[0] and a.show is None
    acts = [en.handle("dot", voice(7, 0.5), p, 1.5, "unknown") for p in SHORT_SENTENCES]
    assert all(x.show is None for x in acts[:-1]) and acts[-1].ended
    assert en.start("Sam", "show").show[1] == SENTENCES[0]


def test_a_stranger_with_a_small_lead_stays_unknown(tmp_path):
    # From a real check: an unknown speaker scored 0.26 for one person and 0.15 for the other.
    st = Store(tmp_path / "v.json")
    a, b = voice(1), voice(2)
    st.enroll("A", [a]); st.enroll("B", [b])
    stranger = normalize(a * 0.26 + 0.965 * voice(70))
    assert st.match(stranger, 0.45).label == "unknown"
