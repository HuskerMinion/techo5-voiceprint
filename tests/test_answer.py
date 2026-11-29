from types import SimpleNamespace

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from voiceprint.answer import Answer
from voiceprint.enrollment import Enrollment
from voiceprint.store import Store
from voiceprint.web import make_app


def test_every_device_answers_everyone_by_default(tmp_path):
    a = Answer(tmp_path / "answer.json")
    assert a.allows("kitchen", "Alex") and a.allows("kitchen", "unknown")


def test_a_device_set_to_some_people_refuses_the_rest_and_unknown_voices(tmp_path):
    a = Answer(tmp_path / "answer.json")
    a.set("kitchen", ["Alex"])
    assert a.allows("kitchen", "Alex")
    assert not a.allows("kitchen", "Kim") and not a.allows("kitchen", "unknown") and not a.allows("kitchen", None)
    assert a.allows("garage", "Kim")
    assert Answer(tmp_path / "answer.json").only("kitchen") == ["Alex"]  # kept across restarts
    a.set("kitchen", None)
    assert a.allows("kitchen", "Kim")


def test_removing_a_person_takes_them_off_lists_without_opening_a_device_up(tmp_path):
    a = Answer(tmp_path / "answer.json")
    a.set("kitchen", ["Alex", "Kim"])
    a.set("office", ["Kim"])
    a.forget("Kim")
    assert a.only("kitchen") == ["Alex"] and a.only("office") == ["Kim"]


async def test_the_page_sets_who_a_device_answers(tmp_path):
    st = Store(tmp_path / "v.json")
    v = np.ones(512, np.float32) / np.sqrt(512)
    st.enroll("Alex", [v]); st.enroll("Kim", [v])
    a = Answer(tmp_path / "answer.json")
    app = make_app(st, Enrollment(st), {"kitchen": "Kitchen"}, None, SimpleNamespace(web_password=""), None, a)
    c = TestClient(TestServer(app))
    await c.start_server()
    r = await c.post("/api/answer", json={"device": "kitchen", "people": ["Alex"]})
    assert r.status == 200 and a.only("kitchen") == ["Alex"]
    r = await c.post("/api/answer", json={"device": "kitchen", "people": ["Alex", "Kim"]})
    assert a.only("kitchen") is None  # everyone chosen: everyone, including people enrolled later
    assert (await c.post("/api/answer", json={"device": "nowhere", "people": ["Alex"]})).status == 400
    await c.close()
