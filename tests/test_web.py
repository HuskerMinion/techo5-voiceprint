import base64
from types import SimpleNamespace

from aiohttp.test_utils import TestClient, TestServer

from voiceprint.enrollment import Enrollment
from voiceprint.store import Store
from voiceprint.web import make_app


async def _client(tmp_path, password="", ingress=False):
    st = Store(tmp_path / "v.json")
    app = make_app(st, Enrollment(st), {"kitchen": "Kitchen"}, None,
                   SimpleNamespace(web_password=password, ingress=ingress))
    c = TestClient(TestServer(app))
    await c.start_server()
    return c


def _auth(pw):
    return {"Authorization": "Basic " + base64.b64encode(f"voiceprint:{pw}".encode()).decode()}


async def test_the_page_is_open_without_a_password(tmp_path):
    c = await _client(tmp_path)
    r = await c.get("/api/state")
    assert r.status == 200 and (await r.json())["devices"] == [{"id": "kitchen", "name": "Kitchen"}]
    await c.close()


async def test_a_password_guards_every_page(tmp_path):
    c = await _client(tmp_path, "s3cret")
    assert (await c.get("/")).status == 401
    assert (await c.get("/api/state", headers=_auth("wrong"))).status == 401
    assert (await c.get("/api/state", headers=_auth("s3cret"))).status == 200
    await c.close()


async def test_as_an_app_only_the_ingress_proxy_reaches_the_page(tmp_path):
    c = await _client(tmp_path, ingress=True)
    r = await c.get("/api/state")  # from 127.0.0.1, not HA's ingress proxy
    assert r.status == 403
    await c.close()


def test_the_page_uses_relative_links():
    from voiceprint.web import PAGE
    assert 'fetch("/' not in PAGE and 'post("/' not in PAGE


def test_the_page_script_has_valid_js_escaping():
    import re
    import shutil
    import subprocess
    from voiceprint.web import PAGE

    assert r"assistant\'s" in PAGE
    if node := shutil.which("node"):
        m = re.search(r"<script>(.*?)</script>", PAGE, re.S)
        assert m is not None
        r = subprocess.run([node, "--check", "-"], input=m.group(1), text=True, capture_output=True)
        assert r.returncode == 0, r.stderr
