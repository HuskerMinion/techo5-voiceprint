import json

from voiceprint.settings import load, normalize_url


def test_defaults_then_options_then_env_then_flags(tmp_path):
    opts = tmp_path / "options.json"
    opts.write_text(json.dumps({"stt_host": "whisper.local", "threshold": 0.5, "publish": False}))
    s = load({"port": 10401}, options_path=str(opts), env={"VOICEPRINT_THRESHOLD": "0.6", "VOICEPRINT_PUBLISH": "yes"})
    assert s.stt_host == "whisper.local" and s.stt_port == 10300
    assert s.threshold == 0.6 and s.publish is True and s.port == 10401


def test_an_add_on_gets_home_assistant_from_the_supervisor(tmp_path):
    s = load(options_path=str(tmp_path / "none.json"), env={"SUPERVISOR_TOKEN": "abc"})
    assert s.ha_url == "http://supervisor/core" and s.ha_token == "abc" and s.ingress and s.ha


def test_home_assistant_urls_are_completed():
    assert normalize_url("10.0.0.5") == "http://10.0.0.5:8123"
    assert normalize_url("https://ha.example.org/") == "https://ha.example.org"
    assert normalize_url("http://ha.local:8123") == "http://ha.local:8123"
