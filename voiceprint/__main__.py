"""VoicePrint command line.

  python -m voiceprint serve  --model M --data D --upstream tcp://host:10300 [--port 10301]
  python -m voiceprint enroll --model M --data D --label A clip1.wav clip2.wav ...
  python -m voiceprint score  --model M --data D clip.wav ...
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import wave
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from wyoming.server import AsyncServer

from .embed import SAMPLE_RATE, Embedder, pcm16_to_float
from .proxy import Config, handler_factory
from .store import Store


def read_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        if w.getframerate() != SAMPLE_RATE or w.getsampwidth() != 2:
            raise SystemExit(f"{path}: need 16 kHz 16-bit WAV")
        pcm = w.readframes(w.getnframes())
        if w.getnchannels() > 1:
            a = np.frombuffer(pcm, dtype="<i2").reshape(-1, w.getnchannels())[:, 0]
            pcm = a.tobytes()
    return pcm16_to_float(pcm)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="voiceprint")
    ap.add_argument("cmd", choices=["serve", "enroll", "score"])
    ap.add_argument("--model", help="CAM++ ONNX file")
    ap.add_argument("--data", help="data directory (voiceprints, logs); outside any repo")
    ap.add_argument("--upstream", help="real STT, e.g. tcp://host:10300")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--web-port", type=int, help="web page for people and enrollment (0 = off)")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--ha", help="file with ha_url= and ha_token= lines")
    ap.add_argument("--publish", action="store_true", default=None, help="keep the speaker helpers in HA set")
    ap.add_argument("--cohort", help="AS-norm cohort .npy for the live model; with it, normalized scores name the speaker")
    ap.add_argument("--shadow-model", help="a second model scored alongside, logged only")
    ap.add_argument("--shadow-cohort", help="AS-norm cohort .npy for the shadow model")
    ap.add_argument("--trim", action="store_true", default=None,
                    help="cut each command to the named speaker's words before the STT")
    ap.add_argument("--label")
    ap.add_argument("--device-key", default=None, help="enroll: which print to set (a device name, or default 'clips')")
    ap.add_argument("files", nargs="*")
    a = ap.parse_args(argv)

    from .settings import load, read_ha_file
    over = {k: v for k, v in {"model": a.model, "data": a.data, "host": a.host, "port": a.port,
                              "web_port": a.web_port, "threshold": a.threshold, "threads": a.threads,
                              "publish": a.publish, "cohort": a.cohort, "shadow_model": a.shadow_model,
                              "shadow_cohort": a.shadow_cohort, "trim": a.trim}.items() if v is not None}
    if a.upstream:
        u = urlparse(a.upstream if "://" in a.upstream else "tcp://" + a.upstream)
        over.update(stt_host=u.hostname, stt_port=u.port or 10300)
    if a.ha:
        over.update(read_ha_file(a.ha))
    st = load(over)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    data = Path(st.data)
    data.mkdir(parents=True, exist_ok=True)
    emb = Embedder(st.model, threads=st.threads)
    store = Store(data / "voiceprints.json")

    if a.cmd == "enroll":
        if not a.label or not a.files:
            raise SystemExit("enroll needs --label and WAV files")
        vecs = [e for e in (emb.embed(read_wav(f)) for f in a.files) if e is not None]
        if not vecs:
            raise SystemExit("no usable clips")
        store.enroll(a.label, vecs, source=f"{len(vecs)} clips", device=a.device_key)
        store.save()
        print(f"enrolled {a.label} from {len(vecs)} clips")
        return

    from .shadow import Cohort, Shadow, name_by_norm
    cohort = None
    if st.cohort and Path(st.cohort).exists():
        cohort = Cohort(st.cohort)
    elif st.cohort:
        logging.getLogger("voiceprint").warning("no cohort at %s: naming by raw scores", st.cohort)

    if a.cmd == "score":
        for f in a.files:
            e = emb.embed(read_wav(f))
            m = store.match(e, st.threshold) if e is not None else None
            out = {"file": f, "speaker": m and m.label, "scores": m and m.scores}
            if m and cohort is not None:
                out["norm"] = cohort.scores(e, store)
                out["speaker"] = name_by_norm(out["norm"])
            print(json.dumps(out))
        return

    if not st.stt_host:
        raise SystemExit("serve needs the real speech-to-text: stt_host (option, VOICEPRINT_STT_HOST or --upstream)")
    cfg = Config(
        upstream_host=st.stt_host, upstream_port=st.stt_port, embedder=emb, store=store,
        threshold=st.threshold, log_path=data / "commands.jsonl",
    )
    cfg.cohort = cohort
    from .answer import Answer
    cfg.answer = Answer(data / "answer.json")
    if st.trim:
        from .trim import Windows
        cfg.windows = Windows(st.model, threads=st.threads)
        logging.getLogger("voiceprint").info("trimming on")
    if st.shadow_model:
        cfg.shadow = Shadow(st.shadow_model, data / "voiceprints-shadow.json", st.shadow_cohort or None, st.threads)
        logging.getLogger("voiceprint").info("shadow model %s, %d people", cfg.shadow.name, len(cfg.shadow.store.people))
    watcher = None
    if st.ha:
        from .devices import DeviceWatcher
        watcher = DeviceWatcher(st.ha_url, st.ha_token)
        watcher.start()
        cfg.device_guess = watcher.guess
        if st.publish:
            from .publish import Publisher
            cfg.publish = Publisher(st.ha_url, st.ha_token, watcher.known)
            from .conduct import Conductor
            cfg.conductor = Conductor(st.ha_url, st.ha_token, watcher.wait_idle, data, watcher.has_screen,
                                      watcher.pause_entity)
    else:
        logging.getLogger("voiceprint").warning("no Home Assistant address/token: speaker only, no device matching")
    from .enrollment import Enrollment
    cfg.enrollment = Enrollment(store, st.threshold, watcher.has_screen if watcher else None)
    server = AsyncServer.from_uri(f"tcp://{st.host}:{st.port}")
    log = logging.getLogger("voiceprint")
    log.info("listening on %s:%s -> %s:%s%s", st.host, st.port, st.stt_host, st.stt_port,
             " (add-on)" if st.ingress else "")

    async def run() -> None:
        if cfg.publish is not None:
            loop = asyncio.get_running_loop()
            watcher.on_listening = lambda dev: asyncio.run_coroutine_threadsafe(cfg.publish.forget(), loop)
        if cfg.conductor is not None:
            await cfg.conductor.restore_all()  # a session cut short by a restart

            async def sweep() -> None:
                while True:
                    await asyncio.sleep(30)
                    for dev in cfg.enrollment.expired():
                        from .enrollment import Action
                        await cfg.conductor.carry_out(dev, Action(reply="", ended=True))
            asyncio.get_running_loop().create_task(sweep())
        if st.web_port and watcher is not None:
            from aiohttp import web as aioweb
            from .web import make_app
            from .hass import Hass
            from .setup import Setup
            advertise = st.advertise
            if st.ingress and not advertise:  # an app: HA reaches it by its hostname on the internal network
                from .hass import app_hostname
                advertise = await app_hostname(st.ha_token)
            setup = Setup(Hass(st.ha_url, st.ha_token), st.port, advertise)
            runner = aioweb.AppRunner(make_app(store, cfg.enrollment, watcher.known, cfg.conductor, st, setup,
                                               cfg.answer),
                                      access_log=None)
            await runner.setup()
            await aioweb.TCPSite(runner, st.host, st.web_port).start()
            log.info("web page on port %s", st.web_port)
        await server.run(handler_factory(cfg))

    asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
