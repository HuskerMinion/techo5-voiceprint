"""Send a 16 kHz WAV to a Wyoming STT server, the way Home Assistant does, and time it.

usage: try_stt.py host:port clip.wav [clip.wav ...]
Chunks are sent at real time (as a device streams), so the timing reflects a live command.
"""

import asyncio
import sys
import time
import wave

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient

CHUNK = 1024  # samples, as HA's pipeline sends


async def one(host: str, port: int, path: str, realtime: bool) -> None:
    with wave.open(path, "rb") as w:
        rate, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
        pcm = w.readframes(w.getnframes())
    async with AsyncTcpClient(host, port) as c:
        await c.write_event(Transcribe(language="en").event())
        await c.write_event(AudioStart(rate, width, ch).event())
        step = CHUNK * width * ch
        for i in range(0, len(pcm), step):
            await c.write_event(AudioChunk(rate, width, ch, pcm[i:i + step]).event())
            if realtime:
                await asyncio.sleep(CHUNK / rate)
        t0 = time.monotonic()
        await c.write_event(AudioStop().event())
        while True:
            ev = await c.read_event()
            if ev is None:
                print(f"{path}: connection closed, no transcript")
                return
            if Transcript.is_type(ev.type):
                ms = (time.monotonic() - t0) * 1000
                print(f"{ms:7.1f} ms  {Transcript.from_event(ev).text!r}  ({path.rsplit('/', 1)[-1]})")
                return


async def main() -> None:
    host, port = sys.argv[1].rsplit(":", 1)
    realtime = "--fast" not in sys.argv
    for p in [a for a in sys.argv[2:] if not a.startswith("--")]:
        await one(host, int(port), p, realtime)


asyncio.run(main())
