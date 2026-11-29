# VoicePrint

A TECHO5 add-on that knows who is speaking to your devices. It runs beside Home Assistant, not on the
Echo, and works with every TECHO5 device, Dots included.

When someone talks to a device, VoicePrint:

1. passes the audio, unchanged, to the speech-to-text you already use (faster-whisper or any other
   Wyoming speech-to-text), and returns its text;
2. compares the voice with the people you've enrolled; and
3. puts the name in a Home Assistant helper before the assistant answers, so "my calendar" or "remind me"
   can mean the person who asked.

Status: first release, used daily in one home with two adults and 23 voice devices.

VoicePrint names the speaker; it doesn't take other voices out of the command. With a TV talking over
someone, the speech-to-text still hears the TV (see "How well it works").

## What you need

- Home Assistant with the Wyoming integration, and TECHO5 devices on an Assist pipeline.
- A Wyoming speech-to-text server, such as faster-whisper.
- A machine for VoicePrint: the one running Home Assistant (as an app on Home Assistant OS), or any
  x86-64 or arm64 machine on your network with Docker. It uses about 140 MB of memory and a few tens of
  milliseconds of processor time per command.
- For the Docker route, a Home Assistant long-lived access token (your profile, Security, Long-lived
  access tokens). The app gets its access from Home Assistant.

## Install

### As a Home Assistant app (Home Assistant OS or Supervised)

1. **Settings > Apps > App store**, the three-dot menu, **Repositories**, and add
   `https://github.com/HuskerMinion/techo5-voiceprint`.
2. Install **VoicePrint**. In its configuration, set **Speech-to-text host** to your real speech-to-text
   (`core-whisper` for the Whisper app, the default) and start it.
3. Open **VoicePrint** in the sidebar, and go on with "Set it up" below.

(Home Assistant's Marketplace, which replaced HACS in 2026.11, carries integrations and cards, not apps;
apps install from the App store.)

### With Docker (any machine)

Copy `docker-compose.yml` to a folder on the machine, fill in its environment, then:

```sh
docker compose up -d
```

The image is `ghcr.io/huskerminion/voiceprint` (x86-64 and arm64), with its speaker model inside; nothing
is downloaded after that.

| Setting | What it is |
|---|---|
| `VOICEPRINT_STT_HOST` / `VOICEPRINT_STT_PORT` | Your real speech-to-text (Wyoming). |
| `VOICEPRINT_HA_URL` / `VOICEPRINT_HA_TOKEN` | Home Assistant's address and a long-lived access token. |
| `VOICEPRINT_WEB_PASSWORD` | A password for VoicePrint's page (user name `voiceprint`). Set one. |
| `VOICEPRINT_PORT` / `VOICEPRINT_WEB_PORT` | VoicePrint's Wyoming port (10301) and page (10302). |
| `VOICEPRINT_ADVERTISE` | The address Home Assistant should use for VoicePrint, if it guesses wrong. |
| `VOICEPRINT_THRESHOLD` | A fallback naming threshold (0.45); normally the normalized scores decide. |

Voiceprints and logs are kept in `./data`.

## Set it up

Open VoicePrint's page (the sidebar for the app, `http://<machine>:10302` for Docker) and go to **Set up
in Home Assistant**:

1. **Connect.** Adds VoicePrint to Home Assistant's Wyoming integration.
2. **Spoken replies and speaker helpers.** Creates the automation that speaks VoicePrint's replies during
   enrollment, and the helpers `input_text.voiceprint_last_speaker` and `input_text.voiceprint_last_device`.
3. **Pipelines.** Makes a VoicePrint copy of a pipeline: the same pipeline, with VoicePrint as its
   speech-to-text.
4. **Devices.** Switches a device's assistant to the VoicePrint copy, or back. Switching back is the undo.
5. **Tell the assistant.** Add the line the page shows to your conversation agent's instructions, so "I",
   "me" and "my" mean the person speaking.

## Enroll people

On any device that uses VoicePrint, say the wake word and **"learn my voice"**, or "learn my voice, my
name is Sam". The device says a short sentence and listens; repeat it. On a Show the sentence also stays
on the screen. There are eight sentences on a device with a screen, and twelve shorter ones on a Dot.
Say "stop" to end it. You can also start from VoicePrint's page.

While someone enrolls, VoicePrint lengthens that device's End of speech pause, so a breath between words
doesn't cut them off, and puts it back afterward.

A voice can update an existing name only if VoicePrint already recognizes it as that person.

## Who each device answers

Every device answers everyone. On VoicePrint's page, **Who each device answers** can set a device to some
of the people enrolled; anyone else, or a voice VoicePrint can't name, hears "Sorry, I only answer certain
people here" instead of the assistant. "Learn my voice" always works there. A device limited this way also
refuses a household member on the rare command VoicePrint can't name, so it suits a device where that's
acceptable.

## Privacy

- Audio is held in memory for the one command and then dropped. VoicePrint keeps no recordings.
- A voiceprint is a list of numbers made from someone's voice. It's kept in `data/voiceprints.json` on your
  machine and goes nowhere else.
- `data/commands.jsonl` logs each command's speaker, scores, timing and text. Enrollment takes are logged
  with the sentence that was heard, which is VoicePrint's own text; a refused command's text isn't kept.
- Nothing is sent anywhere but your own speech-to-text and Home Assistant. The model runtime's built-in
  telemetry (onnxruntime's) is switched off before it can start.
- Everyone in the home should know VoicePrint is on, and be asked before they're enrolled.

## How well it works

Treat the name as a convenience, not as security: anyone can still talk to the device.

**Naming.** VoicePrint compares each command's voice with the enrolled voiceprints, normalized against
1,500 public speakers so that a voice close to many people counts for less, and names someone only when
the match is clear. Otherwise the speaker is "unknown".

| Test | Result |
|---|---|
| A home's own wake word calls, two adults, enrolled on the devices (70 calls, each left out of its own voiceprint) | 83% named, all correctly; 17% unknown; none wrong |
| Public strangers (4,620 clips, LibriSpeech and Common Voice) | 0.9% given a name |
| Daily use in that home, 307 commands over three days | 83% named; the rest unknown (a third of those from one device) |
| Speaker model on its own: equal error rate, LibriSpeech / Common Voice | 1.1% / 3.2% |

**Speed.** The voice check runs while the speech-to-text works on the same audio, so the command isn't
held up by it; the measured delay VoicePrint adds after the speech-to-text answers is about 0.1 ms.

| Machine | Voice check, 3 s / 5 s / 8 s command | Memory |
|---|---|---|
| Intel Core i5-11600K (x86-64), 2 threads | about 66 ms for 8 s | 143 MB |
| AMD Ryzen 9 9950X3D (x86-64), 2 threads | about 41 ms for 8 s | 116 MB |
| Apple M2 (arm64), 2 threads | 27 / 44 / 69 ms | |
| Apple M2 (arm64), 4 threads | 18 / 27 / 43 ms | |

Not measured yet: a Raspberry Pi. Expect it to be a few times slower than the M2, still mostly hidden
behind the speech-to-text.

**Noise and other voices.** VoicePrint doesn't change what the speech-to-text hears. In simulated rooms
with a TV talking over the speaker, Whisper got about half the words wrong, with or without VoicePrint.
Cutting the other voices out (trimming) is in the code, off, until it stops costing words under music.

## Licenses

VoicePrint is MIT licensed. The speaker model is CAM++ from Alibaba's 3D-Speaker project, Apache 2.0;
see [MODELS.md](MODELS.md) and [NOTICE](NOTICE), including what it was trained on.
