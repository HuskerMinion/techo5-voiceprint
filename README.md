# VoicePrint

VoicePrint knows who is talking to your TECHO5 devices. Then "my calendar" or "remind me" can mean
the person who asked.

It runs beside Home Assistant, not on the Echo. So it works with every TECHO5 device, Dots included.

Here's what happens on each command. VoicePrint passes the audio, unchanged, to the speech-to-text you
already use. That can be faster-whisper or any other Wyoming speech-to-text. While that works,
VoicePrint compares the voice with the people you've enrolled. It puts the name in a Home Assistant
helper before the assistant answers.

This is a first release. I use it every day at home, with two adults and 23 voice devices.

One limit up front: VoicePrint names the speaker, but it doesn't take other voices out of the command.
If a TV is talking over someone, the speech-to-text still hears the TV. "How well it works" below has
the numbers.

## What you need

- Home Assistant with the Wyoming integration, and TECHO5 devices on an Assist pipeline.
- A Wyoming speech-to-text server, such as faster-whisper.
- A machine to run VoicePrint. The easy one is your Home Assistant OS box, as an app. Any x86-64 or
  arm64 machine on your network with Docker works too. It uses about 140 MB of memory and a few tens
  of milliseconds of processor time per command.
- For Docker only, a Home Assistant long-lived access token. You make one in your profile, under
  Security, Long-lived access tokens. The app doesn't need one.

## Install

### As a Home Assistant app (Home Assistant OS or Supervised)

1. Go to **Settings > Apps > App store**. Open the three-dot menu, pick **Repositories** and add
   `https://github.com/HuskerMinion/techo5-voiceprint`.
2. Install **VoicePrint**. Set **Speech-to-text host** to your real speech-to-text and start it. The
   default, `core-whisper`, is right if you use the Whisper app.
3. Open **VoicePrint** in the sidebar and go on to "Set it up" below.

Looking for it in HACS? Home Assistant's Marketplace replaced HACS in 2026.11. It carries integrations,
cards, themes and templates, but not apps. Apps install from the App store.

### With Docker (any machine)

Copy `docker-compose.yml` to a folder on the machine and fill in its environment. Then run:

```sh
docker compose up -d
```

The image is `ghcr.io/huskerminion/voiceprint`, for x86-64 and arm64. The speaker model is inside, so
nothing downloads after that. Voiceprints and logs are kept in `./data`.

| Setting | What it is |
|---|---|
| `VOICEPRINT_STT_HOST` / `VOICEPRINT_STT_PORT` | Your real speech-to-text (Wyoming). |
| `VOICEPRINT_HA_URL` / `VOICEPRINT_HA_TOKEN` | Home Assistant's address and a long-lived access token. |
| `VOICEPRINT_WEB_PASSWORD` | A password for VoicePrint's page. The user name is `voiceprint`. Set one. |
| `VOICEPRINT_PORT` / `VOICEPRINT_WEB_PORT` | VoicePrint's Wyoming port, 10301, and its page, 10302. |
| `VOICEPRINT_ADVERTISE` | The address Home Assistant should use for VoicePrint, if it guesses wrong. |
| `VOICEPRINT_THRESHOLD` | A fallback naming threshold, 0.45. Normally the normalized scores decide. |

## Set it up

Open VoicePrint's page. For the app it's in the sidebar. For Docker it's `http://<machine>:10302`.
Go to **Set up in Home Assistant** and work down the five steps:

1. Connect. This adds VoicePrint to Home Assistant's Wyoming integration.
2. Spoken replies and speaker helpers. This makes the automation that speaks VoicePrint's replies
   during enrollment. It also makes the helpers `input_text.voiceprint_last_speaker` and
   `input_text.voiceprint_last_device`.
3. Pipelines. This makes a VoicePrint copy of a pipeline. It's the same pipeline with VoicePrint as its
   speech-to-text.
4. Devices. This switches a device's assistant to the VoicePrint copy, or back. Switching back is the
   undo.
5. Tell the assistant. Add the line the page shows to your conversation agent's instructions. Then "I",
   "me" and "my" mean the person speaking.

## Enroll people

On any device that uses VoicePrint, say the wake word and "learn my voice". You can add your name too:
"learn my voice, my name is Sam". The device says a short sentence and listens, and you repeat it. Say
"stop" to end early. You can also start from VoicePrint's page.

| Device | Sentences |
|---|---|
| With a screen | Eight. The sentence also stays on the screen. |
| Dot or other device without a screen | Twelve shorter ones. |

While someone enrolls, VoicePrint lengthens that device's End of speech pause. A breath between words
won't cut you off. It puts the pause back afterward.

A voice can update an existing name only if VoicePrint already recognizes it as that person.

## Who each device answers

Every device answers everyone, out of the box. On VoicePrint's page, **Who each device answers** can
limit a device to some of the people enrolled. Anyone else hears "Sorry, I only answer certain people
here" instead of the assistant. So does a voice VoicePrint can't name. "Learn my voice" always works.

Now and then VoicePrint can't name a household member either, so a limited device refuses them too.
Use it on a device where that's OK.

## Privacy

- Audio is held in memory for the one command and then dropped. VoicePrint keeps no recordings.
- A voiceprint is a list of numbers made from someone's voice. It's kept in `data/voiceprints.json` on
  your machine and goes nowhere else.
- `data/commands.jsonl` logs each command's speaker, scores, timing and text. Enrollment takes are
  logged with the sentence that was heard, which is VoicePrint's own text. A refused command's text
  isn't kept.
- Nothing is sent anywhere but your own speech-to-text and Home Assistant. The model runtime,
  onnxruntime, has built-in telemetry. VoicePrint switches it off before it can start.
- Everyone in the home should know VoicePrint is on. Ask before you enroll someone.

## How well it works

Treat the name as a convenience, not as security. Anyone can still talk to the device.

### Naming

VoicePrint compares each command's voice with the enrolled voiceprints. It weighs them against 1,500
public speakers, so a voice that sounds like many people counts for less. It names someone only when
the match is clear. Otherwise the speaker is "unknown".

| Test | Result |
|---|---|
| A home's own wake word calls, two adults, enrolled on the devices. 70 calls, each left out of its own voiceprint. | 83% named, all correctly. 17% unknown. None wrong. |
| Public strangers: 4,620 clips from LibriSpeech and Common Voice | 0.9% given a name |
| Daily use in that home: 307 commands over three days | 83% named. The rest unknown, a third of those from one device. |
| Speaker model on its own: equal error rate, LibriSpeech / Common Voice | 1.1% / 3.2% |

### Speed

The voice check runs while the speech-to-text works on the same audio. So it doesn't hold the command
up. The delay VoicePrint adds after the speech-to-text answers is about 0.1 ms.

| Machine | Voice check, 3 s / 5 s / 8 s command | Memory |
|---|---|---|
| Intel Core i5-11600K (x86-64), 2 threads | about 66 ms for 8 s | 143 MB |
| AMD Ryzen 9 9950X3D (x86-64), 2 threads | about 41 ms for 8 s | 116 MB |
| Apple M2 (arm64), 2 threads | 27 / 44 / 69 ms | |
| Apple M2 (arm64), 4 threads | 18 / 27 / 43 ms | |

I haven't measured a Raspberry Pi yet. I'd expect it to be a few times slower than the M2, and still
mostly hidden behind the speech-to-text.

### Noise and other voices

VoicePrint doesn't change what the speech-to-text hears. In simulated rooms with a TV talking over the
speaker, Whisper got about half the words wrong, with or without VoicePrint. Cutting the other voices
out, called trimming, is in the code but off. It stays off until it stops costing words under music.

## Licenses

VoicePrint is MIT licensed. The speaker model is CAM++ from Alibaba's 3D-Speaker project, Apache 2.0.
See [MODELS.md](MODELS.md) and [NOTICE](NOTICE), including what it was trained on.
