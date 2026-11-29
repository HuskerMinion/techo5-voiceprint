# VoicePrint (Home Assistant app)

VoicePrint sits between Home Assistant and your speech-to-text. Every voice command still goes to your
speech-to-text as before; VoicePrint also works out who said it, from voiceprints of the people you
enroll, and tells Home Assistant before the command is acted on. No audio is kept.

## Setup

1. Install and start the app, then open **VoicePrint** in the sidebar.
2. Set **Speech-to-text host** to your real speech-to-text. With the Whisper app that's `core-whisper`
   (the default).
3. Follow the setup page: it connects Home Assistant to VoicePrint, makes a VoicePrint copy of the Assist
   pipeline you choose, and lets you pick which devices use it.
4. Enroll each person: say "learn my voice" to a device on the VoicePrint pipeline, or start it from the
   page.

See the project's README for the conversation agent line, privacy, and how naming works.
