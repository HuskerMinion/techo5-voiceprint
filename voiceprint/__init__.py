"""VoicePrint: knows who is speaking to a TECHO5 device."""

import os

# Nothing leaves the house. onnxruntime ships a telemetry module (1DS) that starts when it is imported;
# this keeps it from starting at all, before any part of VoicePrint imports onnxruntime.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
