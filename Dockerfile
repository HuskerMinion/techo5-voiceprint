# VoicePrint: knows who is speaking to a TECHO5 device. Runs beside Home Assistant.
FROM python:3.12-slim

# ORT_DISABLE_TELEMETRY: onnxruntime's telemetry module never starts (nothing leaves the house)
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ORT_DISABLE_TELEMETRY=1
RUN pip install --no-cache-dir "onnxruntime>=1.18" "onnx>=1.16" numpy "kaldi-native-fbank>=1.20" "wyoming>=1.5" \
        "aiohttp>=3.9" "websockets>=12"

WORKDIR /app
COPY voiceprint/ /app/voiceprint/
COPY LICENSE NOTICE MODELS.md README.md /app/
# The CAM++ ONNX file (see MODELS.md and NOTICE; made by tools/export_onnx.py).
COPY models/campplus_en.onnx /app/models/campplus_en.onnx
# Its AS-norm cohort: one unit vector per public speaker (LibriSpeech, Common Voice), made with that model
# by tools/eval/make_cohort.py.
COPY models/cohort-campplus_en.npy /app/models/cohort-campplus_en.npy

# Voiceprints, logs and the restore file live here; mount it so they outlast the container.
VOLUME /data
EXPOSE 10301 10302
CMD ["python", "-m", "voiceprint", "serve"]
