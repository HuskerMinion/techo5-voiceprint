"""Speaker embeddings with CAM++ (3D-Speaker, Apache 2.0) through onnxruntime.

Features follow 3D-Speaker's own front end: 80-bin Kaldi fbank at 16 kHz,
no dither, then the mean over time is subtracted.
"""

from __future__ import annotations

import threading
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort

# Belt and braces: ORT_DISABLE_TELEMETRY (voiceprint/__init__.py, the Dockerfile) keeps onnxruntime's
# telemetry from starting; this also switches its events off if it did.
ort.disable_telemetry_events()

SAMPLE_RATE = 16000
MIN_SECONDS = 0.5  # below this an embedding means little


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    """Little-endian 16-bit mono PCM to float32 in [-1, 1)."""
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def fbank(samples: np.ndarray) -> np.ndarray:
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = SAMPLE_RATE
    opts.frame_opts.dither = 0.0
    opts.mel_opts.num_bins = 80
    f = knf.OnlineFbank(opts)
    f.accept_waveform(SAMPLE_RATE, samples.tolist())
    f.input_finished()
    n = f.num_frames_ready
    feats = np.stack([f.get_frame(i) for i in range(n)]).astype(np.float32)
    return feats - feats.mean(axis=0, keepdims=True)


def normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class Embedder:
    def __init__(self, model_path: str | Path, threads: int = 2) -> None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self._lock = threading.Lock()

    def embed(self, samples: np.ndarray) -> np.ndarray | None:
        """Unit-length embedding of 16 kHz mono float samples, or None if too short."""
        if len(samples) < MIN_SECONDS * SAMPLE_RATE:
            return None
        feats = fbank(samples)[None, :, :]
        with self._lock:
            out = self._sess.run(None, {"fbank": feats})[0][0]
        return normalize(out.astype(np.float32))
