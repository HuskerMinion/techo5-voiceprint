"""Export a 3D-Speaker CAM++ training checkpoint (embedding_model.ckpt) to ONNX and check it.

usage: export_ckpt.py <speakerlab parent dir> <embedding_model.ckpt> <out.onnx>
"""
import sys

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, sys.argv[1])
from speakerlab.models.campplus.DTDNN import CAMPPlus  # noqa: E402

m = CAMPPlus(feat_dim=80, embedding_size=512)
m.load_state_dict(torch.load(sys.argv[2], map_location="cpu"))
m.eval()
torch.onnx.export(
    m, torch.randn(1, 200, 80), sys.argv[3],
    input_names=["fbank"], output_names=["embedding"],
    dynamic_axes={"fbank": {0: "b", 1: "t"}, "embedding": {0: "b"}},
    opset_version=17, dynamo=False,
)
s = ort.InferenceSession(sys.argv[3], providers=["CPUExecutionProvider"])
x = torch.randn(1, 300, 80)
with torch.no_grad():
    d = float(np.abs(s.run(None, {"fbank": x.numpy()})[0] - m(x).numpy()).max())
print(f"exported {sys.argv[3]}, max diff {d:.1e}")
if d > 1e-3:
    sys.exit("ONNX does not match PyTorch")
