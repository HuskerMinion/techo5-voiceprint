"""Export CAM++ (3D-Speaker, Apache 2.0) to ONNX and check it matches PyTorch.

usage: export_onnx.py <3D-Speaker checkout> <weights .bin> <out .onnx>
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

x = torch.randn(1, 200, 80)
torch.onnx.export(
    m, x, sys.argv[3],
    input_names=["fbank"], output_names=["embedding"],
    dynamic_axes={"fbank": {0: "b", 1: "t"}, "embedding": {0: "b"}},
    opset_version=17, dynamo=False,
)

s = ort.InferenceSession(sys.argv[3])
for t in (100, 200, 450):
    x = torch.randn(1, t, 80)
    y = s.run(None, {"fbank": x.numpy()})[0]
    with torch.no_grad():
        z = m(x).numpy()
    print(f"frames {t}: max diff {float(np.abs(y - z).max()):.2e}, shape {y.shape}")
