import argparse, os, numpy as np, torch
import onnx, onnxruntime as ort
from .utils import load_model

class Wrap(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m(x).clamp(0, 1)

ap = argparse.ArgumentParser()
ap.add_argument("--state", default="state"); ap.add_argument("--weights", default="best")
ap.add_argument("--out", default="out/RealPLKSR_anime_x4.onnx")
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
m = Wrap(load_model(a.state, a.weights, torch.device("cpu"))).eval()
dummy = torch.rand(1, 3, 64, 64)
torch.onnx.export(m, dummy, a.out, opset_version=17, do_constant_folding=True,
                  input_names=["input"], output_names=["output"],
                  dynamic_axes={"input": {0: "n", 2: "h", 3: "w"}, "output": {0: "n", 2: "h", 3: "w"}})
onnx.checker.check_model(onnx.load(a.out))
sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
for h, w in [(64, 64), (80, 120)]:   # kiểm tra kích thước động
    x = torch.rand(1, 3, h, w)
    with torch.no_grad(): ref = m(x).numpy()
    got = sess.run(None, {"input": x.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    print(f"{h}x{w}: ONNX {got.shape}, max|diff|={diff:.2e}")
    assert got.shape == (1, 3, h * 4, w * 4) and diff < 1e-3, "ONNX lệch so với PyTorch"
print(f"OK -> {a.out} ({os.path.getsize(a.out)/1e6:.1f} MB)")
