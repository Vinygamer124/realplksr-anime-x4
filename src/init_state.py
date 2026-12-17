import argparse, os, time
from .utils import save_json
from .model import SIZES, build_model

ap = argparse.ArgumentParser(); ap.add_argument("--size", default="small"); ap.add_argument("--state", default="state")
a = ap.parse_args()
os.makedirs(a.state, exist_ok=True)
save_json(f"{a.state}/config.json", dict(size=a.size, arch=SIZES[a.size], created=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())))
save_json(f"{a.state}/history.json", [])
n = sum(p.numel() for p in build_model(SIZES[a.size]).parameters())
print(f"State khởi tạo: size={a.size}, {n/1e6:.2f}M tham số")
