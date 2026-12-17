"""Fail sớm, rõ ràng nếu môi trường lệch phiên bản đã ghim (nguyên nhân hay gặp nhất của lỗi xung đột)."""
import re, sys
want = {}
for line in open("requirements.txt"):
    m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s#]+)", line.strip())
    if m: want[m.group(1).lower().replace("_", "-")] = m.group(2)
from importlib.metadata import version, PackageNotFoundError
bad = []
for name, ver in want.items():
    try:
        got = version(name).split("+")[0]
    except PackageNotFoundError:
        bad.append(f"{name}: chưa cài"); continue
    if got != ver: bad.append(f"{name}: cần {ver}, đang {got}")
if bad:
    print("::error::Lệch phiên bản thư viện:\n  " + "\n  ".join(bad)); sys.exit(1)
import torch
x = torch.nn.functional.conv2d(torch.rand(1, 3, 16, 16), torch.rand(4, 3, 3, 3))
print(f"OK torch={torch.__version__} cuda={torch.cuda.is_available()} conv_test={tuple(x.shape)}")
