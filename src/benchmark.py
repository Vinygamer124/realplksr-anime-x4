"""Test hiệu năng cho phần cứng giới hạn: tham số, MACs, dung lượng, độ trễ ONNX Runtime (1 & N luồng),
tốc độ so với Real-ESRGAN 6B, RAM kích hoạt ước tính và tile gợi ý cho điện thoại."""
import argparse, math, os, tempfile, time
import numpy as np, onnxruntime as ort, torch
from .baseline import RRDBNet
from .model import SIZES, build_model
from .utils import load_json, load_model, load_yaml, save_json, gh_output


def count_macs(model, h, w):
    tot = [0]
    def hook(m, i, o):
        tot[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    with torch.no_grad():
        model(torch.zeros(1, 3, h, w))
    for x in hs: x.remove()
    return tot[0]


def bench_onnx(model, h, w, threads_list, runs):
    res = {}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.onnx")
        torch.onnx.export(model, torch.zeros(1, 3, h, w), path, opset_version=17,
                          input_names=["input"], output_names=["output"])
        size_mb = os.path.getsize(path) / 1e6
        x = np.random.rand(1, 3, h, w).astype(np.float32)
        for t in threads_list:
            so = ort.SessionOptions()
            so.intra_op_num_threads, so.inter_op_num_threads = t, 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
            s.run(None, {"input": x})
            ts = []
            for _ in range(runs):
                t0 = time.perf_counter(); s.run(None, {"input": x}); ts.append((time.perf_counter() - t0) * 1000)
            res[t] = float(np.median(ts))
    return res, size_mb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="latest", choices=["random", "best", "latest"])
    ap.add_argument("--size", default=None, help="chỉ dùng với --source random")
    ap.add_argument("--state", default="state"); ap.add_argument("--out", default="report")
    ap.add_argument("--threads", type=int, default=None); ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    cfg = load_yaml("mobile.yml"); bd = cfg["budget"]
    T = a.threads or cfg["threads"]; hw = cfg["input_lr"]
    torch.set_num_threads(1)
    if a.source == "random":
        size = a.size or load_json(f"{a.state}/config.json")["size"]
        model = build_model(SIZES[size]).eval(); arch = SIZES[size]
    else:
        model = load_model(a.state, a.source, torch.device("cpu")); arch = None
        size = load_json(f"{a.state}/config.json")["size"]; arch = SIZES[size]
    base = RRDBNet().eval()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    gmacs, gmacs_b = count_macs(model, hw, hw) / 1e9, count_macs(base, hw, hw) / 1e9
    lat, onnx_mb = bench_onnx(model, hw, hw, sorted({1, T}), cfg["runs"])
    lat_b, onnx_b = bench_onnx(base, hw, hw, [T], 3)
    speedup = lat_b[T] / lat[T]
    out_mp = (hw * 4) ** 2 / 1e6
    dim = arch["dim"]
    bytes_px = 4 * (4 * dim + 2 * 3 * 16)           # ước tính: đỉnh bộ nhớ kích hoạt / pixel LR
    tile = int(min(512, math.sqrt(cfg["activation_budget_mb"] * 1e6 / bytes_px)) // 8 * 8)
    checks = {
        f"Tham số ≤ {bd['max_params_m']}M": params <= bd["max_params_m"],
        f"GMACs@{hw}² ≤ {bd['max_gmacs']}": gmacs <= bd["max_gmacs"],
        f"ONNX fp16 ước tính ≤ {bd['max_fp16_mb']} MB": onnx_mb / 2 <= bd["max_fp16_mb"],
        f"Nhanh hơn Real-ESRGAN ≥ {bd['min_speedup_vs_baseline']}×": speedup >= bd["min_speedup_vs_baseline"],
    }
    ok = all(checks.values())
    warn = lat[T] > cfg["warn_ms_runner"]
    ic = lambda c: "✅" if c else "❌"
    L = [f"## 📱 Hiệu năng phần cứng giới hạn — model `{size}` ({'khởi tạo ngẫu nhiên' if a.source == 'random' else a.source})",
         f"Đo ở LR {hw}×{hw} → HR {hw*4}×{hw*4}, ONNX Runtime CPU. **Runner CI không phải điện thoại**: hãy xem tỉ lệ so với baseline hơn là ms tuyệt đối.\n",
         "| Chỉ số | Model | Real-ESRGAN 6B |", "|---|---|---|",
         f"| Tham số | {params:.2f}M | {sum(p.numel() for p in base.parameters())/1e6:.2f}M |",
         f"| GMACs | {gmacs:.1f} | {gmacs_b:.1f} |",
         f"| ONNX fp32 / fp16 ước tính | {onnx_mb:.1f} / {onnx_mb/2:.1f} MB | {onnx_b:.1f} / {onnx_b/2:.1f} MB |",
         f"| Độ trễ 1 luồng | {lat[1]:.0f} ms | — |",
         f"| Độ trễ {T} luồng | {lat[T]:.0f} ms ({lat[T]/out_mp:.0f} ms/MP) | {lat_b[T]:.0f} ms |",
         f"| Nhanh hơn baseline | **{speedup:.1f}×** | 1× |",
         f"| Tile gợi ý (LR px) cho ~{cfg['activation_budget_mb']} MB RAM | **{tile}** | — |", "",
         "| Ngân sách | Đạt |", "|---|---|"] + [f"| {k} | {ic(v)} |" for k, v in checks.items()]
    if warn: L.append(f"\n⚠️ {lat[T]:.0f} ms > {cfg['warn_ms_runner']} ms trên runner (chỉ cảnh báo).")
    if not ok: L.append("\n❌ **Vượt ngân sách** — chọn size nhỏ hơn (tiny/small) hoặc chỉnh `config/mobile.yml`.")
    md = "\n".join(L)
    os.makedirs(a.out, exist_ok=True)
    open(f"{a.out}/mobile.md", "w", encoding="utf-8").write(md)
    save_json(f"{a.out}/mobile.json", dict(ok=ok, size=size, params_m=params, gmacs=gmacs, latency_ms=lat,
                                           baseline_ms=lat_b[T], speedup=speedup, onnx_mb=onnx_mb, tile=tile, checks=checks))
    print(md); gh_output(mobile_ok=ok, tile=tile)
    if a.strict and not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
