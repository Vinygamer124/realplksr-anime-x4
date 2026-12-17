"""Báo cáo mỗi đợt: 50 ảnh trong dataset (val) -> làm xấu -> upscale x4 -> so với Real-ESRGAN anime 6B."""
import argparse, glob, math, os, random, shutil, time
import cv2, numpy as np, torch, torch.nn.functional as F
from .model import SIZES, build_model
from .baseline import load_baseline
from .degrade import degrade
from .infer import upscale
from .losses import grad_mag, VGGLoss, gray
from .utils import *

NAMES = {"psnr": "PSNR (dB) ↑", "ssim": "SSIM ↑", "perceptual": "Perceptual (VGG) ↓",
         "edge": "Sai số biên Sobel ↓", "sharp": "Tỉ lệ độ sắc (→1)"}


def psnr(a, b):
    mse = ((a - b) ** 2)[..., 4:-4, 4:-4].mean().clamp_min(1e-10)
    return float(10 * torch.log10(1 / mse))


def _win(n=11, s=1.5):
    g = torch.exp(-((torch.arange(n) - n // 2) ** 2).float() / (2 * s * s)); g /= g.sum()
    return (g[:, None] * g[None]).view(1, 1, n, n)


def ssim(a, b):
    k = _win().to(a.device)
    a, b = gray(a), gray(b)
    c = lambda x: F.conv2d(x, k)
    m1, m2 = c(a), c(b)
    s11, s22, s12 = c(a * a) - m1 ** 2, c(b * b) - m2 ** 2, c(a * b) - m1 * m2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return float((((2 * m1 * m2 + C1) * (2 * s12 + C2)) / ((m1 ** 2 + m2 ** 2 + C1) * (s11 + s22 + C2))).mean())


def metrics(sr, hr, vgg):
    gs, gh = grad_mag(sr), grad_mag(hr)
    return dict(psnr=psnr(sr, hr), ssim=ssim(sr, hr), perceptual=float(vgg(sr, hr)),
                edge=float((gs - gh).abs().mean()), sharp=float(gs.mean() / gh.mean().clamp_min(1e-6)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--state", default="state")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    crit, tcfg = load_yaml("criteria.yml"), load_yaml("train.yml")
    sc = load_json(os.path.join(a.state, "config.json"))
    hist = load_json(os.path.join(a.state, "history.json"), [])
    lt = load_json(os.path.join(a.state, "last_train.json"), {})
    rnd = len(hist) + 1
    dev = get_device()
    ck = torch.load(os.path.join(a.state, "latest.pt"), map_location="cpu", weights_only=True)
    ours = build_model(SIZES[sc["size"]]); ours.load_state_dict(ck["ema"]); ours.eval().to(dev)
    base = load_baseline(dev)
    vgg = VGGLoss().to(dev).eval()

    p = dict(tcfg["degradation"]); p["second_order_prob"] = 0.5  # cố định, tái lập được
    files = sorted(glob.glob(os.path.join(a.data, "val", "*.png")))[:crit["val_images"]]
    per = {"ours": [], "base": []}
    with torch.no_grad():
        for i, f in enumerate(files):
            hr = imread_rgb(f)
            hr = hr[:hr.shape[0] // 4 * 4, :hr.shape[1] // 4 * 4]
            lr = degrade(hr, random.Random(crit["seed"] + i), p)
            x, h = to_tensor(lr).to(dev), to_tensor(hr).to(dev)
            so, sb = upscale(ours, x, tile=128), upscale(base, x, tile=128)
            per["ours"].append(metrics(so, h, vgg)); per["base"].append(metrics(sb, h, vgg))
            if i < 6:
                bic = cv2.resize(lr, (hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_CUBIC)
                imwrite_rgb(f"{a.out}/sample_{i+1}.jpg", np.hstack([bic, to_img(sb), to_img(so), hr]))
            print(f"[{i+1}/{len(files)}]", end=" ", flush=True)
    print()
    mean = {k: {m: float(np.mean([r[m] for r in per[k]])) for m in NAMES} for k in per}
    wins = {m: float(np.mean([(o[m] > b[m]) if m in ("psnr", "ssim") else (o[m] < b[m])
                              for o, b in zip(per["ours"], per["base"])])) for m in ("psnr", "ssim", "perceptual", "edge")}
    mg, o, b = crit["margins"], mean["ours"], mean["base"]
    checks = {
        "psnr": o["psnr"] - b["psnr"] >= mg["psnr_db"],
        "ssim": o["ssim"] - b["ssim"] >= mg["ssim"],
        "perceptual": o["perceptual"] <= b["perceptual"] * (1 - mg["perceptual_rel"]),
        "edge": o["edge"] <= b["edge"] * (1 - mg["edge_rel"]),
        "sharp": abs(o["sharp"] - 1) <= abs(b["sharp"] - 1) * (1 - mg["sharp_rel"]),
    }
    wchecks = {f"win_{m}": wins[m] >= crit["win_rate"] for m in wins}
    mob = load_json(f"{a.out}/mobile.json")
    mobile_ok = True if (mob is None or not crit.get("require_mobile_budget", True)) else bool(mob["ok"])
    wchecks["mobile_budget"] = mobile_ok
    passed = all(checks.values()) and all(wchecks.values())
    rel = [(o["psnr"] - b["psnr"]) / 5, (o["ssim"] - b["ssim"]) / 0.05,
           (b["perceptual"] - o["perceptual"]) / b["perceptual"], (b["edge"] - o["edge"]) / b["edge"],
           (abs(b["sharp"] - 1) - abs(o["sharp"] - 1)) / max(abs(b["sharp"] - 1), 1e-3)]
    score = sum(checks.values()) + sum(wchecks.values()) + 0.5 * math.tanh(float(np.mean(np.clip(rel, -1, 1))))
    prev_best = max([h["score"] for h in hist], default=-1e9)
    if score > prev_best:
        torch.save(dict(params_ema=ck["ema"], arch=SIZES[sc["size"]], round=rnd, score=score),
                   os.path.join(a.state, "best_ema.pth"))
    entry = dict(round=rnd, passed=passed, score=score, total_steps=ck["step"], steps=lt.get("steps"),
                 minutes=lt.get("minutes"), ours=o, base=b, wins=wins, checks={**checks, **wchecks},
                 time=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), best=score > prev_best)
    hist.append(entry)
    save_json(os.path.join(a.state, "history.json"), hist)
    streak = 0
    for h in reversed(hist):
        if h["passed"]: streak += 1
        else: break
    finished = streak >= crit["consecutive_passes"] or rnd >= crit["max_rounds"]
    reason = "vượt Real-ESRGAN đủ số đợt liên tiếp" if streak >= crit["consecutive_passes"] else \
             ("hết số đợt tối đa (CHƯA vượt hoàn toàn)" if finished else "")
    ok = lambda c: "✅" if c else "❌"
    L = [f"# Báo cáo đợt {rnd} — RealPLKSR `{sc['size']}` vs Real-ESRGAN anime x4 Plus (6B)\n",
         f"- Ảnh kiểm tra: **{len(files)}** ảnh từ dataset, làm xấu cố định (seed {crit['seed']}), upscale x4",
         f"- Đợt này: {lt.get('steps')} step / {lt.get('minutes', 0):.0f} phút · tổng {ck['step']} step · LR đỉnh {lt.get('lr_peak', 0):.2e} · GAN: {lt.get('gan')}",
         f"- Chuỗi đạt liên tiếp: **{streak}/{crit['consecutive_passes']}** · Kết quả đợt: **{'ĐẠT ✅' if passed else 'CHƯA ĐẠT ❌'}**\n",
         "| Chỉ số | Model của bạn | Real-ESRGAN anime | Đạt |", "|---|---|---|---|"]
    for m in NAMES:
        L.append(f"| {NAMES[m]} | {o[m]:.4f} | {b[m]:.4f} | {ok(checks[m])} |")
    L += ["", "| Tỉ lệ ảnh thắng baseline | % | Đạt |", "|---|---|---|"]
    for m in wins:
        L.append(f"| {m} | {wins[m]*100:.0f}% | {ok(wchecks['win_'+m])} |")
    L += ["", "## Lịch sử các đợt", "| Đợt | Score | PSNR | SSIM | Percep | Đạt |", "|---|---|---|---|---|---|"]
    for h in hist[-10:]:
        L.append(f"| {h['round']} | {h['score']:.2f} | {h['ours']['psnr']:.2f} | {h['ours']['ssim']:.4f} | {h['ours']['perceptual']:.4f} | {ok(h['passed'])} |")
    if os.path.exists(f"{a.out}/mobile.md"):
        L += ["", open(f"{a.out}/mobile.md", encoding="utf-8").read()]
    L += ["", "Ảnh mẫu (artifact `sample_*.jpg`): Bicubic | Real-ESRGAN anime | Model của bạn | Gốc (HR)"]
    if finished: L += ["", f"**Dừng huấn luyện & xuất ONNX — {reason}.**"]
    md = "\n".join(L)
    open(f"{a.out}/report.md", "w", encoding="utf-8").write(md)
    save_json(f"{a.out}/report.json", entry)
    print(md)
    gh_output(passed=passed, streak=streak, round=rnd, finished=finished, reason=reason.replace(" ", "_") or "none")


if __name__ == "__main__":
    main()
