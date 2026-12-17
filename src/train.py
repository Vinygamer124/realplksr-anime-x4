"""Huấn luyện theo NGÂN SÁCH THỜI GIAN: chạy đúng N phút rồi lưu checkpoint (có thể nối đợt tiếp)."""
import argparse, copy, math, os, time
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from .model import SIZES, build_model
from .utils import load_yaml, load_json, save_json, get_device
from .dataset import PatchData
from .losses import charbonnier, edge_loss, fft_loss, VGGLoss, PatchDisc


def atomic_save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--state", default="state")
    a = ap.parse_args()

    cfg = load_yaml("train.yml")
    sc = load_json(os.path.join(a.state, "config.json"))
    hist = load_json(os.path.join(a.state, "history.json"), [])
    rnd = len(hist) + 1
    dev = get_device()
    gpu = dev.type == "cuda"
    patch = cfg["patch_gpu"] if gpu else cfg["patch_cpu"]
    bs = cfg["batch_gpu"] if gpu else cfg["batch_cpu"]
    torch.manual_seed(int(time.time()) % 100000)
    if not gpu:
        torch.set_num_threads(os.cpu_count() or 2)

    model = build_model(SIZES[sc["size"]]).to(dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.99), weight_decay=cfg["weight_decay"])
    disc = opt_d = None
    step, total_sec = 0, 0.0
    lp = os.path.join(a.state, "latest.pt")
    if os.path.exists(lp):
        ck = torch.load(lp, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        try: opt.load_state_dict(ck["opt"])
        except Exception as e: print("Bỏ qua optimizer cũ:", e)
        step, total_sec = ck["step"], ck["train_seconds"]
        if "disc" in ck:
            disc = PatchDisc().to(dev); disc.load_state_dict(ck["disc"])
            opt_d = torch.optim.AdamW(disc.parameters(), lr=cfg["lr"] * 0.5, betas=(0.9, 0.99))
            try: opt_d.load_state_dict(ck["opt_d"])
            except Exception: pass
        print(f"Tiếp tục từ step {step} ({total_sec/60:.0f} phút đã huấn luyện)")
    else:
        print("Khởi tạo model mới")

    w = cfg["loss"]
    use_gan = rnd >= cfg["gan_start_round"] and w["gan"] > 0
    if use_gan and disc is None:
        disc = PatchDisc().to(dev)
        opt_d = torch.optim.AdamW(disc.parameters(), lr=cfg["lr"] * 0.5, betas=(0.9, 0.99))
    vgg = VGGLoss().to(dev) if w["perceptual"] > 0 else None
    amp = gpu
    peak = max(cfg["lr_floor"], cfg["lr"] * cfg["round_lr_decay"] ** (rnd - 1))
    print(f"Đợt {rnd}: {a.minutes} phút | patch {patch} batch {bs} | LR đỉnh {peak:.2e} | GAN={use_gan} | {dev}")

    loader = DataLoader(PatchData(a.data, patch, cfg["degradation"]), batch_size=bs,
                        num_workers=cfg["num_workers"], drop_last=True,
                        persistent_workers=cfg["num_workers"] > 0)
    it = iter(loader)
    budget = a.minutes * 60
    t0 = last_save = time.time()
    snap, bad, n_ok, acc = copy.deepcopy(model.state_dict()), 0, 0, 0.0
    start_step = step
    while True:
        el = time.time() - t0
        if el >= budget:
            break
        frac = el / budget
        lr = peak * (cfg["lr_min_ratio"] + (1 - cfg["lr_min_ratio"]) * 0.5 * (1 + math.cos(math.pi * frac)))
        if step < cfg["warmup_steps"]:
            lr *= (step + 1) / cfg["warmup_steps"]
        for g in opt.param_groups: g["lr"] = lr

        x, y = next(it)
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            sr = model(x)
        sr = sr.float()
        loss = w["charbonnier"] * charbonnier(sr, y) + w["edge"] * edge_loss(sr, y) + w["fft"] * fft_loss(sr, y)
        if vgg is not None:
            loss = loss + w["perceptual"] * vgg(sr, y)
        if use_gan:
            loss = loss + w["gan"] * F.mse_loss(disc(sr), torch.ones_like(disc(sr)))
        if not torch.isfinite(loss):  # NaN guard
            bad += 1
            opt.zero_grad(set_to_none=True)
            if bad >= 20:
                print("Quá nhiều NaN -> khôi phục snapshot", flush=True)
                model.load_state_dict(snap); bad = 0
            continue
        bad = 0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        if use_gan:
            d_loss = 0.5 * (F.mse_loss(disc(y), torch.ones_like(disc(y))) +
                            F.mse_loss(disc(sr.detach()), torch.zeros_like(disc(sr.detach()))))
            opt_d.zero_grad(set_to_none=True); d_loss.backward(); opt_d.step()
        d = min(cfg["ema_decay"], (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
        step += 1; n_ok += 1; acc += loss.item()
        if step % 200 == 0:
            snap = copy.deepcopy(model.state_dict())
        if n_ok % 50 == 0:
            print(f"step {step} | loss {acc/50:.4f} | lr {lr:.2e} | {el/60:.1f}/{a.minutes:.0f} phút", flush=True)
            last_loss, acc = acc / 50, 0.0
        if time.time() - last_save > cfg["save_every_min"] * 60:
            save(a, model, ema, opt, disc, opt_d, step, total_sec + (time.time() - t0), rnd)
            last_save = time.time()

    sec = time.time() - t0
    save(a, model, ema, opt, disc, opt_d, step, total_sec + sec, rnd)
    save_json(os.path.join(a.state, "last_train.json"),
              dict(round=rnd, steps=step - start_step, total_steps=step, minutes=sec / 60,
                   lr_peak=peak, gan=use_gan, patch=patch, batch=bs, device=str(dev)))
    print("Xong đợt huấn luyện.")


def save(a, model, ema, opt, disc, opt_d, step, total, rnd):
    ck = dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
              step=step, train_seconds=total, round=rnd, torch=torch.__version__)
    if disc is not None:
        ck["disc"] = disc.state_dict(); ck["opt_d"] = opt_d.state_dict()
    atomic_save(ck, os.path.join(a.state, "latest.pt"))


if __name__ == "__main__":
    main()
