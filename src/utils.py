import json, os
import cv2, numpy as np, torch, yaml
from .model import SIZES, build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_yaml(name):
    with open(os.path.join(ROOT, "config", name), encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def imread_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.dtype == np.uint16:
        img = (img / 257).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[..., 3:4].astype(np.float32) / 255
        img = (img[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
    return np.ascontiguousarray(img[..., ::-1])


def imwrite_rgb(path, img, **kw):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, 92] if path.lower().endswith((".jpg", ".jpeg")) else []
    cv2.imwrite(path, np.ascontiguousarray(img[..., ::-1]), params)


def to_tensor(img):
    return torch.from_numpy(img.astype(np.float32) / 255).permute(2, 0, 1)[None]


def to_img(t):
    return (t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def gh_output(**kw):
    p = os.environ.get("GITHUB_OUTPUT")
    if p:
        with open(p, "a") as f:
            for k, v in kw.items():
                f.write(f"{k}={str(v).lower() if isinstance(v, bool) else v}\n")


def load_model(state_dir, which, device):
    """which = 'best' (best_ema.pth) hoặc 'latest' (EMA trong latest.pt)."""
    cfg = load_json(os.path.join(state_dir, "config.json"))
    arch = SIZES[cfg["size"]]
    best = os.path.join(state_dir, "best_ema.pth")
    if which == "best" and os.path.exists(best):
        ck = torch.load(best, map_location="cpu", weights_only=True)
        sd, arch = ck["params_ema"], ck.get("arch", arch)
        print(f"Dùng best_ema.pth (đợt {ck.get('round')})")
    else:
        ck = torch.load(os.path.join(state_dir, "latest.pt"), map_location="cpu", weights_only=True)
        sd = ck["ema"]
        print("Dùng EMA trong latest.pt")
    m = build_model(arch)
    m.load_state_dict(sd)
    return m.eval().to(device)
