"""Làm xấu ảnh kiểu Real-ESRGAN (blur -> resize -> noise -> JPEG, 2 bậc) để tạo cặp LR/HR."""
import cv2, numpy as np, random

INTERP = [cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA]


def _blur(img, r, p):
    s = r.uniform(*p["blur_sigma"])
    sy = r.uniform(*p["blur_sigma"]) if r.random() < 0.3 else s
    return cv2.GaussianBlur(img, (0, 0), sigmaX=s, sigmaY=sy)


def _resize(img, r, p):
    f = r.uniform(*p["resize_range"])
    h, w = img.shape[:2]
    return cv2.resize(img, (max(16, int(w * f)), max(16, int(h * f))), interpolation=r.choice(INTERP))


def _noise(img, r, p):
    g = np.random.default_rng(r.getrandbits(32))
    s = r.uniform(*p["noise_sigma"])
    f = img.astype(np.float32)
    f += g.normal(0, s, f.shape[:2])[..., None] if r.random() < 0.5 else g.normal(0, s, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def _jpeg(img, r, p):
    q = int(r.uniform(*p["jpeg_q"]))
    ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(img[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, q])
    return np.ascontiguousarray(cv2.imdecode(enc, 1)[..., ::-1])


def degrade(hr, r: random.Random, p, scale=4):
    h, w = hr.shape[:2]
    img = hr
    for stage in range(2):
        if stage == 1 and r.random() > p["second_order_prob"]:
            break
        if r.random() < 0.9: img = _blur(img, r, p)
        if r.random() < 0.8: img = _resize(img, r, p)
        if r.random() < 0.7: img = _noise(img, r, p)
        if r.random() < 0.8: img = _jpeg(img, r, p)
    img = cv2.resize(img, (w // scale, h // scale), interpolation=r.choice(INTERP))
    if r.random() < 0.5:
        img = _jpeg(img, r, p)
    return np.ascontiguousarray(img)
