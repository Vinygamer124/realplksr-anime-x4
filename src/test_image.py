import argparse, os, cv2, numpy as np, torch
from .baseline import load_baseline
from .infer import upscale
from .utils import *

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True); ap.add_argument("--state", default="state")
ap.add_argument("--weights", default="best"); ap.add_argument("--tile", type=int, default=256)
ap.add_argument("--compare", default="true"); ap.add_argument("--out", default="out")
a = ap.parse_args()
dev = get_device()
img = imread_rgb(a.image)
print("Ảnh vào:", img.shape[1], "x", img.shape[0])
x = to_tensor(img).to(dev)
model = load_model(a.state, a.weights, dev)
res = {"ours": to_img(upscale(model, x, tile=a.tile))}
name = os.path.splitext(os.path.basename(a.image))[0]
imwrite_rgb(f"{a.out}/{name}_x4.png", res["ours"])
if a.compare == "true":
    res["base"] = to_img(upscale(load_baseline(dev), x, tile=a.tile))
    res["bicubic"] = cv2.resize(img, (img.shape[1] * 4, img.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
    imwrite_rgb(f"{a.out}/{name}_realesrgan_anime.png", res["base"])
    # Ảnh so sánh: cắt vùng giữa (kích thước 3 cột x 512px) để xem chi tiết
    H, W = res["ours"].shape[:2]
    s = min(512, H, W)
    y, xx = (H - s) // 2, (W - s) // 2
    crop = lambda im: im[y:y + s, xx:xx + s]
    imwrite_rgb(f"{a.out}/{name}_compare_crop.jpg", np.hstack([crop(res["bicubic"]), crop(res["base"]), crop(res["ours"])]))
print("Đã xuất:", os.listdir(a.out))
