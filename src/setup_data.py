"""Tải dataset ảnh anime chất lượng cao từ Hugging Face, lọc, cắt crop 512x512, đóng gói tar (<1.7GB/phần)."""
import argparse, io, os, random, tarfile, zipfile
import cv2, numpy as np
from huggingface_hub import snapshot_download
from .utils import save_json

IMG = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
CROP, MIN_SIDE, N_VAL = 512, 640, 50


def iter_blobs(root):
    for dp, _, fns in os.walk(root):
        for fn in sorted(fns):
            p, low = os.path.join(dp, fn), fn.lower()
            if low.endswith(".tar"):
                with tarfile.open(p) as tf:
                    for m in tf:
                        if m.isfile() and m.name.lower().endswith(IMG):
                            yield m.name, tf.extractfile(m).read()
            elif low.endswith(".zip"):
                with zipfile.ZipFile(p) as z:
                    for n in z.namelist():
                        if n.lower().endswith(IMG): yield n, z.read(n)
            elif low.endswith(".parquet"):
                import pyarrow.parquet as pq
                for batch in pq.ParquetFile(p).iter_batches(batch_size=16):
                    for row in batch.to_pylist():
                        for v in row.values():
                            if isinstance(v, dict) and v.get("bytes"):
                                yield fn, v["bytes"]; break
            elif low.endswith(IMG):
                yield fn, open(p, "rb").read()


def dhash(g):
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    return int("".join("1" if v else "0" for v in (s[:, 1:] > s[:, :-1]).flatten()), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--patterns", default="")
    ap.add_argument("--max-images", type=int, default=2500)
    ap.add_argument("--out", default="data"); ap.add_argument("--parts", default="data_parts")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/train", exist_ok=True); os.makedirs(f"{a.out}/val", exist_ok=True)
    os.makedirs(a.parts, exist_ok=True)
    pats = [x.strip() for x in a.patterns.split(",") if x.strip()] or None
    print("Tải dataset:", a.repo, pats, flush=True)
    raw = snapshot_download(a.repo, repo_type="dataset", allow_patterns=pats, local_dir="raw_dl")
    rng, seen, n_tr, n_va, skipped = random.Random(7), [], 0, 0, 0
    target = a.max_images + N_VAL
    for name, blob in iter_blobs(raw):
        if n_tr + n_va >= target: break
        img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if img is None or min(img.shape[:2]) < MIN_SIDE: skipped += 1; continue
        if min(img.shape[:2]) >= 1400:  # thu nhỏ để xoá vết nén của ảnh gốc
            img = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if cv2.Laplacian(g, cv2.CV_64F).var() < 15: skipped += 1; continue   # quá mờ
        h = dhash(g)
        if any(bin(h ^ s).count("1") <= 3 for s in seen): skipped += 1; continue  # trùng
        seen.append(h)
        H, W = g.shape
        best, bs = None, -1
        for _ in range(4):  # chọn crop nhiều chi tiết nhất
            y, x = rng.randint(0, H - CROP), rng.randint(0, W - CROP)
            sc = np.abs(cv2.Laplacian(g[y:y + CROP, x:x + CROP], cv2.CV_32F)).mean()
            if sc > bs: best, bs = (y, x), sc
        y, x = best
        split = "val" if n_va < N_VAL else "train"
        idx = n_va if split == "val" else n_tr
        cv2.imwrite(f"{a.out}/{split}/{idx:05d}.png", img[y:y + CROP, x:x + CROP], [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if split == "val": n_va += 1
        else: n_tr += 1
        if (n_tr + n_va) % 100 == 0: print(f"  {n_tr} train / {n_va} val (bỏ qua {skipped})", flush=True)
    if n_va < N_VAL or n_tr < 100:
        raise SystemExit(f"Dataset quá ít ảnh hợp lệ (train={n_tr}, val={n_va}). Đổi dataset/patterns.")
    files = [(f"val/{f}", f"{a.out}/val/{f}") for f in sorted(os.listdir(f"{a.out}/val"))] + \
            [(f"train/{f}", f"{a.out}/train/{f}") for f in sorted(os.listdir(f"{a.out}/train"))]
    part, size, tf, k = 0, 0, None, 0
    for arc, path in files:
        if tf is None or size > 1.7e9:
            if tf: tf.close()
            tf = tarfile.open(f"{a.parts}/data-{part:03d}.tar", "w"); part += 1; size = 0
        tf.add(path, arcname=arc); size += os.path.getsize(path)
    tf.close()
    save_json(f"{a.parts}/manifest.json", dict(repo=a.repo, train=n_tr, val=n_va, crop=CROP, parts=part))
    print(f"Xong: {n_tr} train + {n_va} val, {part} phần tar")


if __name__ == "__main__":
    main()
