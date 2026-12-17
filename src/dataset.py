import glob, os, random
import cv2, numpy as np, torch
from torch.utils.data import Dataset
from .degrade import degrade


class PatchData(Dataset):
    def __init__(self, root, patch, p, length=10_000_000):
        self.files = sorted(glob.glob(os.path.join(root, "train", "*.png")))
        if not self.files:
            raise RuntimeError(f"Không có ảnh trong {root}/train - hãy chạy workflow 1 · Setup")
        self.patch, self.p, self.length = patch, p, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        cv2.setNumThreads(0)
        r = random.Random()
        img = cv2.imread(self.files[r.randrange(len(self.files))])[..., ::-1]
        h, w = img.shape[:2]
        s = self.patch
        if h < s or w < s:
            img = cv2.resize(img, (max(w, s), max(h, s)), interpolation=cv2.INTER_CUBIC)
            h, w = img.shape[:2]
        y, x = r.randint(0, h - s), r.randint(0, w - s)
        hr = img[y:y + s, x:x + s]
        if r.random() < 0.5: hr = hr[:, ::-1]
        if r.random() < 0.5: hr = hr[::-1]
        hr = np.ascontiguousarray(np.rot90(hr, r.randint(0, 3)))
        lr = degrade(hr, r, self.p)
        t = lambda a: torch.from_numpy(a.astype(np.float32) / 255).permute(2, 0, 1)
        return t(lr), t(hr)
