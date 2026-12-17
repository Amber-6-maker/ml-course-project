"""Dataset that mirrors the organiser's scoring pipeline exactly."""
import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from common import ROOT, IMG_MEAN, IMG_STD, fov_mask, make_input, augment

_CACHE = {}


def load_raw(n, split="train"):
    key = (split, n)
    if key in _CACHE:
        return _CACHE[key]
    ip = os.path.join(ROOT, split, "image", f"{n}.jpg")
    rgb = cv2.cvtColor(cv2.imdecode(np.fromfile(ip, np.uint8), cv2.IMREAD_COLOR),
                       cv2.COLOR_BGR2RGB)
    fov = fov_mask(rgb)
    mk = None
    if split == "train":
        lp = os.path.join(ROOT, "train", "label", f"{n}.jpg")
        mk = (cv2.imdecode(np.fromfile(lp, np.uint8), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        mk = (mk * fov).astype(np.uint8)
    _CACHE[key] = (rgb, mk, fov)
    return _CACHE[key]


class VesselDS(Dataset):
    """target='native' -> GT at native resolution; target='official' -> GT already put
    through the organiser's bilinear-512 + `>0` pipeline, so training and scoring agree."""

    def __init__(self, ids, size=384, input_mode="g3", train=True, aug=True, split="train", reps=1,
                 target="native"):
        self.ids = list(ids) * reps
        self.size = size
        self.mode = input_mode
        self.train = train
        self.aug = aug and train
        self.split = split
        self.target = target
        self._off_cache = {}
        for n in ids:
            load_raw(n, split)

    def _official_gt(self, n, mk):
        """GT through the organiser's pipeline (bilinear-512, >0). Input must be the
        UN-augmented native mask; cached per image id."""
        if n not in self._off_cache:
            m = cv2.resize(mk.astype(np.float32) * 255.0, (512, 512), interpolation=cv2.INTER_LINEAR)
            self._off_cache[n] = (m > 0).astype(np.float32)
        return self._off_cache[n]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        n = self.ids[i]
        rgb, mk, fov = load_raw(n, self.split)
        img = make_input(rgb, self.mode)
        # official-target GT must be computed on the ORIGINAL native mask, before augmentation
        if self.target == "official" and mk is not None:
            mk = self._official_gt(n, mk)
        if self.aug:
            m0 = mk if mk is not None else np.zeros_like(fov)
            img, m0, fov2 = augment(img, m0.astype(np.uint8), fov)
            mk2 = m0 if self.train else None
        else:
            fov2 = fov
            mk2 = mk
        s = self.size
        img = cv2.resize(img, (s, s), interpolation=cv2.INTER_LINEAR)
        fov2 = cv2.resize(fov2, (s, s), interpolation=cv2.INTER_NEAREST)
        x = ((img.astype(np.float32) / 255.0) - IMG_MEAN) / IMG_STD
        out = {"x": torch.from_numpy(x.transpose(2, 0, 1).copy()).float(),
               "fov": torch.from_numpy(fov2[None].copy()).float(),
               "id": n}
        if mk2 is not None:
            mk2 = cv2.resize(mk2.astype(np.float32), (s, s), interpolation=cv2.INTER_LINEAR)
            mk2 = (mk2 > 0.5).astype(np.float32) * fov2
            out["y"] = torch.from_numpy(mk2[None].copy()).float()
        return out


# ---------------------------------------------------------------- official-space eval
def to_official(binary_native, native_hw, fov_native, size=512):
    """binary @ native -> bilinear resize 512 -> >0, exactly like segmentation_to_csv.py."""
    b = cv2.resize(binary_native.astype(np.float32) * 255, (size, size), interpolation=cv2.INTER_LINEAR)
    f = cv2.resize(fov_native.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    return (b > 0.5).astype(np.uint8), (f > 0.5).astype(np.uint8)


def dice_off(pred_bin, gt_bin, fov_bin=None):
    p = pred_bin.astype(bool)
    g = gt_bin.astype(bool)
    if fov_bin is not None:
        m = fov_bin.astype(bool)
        p = p & m
        g = g & m
    s = p.sum() + g.sum()
    if s == 0:
        return 1.0
    return 2.0 * (p & g).sum() / s
