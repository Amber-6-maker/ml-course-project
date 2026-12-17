"""Shared utilities: data loading, FOV, preprocessing, augmentation, RLE, Dice."""
import os
import glob
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = os.environ.get("VESSEL_DATA", r"D:\work_with_hermers\2\task4\data\segmentation")
IMG_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---------------------------------------------------------------- FOV
def fov_mask(rgb):
    """Estimate field-of-view mask from a fundus image (fundus disc)."""
    g = rgb[:, :, 1]
    gb = cv2.GaussianBlur(g, (5, 5), 0)
    _, th = cv2.threshold(gb, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = (th > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    if n > 1:
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        th = (lab == idx).astype(np.uint8)
    # fill interior holes
    h, w = th.shape
    ff = th.copy()
    ffmask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, ffmask, (0, 0), 1)
    th = th | (1 - ff)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k)
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, k2)
    # erode 2px: labels never touch the very rim, avoids edge bleed
    th = cv2.erode(th, np.ones((3, 3), np.uint8), iterations=1)
    return th.astype(np.uint8)


# ---------------------------------------------------------------- preprocess
_CLAHE = {}

def enhance(green):
    """CLAHE on the green channel -> uint8."""
    key = cv2.getTickCount()
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cl.apply(green)


def make_input(rgb, mode="g3"):
    """Build the network input image (H,W,3) uint8."""
    if mode == "rgb":
        return rgb.copy()
    g = rgb[:, :, 1]
    ge = enhance(g)
    if mode == "g3":
        return cv2.cvtColor(ge, cv2.COLOR_GRAY2RGB)
    if mode == "gr":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return np.stack([ge, g, gray], -1)
    raise ValueError(mode)


# ---------------------------------------------------------------- augmentation
def _rand_elastic(shape, alpha, sigma):
    h, w = shape
    dx = np.random.uniform(-1, 1, (h, w)).astype(np.float32)
    dy = np.random.uniform(-1, 1, (h, w)).astype(np.float32)
    dx = cv2.GaussianBlur(dx, (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(dy, (0, 0), sigma) * alpha
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    return (x + dx).astype(np.float32), (y + dy).astype(np.float32)


def augment(img, mask, fov, strong=True):
    h, w = img.shape[:2]
    # rotation (free angle) + scale, keep output size
    if np.random.rand() < 0.8:
        ang = np.random.uniform(0, 360)
        sc = np.random.uniform(0.85, 1.2)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        fov = cv2.warpAffine(fov, M, (w, h), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if np.random.rand() < 0.5:
        img, mask, fov = img[:, ::-1], mask[:, ::-1], fov[:, ::-1]
    if np.random.rand() < 0.5:
        img, mask, fov = img[::-1], mask[::-1], fov[::-1]
    img, mask, fov = [np.ascontiguousarray(a) for a in (img, mask, fov)]
    if strong and np.random.rand() < 0.3:
        ax, ay = _rand_elastic((h, w), np.random.uniform(8, 24), 12)
        img = cv2.remap(img, ax, ay, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.remap(mask, ax, ay, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        fov = cv2.remap(fov, ax, ay, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # photometric: only on green-ish channel stack; apply per-channel gain/gamma
    if strong:
        if np.random.rand() < 0.8:
            b = np.random.uniform(0.85, 1.15)
            c = np.random.uniform(0.85, 1.15)
            img = np.clip(img.astype(np.float32) * b + (c - 1) * 40, 0, 255)
        if np.random.rand() < 0.5:
            gm = np.random.uniform(0.7, 1.4)
            img = np.clip((img / 255.0) ** gm * 255.0, 0, 255)
        if np.random.rand() < 0.2:
            img = np.clip(img + np.random.normal(0, np.random.uniform(2, 8), img.shape), 0, 255)
        img = img.astype(np.uint8)
    return img, mask, fov


# ---------------------------------------------------------------- dataset
def load_split(split="train", size=None, input_mode="g3", aug=False, ids=None):
    """Return list of dicts with processed tensors."""
    out = []
    names = ids if ids is not None else [f"{i}" for i in range(1, 21)]
    for n in names:
        ip = os.path.join(ROOT, split, "image", f"{n}.jpg")
        rgb = cv2.cvtColor(cv2.imdecode(np.fromfile(ip, np.uint8), cv2.IMREAD_COLOR),
                           cv2.COLOR_BGR2RGB)
        fov = fov_mask(rgb)
        img = make_input(rgb, input_mode)
        mk = None
        lp = os.path.join(ROOT, "train", "label", f"{n}.jpg")
        if split == "train" and os.path.exists(lp):
            mk = (cv2.imdecode(np.fromfile(lp, np.uint8), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        if size is not None:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
            fov = cv2.resize(fov, (size, size), interpolation=cv2.INTER_NEAREST)
            if mk is not None:
                mk = (cv2.resize(mk, (size, size), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        if aug:
            img, mk, fov = augment(img, mk if mk is not None else np.zeros_like(fov), fov)
        # mask vessel pixels outside fov (they never exist)
        if mk is not None:
            mk = (mk * fov).astype(np.uint8)
        x = ((img.astype(np.float32) / 255.0) - IMG_MEAN) / IMG_STD
        out.append({
            "x": torch.from_numpy(x.transpose(2, 0, 1)).float(),
            "y": torch.from_numpy(mk[None].astype(np.float32)) if mk is not None else None,
            "fov": torch.from_numpy(fov[None].astype(np.float32)),
            "id": n,
        })
    return out


class SegDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        y = it["y"] if it["y"] is not None else torch.zeros_like(it["fov"])
        return it["x"], y, it["fov"]


# ---------------------------------------------------------------- metrics
def dice_np(pred, gt, mask=None):
    p = pred.astype(bool)
    g = gt.astype(bool)
    if mask is not None:
        m = mask.astype(bool)
        p = p & m
        g = g & m
    s = p.sum() + g.sum()
    if s == 0:
        return 1.0
    return 2.0 * (p & g).sum() / s


# ---------------------------------------------------------------- RLE (official)
def rle_encode(binary_512):
    """Exactly mirrors segmentation_to_csv.py: 1-based, row-major, sorted."""
    flat = (binary_512.reshape(-1) > 0).astype(np.uint8)
    dots = np.where(flat == 1)[0]
    runs = []
    prev = -2
    for b in dots:
        if b > prev + 1:
            runs.extend((int(b) + 1, 0))
        runs[-1] += 1
        prev = b
    return " ".join(str(r) for r in runs)


def rle_decode(s, shape=(512, 512)):
    out = np.zeros(shape[0] * shape[1], np.uint8)
    if isinstance(s, str) and s.strip():
        v = np.array(s.split(), dtype=np.int64)
        for st, ln in zip(v[0::2], v[1::2]):
            out[st - 1:st - 1 + ln] = 1
    return out.reshape(shape)


def official_pipeline(pred_prob_or_mask, size=512):
    """Replicate the organiser script: to grayscale 0/255, bilinear resize to 512,
    then anything >0 becomes foreground. Input: float prob or uint8 binary at any res."""
    if pred_prob_or_mask.dtype != np.uint8:
        h, w = pred_prob_or_mask.shape
        m = cv2.resize(pred_prob_or_mask.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
        return (m > 0).astype(np.uint8)
    return (cv2.resize(pred_prob_or_mask * 255, (size, size), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8)
