"""Loss functions for retinal-vessel segmentation.

All losses take ``logit`` (B,1,H,W) and binary ``target`` (B,1,H,W) in [0,1].

The clDice part follows Shit et al., "clDice - a Novel Topology-Preserving
Loss Function for Tubular Structure Segmentation" (CVPR 2021), Sec. 4.1
Algorithm 1/2 and Appendix G.2 (the authors' reference PyTorch snippet).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- clDice
def soft_erode(img):
    """Grayscale erosion proxy: min-pool on a 3x1 vertical and a 1x3 horizontal
    window, then take the element-wise minimum (paper / Appendix G.2)."""
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def soft_dilate(img):
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def soft_open(img):
    return soft_dilate(soft_erode(img))


def soft_skel(img, iters=10):
    """Differentiable skeletonisation, Algorithm 1 of the clDice paper."""
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice(prob, target, iters=10, eps=1e-6):
    """Soft clDice similarity, Eq. (1)-(2) / Algorithm 2. Returns per-sample mean."""
    sp = soft_skel(prob, iters)
    st = soft_skel(target, iters)
    tprec = ((sp * target).sum((1, 2, 3)) + eps) / (sp.sum((1, 2, 3)) + eps)
    tsens = ((st * prob).sum((1, 2, 3)) + eps) / (st.sum((1, 2, 3)) + eps)
    out = 2 * tprec * tsens / (tprec + tsens + eps)
    return out.mean(), out


# --------------------------------------------------------------------------- legacy
def legacy_soft_skel(img, iters=8):
    """Skeleton proxy used in the earlier course run (kept ONLY to document the
    implementation gap that motivated this re-evaluation).  It is a plain iterated
    erosion: it never computes ``img - open(img)``, so it is NOT the clDice
    soft-skeleton and its output is not a centreline mass."""
    e = img
    for _ in range(iters):
        e = -F.max_pool2d(-e, 3, 1, 1)
    return e


# --------------------------------------------------------------------------- losses
def soft_dice(logit, target, eps=1.0):
    p = torch.sigmoid(logit)
    num = 2 * (p * target).sum((1, 2, 3)) + eps
    den = p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps
    return (1 - num / den).mean()


class BCEDice(nn.Module):
    """Baseline of the course run: BCE + soft Dice (w_dice=1)."""

    def __init__(self, w_dice=1.0):
        super().__init__()
        self.w_dice = w_dice

    def forward(self, logit, target):
        bce = F.binary_cross_entropy_with_logits(logit, target)
        return bce + self.w_dice * soft_dice(logit, target)


class BCEDiceClDice(nn.Module):
    """BCE + soft Dice + w_cld*(1 - soft clDice).  Same BCE+Dice term as
    ``BCEDice``; the only change is the added topology term."""

    def __init__(self, w_dice=1.0, w_cld=0.3, iters=10):
        super().__init__()
        self.w_dice, self.w_cld, self.iters = w_dice, w_cld, iters

    def forward(self, logit, target):
        bce = F.binary_cross_entropy_with_logits(logit, target)
        d = soft_dice(logit, target)
        p = torch.sigmoid(logit)
        cld, _ = soft_cldice(p, target, self.iters)
        return bce + self.w_dice * d + self.w_cld * (1 - cld)


class PaperLc(nn.Module):
    """Eq. (3) of the clDice paper: L = (1-a)(1-softDice) + a(1-softclDice)."""

    def __init__(self, alpha=0.5, iters=10):
        super().__init__()
        self.alpha, self.iters = alpha, iters

    def forward(self, logit, target):
        d = soft_dice(logit, target)
        p = torch.sigmoid(logit)
        cld, _ = soft_cldice(p, target, self.iters)
        return (1 - self.alpha) * d + self.alpha * (1 - cld)


class WidthWeightedBCEDice(nn.Module):
    """BCE+Dice with per-pixel weights emphasising thin vessels (course run w512)."""

    def __init__(self, w_dice=1.0, alpha=3.0):
        super().__init__()
        self.w_dice, self.alpha = w_dice, alpha

    def forward(self, logit, target):
        with torch.no_grad():
            t = target.detach()
            r = torch.zeros_like(t)
            for k in (3, 5, 7):
                r = r + F.avg_pool2d(t, k, 1, k // 2)
            r = r / 3.0
            w = 1.0 + self.alpha * (1.0 - r) * t
            w = w / w.mean().clamp_min(1e-6)
        bce = F.binary_cross_entropy_with_logits(logit, target, weight=w)
        return bce + self.w_dice * soft_dice(logit, target)


class LegacyClDice(nn.Module):
    """The earlier course-run implementation: BCE+Dice + 0.3*(1-clDice) but with
    ``legacy_soft_skel`` instead of soft-skeletonisation (kept for the ablation)."""

    def __init__(self, w_dice=1.0, w_cld=0.3, iters=8):
        super().__init__()
        self.w_dice, self.w_cld, self.iters = w_dice, w_cld, iters

    def forward(self, logit, target):
        bce = F.binary_cross_entropy_with_logits(logit, target)
        d = soft_dice(logit, target)
        p = torch.sigmoid(logit)
        sp = legacy_soft_skel(p, self.iters)
        st = legacy_soft_skel(target, self.iters)
        tprec = (sp * target).sum((1, 2, 3)) / (sp.sum((1, 2, 3)) + 1e-6)
        tsens = (st * p).sum((1, 2, 3)) / (st.sum((1, 2, 3)) + 1e-6)
        cld = (2 * tprec * tsens / (tprec + tsens + 1e-6)).mean()
        return bce + self.w_dice * d + self.w_cld * (1 - cld)


LOSSES = {
    "bcedice": lambda: BCEDice(1.0),
    "bcedicecldice": lambda: BCEDiceClDice(1.0, 0.3, 10),
    "bcedicecldice10": lambda: BCEDiceClDice(1.0, 1.0, 10),
    "lc05": lambda: PaperLc(0.5, 10),
    "wloss": lambda: WidthWeightedBCEDice(1.0, 3.0),
    "legacycldice": lambda: LegacyClDice(1.0, 0.3, 8),
}
