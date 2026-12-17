"""Metrics for the retinal-vessel project.

* official_encode / dice_official: replicate the organiser's scoring protocol
  (mask -> bilinear resize to 512 -> anything > 0 is foreground; applied to BOTH
  prediction and ground truth, as in the course run's established G0 protocol).
* topological metrics on the native-resolution masks:
    - clDice metric (centreline Dice, Shit et al. 2021 Eq. 1-2);
    - beta0 error  = |#components(pred) - #components(gt)|;
    - beta1 error  = |#holes(pred)     - #holes(gt)|;
    - thin-vessel recall: recall restricted to vessel pixels of radius <= 2px.
"""
import cv2
import numpy as np


# --------------------------------------------------------------------- protocol
def official_encode(mask_native, size=512):
    m = cv2.resize(np.asarray(mask_native, np.float32) * 255.0, (size, size),
                   interpolation=cv2.INTER_LINEAR)
    return (m > 0).astype(np.uint8)


def dice_bin(p, g, mask=None):
    p = p.astype(bool)
    g = g.astype(bool)
    if mask is not None:
        m = mask.astype(bool)
        p = p & m
        g = g & m
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else float(2.0 * (p & g).sum() / s)


# --------------------------------------------------------------------- topology
def skeleton(binary):
    """1-pixel centreline (Zhang-Suen thinning, scikit-image)."""
    from skimage.morphology import skeletonize
    return skeletonize(binary.astype(bool))


def cldice_metric(pred, gt, sk_pred=None, sk_gt=None):
    """Centreline Dice Eq. (1)-(2): tprec and tsens on binary skeletons."""
    if sk_pred is None:
        sk_pred = skeleton(pred)
    if sk_gt is None:
        sk_gt = skeleton(gt)
    tprec = ((sk_pred & gt.astype(bool)).sum() + 1e-6) / (sk_pred.sum() + 1e-6)
    tsens = ((sk_gt & pred.astype(bool)).sum() + 1e-6) / (sk_gt.sum() + 1e-6)
    return float(2 * tprec * tsens / (tprec + tsens + 1e-6))


def n_components(binary):
    n, _ = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    return n - 1


def n_holes(binary):
    """Holes = background components fully enclosed (4-connectivity)."""
    b = binary.astype(np.uint8)
    n, _ = cv2.connectedComponents((1 - b).astype(np.uint8), connectivity=4)
    return max(n - 2, 0)   # first background comp touches the border


def vessel_radius(gt, fov):
    """Approximate vessel half-width at each pixel via distance transform."""
    dist = cv2.distanceTransform(gt.astype(np.uint8), cv2.DIST_L2, 5)
    return dist


def topology_report(pred, gt, fov):
    """All native-space metrics for one image (pred/gt binary, fov mask)."""
    p = (pred.astype(bool) & fov.astype(bool))
    g = (gt.astype(bool) & fov.astype(bool))
    sk_p, sk_g = skeleton(p), skeleton(g)
    rad = vessel_radius(g.astype(np.uint8), fov)
    thin = g & (rad <= 2.0)
    out = {
        "dice_native": dice_bin(p, g),
        "cldice": cldice_metric(p, g, sk_p, sk_g),
        "comp_pred": int(n_components(p)),
        "comp_gt": int(n_components(g)),
        "b0_err": int(abs(n_components(p) - n_components(g))),
        "b1_err": int(abs(n_holes(p) - n_holes(g))),
        "skel_len_pred": int(sk_p.sum()),
        "skel_len_gt": int(sk_g.sum()),
    }
    out["thin_recall"] = float((p & thin).sum() / max(thin.sum(), 1))
    out["thin_share"] = float(thin.sum() / max(g.sum(), 1))
    return out
