"""Data-level audit of the 20 labelled fundus images (native resolution).

Outputs results/data_audit.json with per-image and aggregate statistics:
image size, FOV area share, vessel pixel share, vessel radius distribution
(distance transform at the GT centreline), GT topology (components, holes,
skeleton length), and label agreement with the FOV.
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load_raw  # noqa: E402
from metrics import n_components, n_holes, skeleton, vessel_radius  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IDS = [str(i) for i in range(1, 21)]


def main():
    rows = {}
    for n in IDS:
        rgb, mk, fov = load_raw(n, "train")
        h, w = rgb.shape[:2]
        f = fov.astype(bool)
        g = (mk.astype(bool) & f)
        rad = vessel_radius(g.astype(np.uint8), fov)
        sk = skeleton(g)
        # radius at centreline pixels = typical half-width of each vessel
        core = rad[sk] if sk.sum() > 0 else np.array([0.0])
        rows[n] = {
            "h": int(h), "w": int(w),
            "fov_share": float(f.mean()),
            "vessel_share_in_fov": float(g.sum() / max(f.sum(), 1)),
            "gt_pixels": int(g.sum()),
            "gt_components": int(n_components(g)),
            "gt_holes": int(n_holes(g)),
            "skel_len": int(sk.sum()),
            "radius_on_skel_mean": float(core.mean()),
            "radius_on_skel_median": float(np.median(core)),
            "radius_gt_px_le1": float((rad[g] <= 1.0).mean()),
            "radius_gt_px_le2": float((rad[g] <= 2.0).mean()),
            "radius_gt_px_gt3": float((rad[g] > 3.0).mean()),
        }
    agg = {}
    for k in rows[IDS[0]]:
        agg[k] = float(np.mean([rows[n][k] for n in IDS]))
    out = {"per_image": rows, "mean": agg}
    p = os.path.join(REPO, "results", "data_audit.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(out, open(p, "w"), indent=1)
    print(json.dumps(agg, indent=1))
    print("saved", p)


if __name__ == "__main__":
    main()
