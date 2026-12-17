"""How much of the Dice depends on the (documented) scoring protocol?

Three readings of the same native probability map:
  G0_native : native-resolution Dice inside the FOV, no resampling
  G0_512    : organiser script reading -- pred & GT -> bilinear 512 -> (>0); Dice on 512
  G5_512    : stricter reading -- pred -> bilinear 512 -> (>0), GT -> nearest 512 -> (>0.5)
  Strict512 : both sides thresholded at 0.5 after bilinear resize (no dilation)
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load_raw  # noqa: E402
from metrics import dice_bin, official_encode  # noqa: E402
sys.path.insert(0, os.path.dirname(__file__))
from evaluate import IDS, load_oof  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def strict_encode(m, size=512):
    return (cv2.resize(m.astype(np.float32) * 255.0, (size, size),
                       interpolation=cv2.INTER_LINEAR) > 127.5).astype(np.uint8)


def main():
    res = {}
    for tag in ("ab512", "w512", "cldice512"):
        try:
            p = load_oof(tag, "t")
        except FileNotFoundError:
            continue
        per_thr = {}
        for thr in (0.40, 0.50):
            s = {"G0_native": [], "G0_512": [], "G5_512": [], "Strict512": []}
            for n in IDS:
                rgb, mk, fov = load_raw(n, "train")
                pn = ((p[n] > thr).astype(np.uint8) * fov)
                gt = (mk * fov).astype(np.uint8)
                s["G0_native"].append(dice_bin(pn, gt, fov))
                s["G0_512"].append(dice_bin(official_encode(pn), official_encode(gt)))
                s["G5_512"].append(dice_bin(official_encode(pn),
                                            (cv2.resize(gt.astype(np.float32), (512, 512),
                                                        interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)))
                s["Strict512"].append(dice_bin(strict_encode(pn), strict_encode(gt)))
            per_thr[str(thr)] = {k: float(np.mean(v)) for k, v in s.items()}
        res[tag] = per_thr
        print(tag, json.dumps(per_thr, indent=1))
    out = os.path.join(REPO, "results", "protocol_sensitivity.json")
    json.dump(res, open(out, "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
