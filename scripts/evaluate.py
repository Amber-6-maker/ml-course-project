"""Unified re-evaluation of OOF probability maps.

Everything is scored with ONE protocol (the course run's G0):
   pred -> thr -> *fov -> bilinear resize 512 -> (>0) ; gt -> *fov -> resize 512 -> (>0)
   Dice on the 512 grid (outside FOV is zero on both sides)
plus native-resolution topological diagnostics (clDice metric, Betti errors, thin recall).

Usage:
  python scripts/evaluate.py --tags ab512 w512 ens512 cldice512 cldice384fix
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load_raw  # noqa: E402
from metrics import (cldice_metric, dice_bin, n_components, n_holes,  # noqa: E402
                     official_encode, skeleton, topology_report, vessel_radius)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LEGACY = os.environ.get("VESSEL_LEGACY_RUNS", r"D:\work_with_hermers\2\task4\runs")
RUNS = os.environ.get("VESSEL_RUNS", os.path.join(REPO, "runs"))
IDS = [str(i) for i in range(1, 21)]
THRS = [round(0.28 + 0.02 * i, 2) for i in range(19)]  # 0.28 .. 0.64


def load_oof(tag, which="p"):
    """Average probabilities per image over every fold file that contains it."""
    for base in (RUNS, LEGACY):
        d = os.path.join(base, tag)
        if os.path.isdir(d):
            break
    else:
        raise FileNotFoundError(tag)
    acc = {}
    for f in sorted(os.listdir(d)):
        if f.startswith("probs_fold") and f.endswith(".npz"):
            z = np.load(os.path.join(d, f))
            for k in z.files:
                if k.startswith(which + "_"):
                    acc.setdefault(k[2:], []).append(z[k].astype(np.float32))
    return {k: np.mean(np.stack(v), 0) for k, v in acc.items()}


def ensemble(tag_a, tag_b, pa, pb):
    return {n: 0.5 * (pa[n] + pb[n]) for n in pa}


def official_scores(probs, thr):
    per = {}
    for n in IDS:
        rgb, mk, fov = load_raw(n, "train")
        p = (probs[n] > thr).astype(np.uint8) * fov
        g = (mk * fov).astype(np.uint8)
        per[n] = dice_bin(official_encode(p), official_encode(g))
    return per


def native_report(probs, thr):
    per = {}
    for n in IDS:
        rgb, mk, fov = load_raw(n, "train")
        p = ((probs[n] > thr).astype(np.uint8) * fov)
        per[n] = topology_report(p, mk, fov)
    return per


def summarize(tag, probs, out_dir):
    sweep = {}
    for t in THRS:
        per = official_scores(probs, t)
        sweep[str(t)] = {"mean_dice": float(np.mean(list(per.values()))),
                         "per_image": per}
    best_t = max(sweep, key=lambda k: sweep[k]["mean_dice"])
    thr_best = float(best_t)
    rep = native_report(probs, thr_best)
    agg = {}
    for k in rep[IDS[0]]:
        agg[k] = float(np.mean([rep[n][k] for n in IDS]))
    d50 = sweep["0.5"]["mean_dice"]
    res = {
        "tag": tag,
        "thr_best": thr_best,
        "dice_official_best": sweep[best_t]["mean_dice"],
        "dice_official_at_050": d50,
        "sweep": {k: v["mean_dice"] for k, v in sweep.items()},
        "native_at_best": agg,
        "per_image_dice_best": sweep[best_t]["per_image"],
        "per_image_native": rep,
    }
    print(f"{tag:14s} thr*={thr_best:.2f}  Dice(official)={res['dice_official_best']:.4f} "
          f"@0.5={d50:.4f}  native={agg['dice_native']:.4f}  clDice={agg['cldice']:.4f} "
          f"b0err={agg['b0_err']:.2f} b1err={agg['b1_err']:.2f} thinRec={agg['thin_recall']:.4f}")
    return res


def paired_bootstrap(pa, pb, t=20000, seed=0):
    """Paired bootstrap over the 20 OOF images: mean Dice difference (a - b)."""
    a = np.array([pa[n] for n in IDS])
    b = np.array([pb[n] for n in IDS])
    d = a - b
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(t, len(d)))
    boot = d[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"delta_mean": float(d.mean()), "ci95": [float(lo), float(hi)],
            "p_delta_le_0": float((boot <= 0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["ab512", "w512"])
    ap.add_argument("--out", default=os.path.join(REPO, "results", "oof_eval.json"))
    ap.add_argument("--which", default="p", choices=["p", "t"])
    args = ap.parse_args()

    probs = {}
    for t in args.tags:
        probs[t] = load_oof(t, args.which)
    if "ab512" in probs and "w512" in probs:
        probs["ens512"] = ensemble("ab512", "w512", probs["ab512"], probs["w512"])

    results = {}
    for t, p in probs.items():
        results[t] = summarize(t, p, os.path.join(REPO, "results"))

    # paired bootstrap on the best threshold of each tag
    boot = {}
    pb = {}
    for t in results:
        pb[t] = official_scores(probs[t], results[t]["thr_best"])
    tags = list(results)
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            ka, kb = tags[i], tags[j]
            boot[f"{ka}-{kb}"] = paired_bootstrap(pb[ka], pb[kb])
            print(f"bootstrap {ka} - {kb}: delta={boot[f'{ka}-{kb}']['delta_mean']:+.4f} "
                  f"CI95={np.round(boot[f'{ka}-{kb}']['ci95'], 4)} "
                  f"P(<=0)={boot[f'{ka}-{kb}']['p_delta_le_0']:.3f}")

    out = {"protocol": "G0: both pred and GT -> billinear resize 512 -> >0, Dice on 512 grid",
           "tags": results, "bootstrap": boot}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
