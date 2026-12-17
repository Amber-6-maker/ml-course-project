"""Train a U-Net/ResNet34 segmenter with 5-fold CV on the 20 labelled fundus images.

The training protocol (encoder, augmentation, OneCycle schedule, folds) is kept
identical to the original course run so that a single variable -- the loss --
changes between the baseline and the clDice runs.

Usage:
  python scripts/train.py --tag cldice512 --size 512 --epochs 100 --bs 2 --loss bcedicecldice --reps 2
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import VesselDS, load_raw, dice_off, to_official  # noqa: E402
from losses import LOSSES  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_ROOT = os.environ.get("VESSEL_RUNS", os.path.join(REPO, "runs"))
os.makedirs(OUT_ROOT, exist_ok=True)
torch.backends.cudnn.benchmark = True

IMG_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], np.float32)


def build_model(arch, enc, enc_w, in_ch):
    kw = dict(encoder_name=enc, encoder_weights=enc_w, in_channels=in_ch, classes=1)
    if arch == "unet":
        return smp.Unet(**kw)
    if arch == "unetpp":
        return smp.UnetPlusPlus(**kw)
    if arch == "deeplab":
        return smp.DeepLabV3Plus(**kw)
    if arch == "fpn":
        return smp.FPN(**kw)
    raise ValueError(arch)


@torch.no_grad()
def predict_native(model, ids, size, mode, split="train", tta=False):
    """Return dict id -> probability at NATIVE resolution."""
    model.eval()
    res = {}
    for n in ids:
        rgb, mk, fov = load_raw(n, split)
        h, w = rgb.shape[:2]
        from common import make_input
        img = make_input(rgb, mode)
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        x = ((img.astype(np.float32) / 255.0) - IMG_MEAN) / IMG_STD
        t = torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).float().cuda()
        p = torch.sigmoid(model(t))
        if tta:
            p = p + torch.sigmoid(model(torch.flip(t, [3]))).flip([3])
            p = p + torch.sigmoid(model(torch.flip(t, [2]))).flip([2])
            p = p / 3.0
        p = p[0, 0].cpu().numpy()
        res[n] = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
    return res


def eval_official(probs, ids, thr):
    """Score in the organiser's 512x512 space (bilinear resize + `>0` on both sides)."""
    scores, scores_native = [], []
    for n in ids:
        rgb, mk, fov = load_raw(n, "train")
        p = (probs[n] > thr).astype(np.uint8)
        p512, f512 = to_official(p, rgb.shape[:2], fov)
        g512 = (cv2.resize(mk.astype(np.float32), (512, 512), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
        scores.append(dice_off(p512, g512, f512))
        pn = (p * fov).astype(bool)
        gn = (mk * fov).astype(bool)
        s = pn.sum() + gn.sum()
        scores_native.append(1.0 if s == 0 else 2.0 * (pn & gn).sum() / s)
    return float(np.mean(scores)), float(np.mean(scores_native)), scores


def make_folds(ids, k, seed):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(ids))
    folds = [[] for _ in range(k)]
    for j, i in enumerate(idx):
        folds[j % k].append(ids[i])
    return folds


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def train_fold(cfg, fold_ids_tr, fold_ids_va, fold_i):
    set_seed(cfg["seed"] + fold_i)
    model = build_model(cfg["arch"], cfg["enc"], cfg["enc_weights"], 3).cuda()
    if cfg.get("channels_last", True):
        model = model.to(memory_format=torch.channels_last)
    crit = LOSSES[cfg["loss"]]()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    ds = VesselDS(fold_ids_tr, size=cfg["size"], input_mode=cfg["mode"], train=True, aug=True,
                  reps=cfg.get("reps", 1), target=cfg.get("target", "native"))
    dl = DataLoader(ds, batch_size=cfg["bs"], shuffle=True, num_workers=0, drop_last=False, pin_memory=True)
    total = len(dl) * cfg["epochs"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total, pct_start=0.15)
    scaler = torch.cuda.amp.GradScaler()

    hist = []
    for ep in range(cfg["epochs"]):
        model.train()
        tot, nb = 0.0, 0
        for b in dl:
            x = b["x"].cuda(non_blocking=True).to(memory_format=torch.channels_last)
            y = b["y"].cuda(non_blocking=True)
            with torch.cuda.amp.autocast():
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            nb += 1
        if (ep + 1) % cfg["eval_every"] == 0 or ep == cfg["epochs"] - 1:
            probs = predict_native(model, fold_ids_va, cfg["size"], cfg["mode"])
            d_off, d_nat, _ = eval_official(probs, fold_ids_va, 0.5)
            hist.append({"ep": ep + 1, "loss": tot / max(nb, 1), "dice512": d_off, "diceNative": d_nat})
            if cfg["verbose"]:
                print(f"  f{fold_i} ep{ep+1:3d} loss {tot/max(nb,1):.4f} dice512 {d_off:.4f} "
                      f"diceNat {d_nat:.4f}", flush=True)

    probs = predict_native(model, fold_ids_va, cfg["size"], cfg["mode"], tta=False)
    probs_tta = predict_native(model, fold_ids_va, cfg["size"], cfg["mode"], tta=True)
    d = os.path.join(OUT_ROOT, cfg["tag"])
    os.makedirs(d, exist_ok=True)
    torch.save({"cfg": cfg, "sd": model.state_dict(), "val": fold_ids_va},
               os.path.join(d, f"fold{fold_i}.pt"))
    return {"fold": fold_i, "val_ids": fold_ids_va, "hist": hist, "probs": probs, "probs_tta": probs_tta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--arch", default="unet")
    ap.add_argument("--enc", default="resnet34")
    ap.add_argument("--enc_weights", default="imagenet")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--loss", default="bcedice")
    ap.add_argument("--mode", default="g3")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only_fold", type=int, default=-1)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--target", default="native", choices=["native", "official"])
    ap.add_argument("--verbose", type=int, default=1)
    cfg = vars(ap.parse_args())

    ids = [str(i) for i in range(1, 21)]
    folds = make_folds(ids, cfg["folds"], cfg["seed"])
    t0 = time.time()
    results = []
    for fi in range(cfg["folds"]):
        if cfg["only_fold"] >= 0 and fi != cfg["only_fold"]:
            continue
        va = folds[fi]
        tr = [x for x in ids if x not in va]
        print(f"[{cfg['tag']}] fold {fi}: train {len(tr)} val {len(va)}", flush=True)
        r = train_fold(cfg, tr, va, fi)
        d_off, d_nat, per = eval_official(r["probs"], r["val_ids"], 0.5)
        d_off_t, d_nat_t, _ = eval_official(r["probs_tta"], r["val_ids"], 0.5)
        print(f"  fold{fi} OOF dice512 {d_off:.4f} | TTA {d_off_t:.4f} | native {d_nat:.4f}", flush=True)
        np.savez(os.path.join(OUT_ROOT, cfg["tag"], f"probs_fold{fi}.npz"),
                 **{f"p_{k}": v.astype(np.float16) for k, v in r["probs"].items()},
                 **{f"t_{k}": v.astype(np.float16) for k, v in r["probs_tta"].items()})
        results.append({"fold": fi, "val": r["val_ids"], "dice512": d_off, "dice512_tta": d_off_t,
                        "diceNative": d_nat, "diceNative_tta": d_nat_t, "hist": r["hist"],
                        "per_id": per})

    if results:
        mo = float(np.mean([r["dice512"] for r in results]))
        mt = float(np.mean([r["dice512_tta"] for r in results]))
        mn = float(np.mean([r["diceNative"] for r in results]))
        print(f"\n[{cfg['tag']}] MEAN OOF dice512 = {mo:.4f} | TTA {mt:.4f} | native {mn:.4f} | "
              f"{time.time()-t0:.0f}s")
        json.dump({"cfg": cfg, "mean_dice512": mo, "mean_dice512_tta": mt, "mean_native": mn,
                   "folds": results}, open(os.path.join(OUT_ROOT, cfg["tag"], "summary.json"), "w"),
                  indent=1)


if __name__ == "__main__":
    main()
