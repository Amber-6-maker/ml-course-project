"""Generate all report figures (results/*.json + runs/*/probs_fold*.npz -> figures/*.png)."""
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load_raw  # noqa: E402
from losses import legacy_soft_skel, soft_skel  # noqa: E402
from metrics import (cldice_metric, dice_bin, n_components, n_holes,  # noqa: E402
                     official_encode, skeleton, topology_report)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG = os.path.join(REPO, "figures")
RES = os.path.join(REPO, "results")
os.makedirs(FIG, exist_ok=True)
IDS = [str(i) for i in range(1, 21)]
C_BASE, C_CLD, C_GT, C_RED, C_BLUE = "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#4c72b0"


def _oof(tag, which="t"):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ev", os.path.join(REPO, "scripts", "evaluate.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev.load_oof(tag, which)


def fig_data():
    audit = json.load(open(os.path.join(RES, "data_audit.json")))
    rgb, mk, fov = load_raw("12", "train")
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.9), gridspec_kw={"width_ratios": [1.05, 1.05, 1.15]})
    ax[0].imshow(rgb)
    ax[0].set_title("(a) 输入图像 id=12（565×584）", fontsize=10)
    ax[0].axis("off")
    g = mk * fov
    ax[1].imshow(rgb)
    ax[1].imshow(np.ma.masked_where(g == 0, g), cmap="autumn", alpha=0.75, vmin=0, vmax=1)
    ax[1].set_title("(b) 标签与 FOV 掩膜（橙=血管）", fontsize=10)
    ax[1].axis("off")
    # radius histogram
    rad_all = []
    for n in IDS:
        r, m, f = load_raw(n, "train")
        from metrics import vessel_radius
        rad = vessel_radius((m.astype(bool) & f.astype(bool)).astype(np.uint8), f)
        rad_all.append(rad[(m.astype(bool) & f.astype(bool))])
    rad_all = np.concatenate(rad_all)
    edges = [1.0, 2.0, 3.0, 5.0]
    masks = [rad_all <= 1.0,
             (rad_all > 1.0) & (rad_all <= 2.0),
             (rad_all > 2.0) & (rad_all <= 3.0),
             (rad_all > 3.0) & (rad_all <= 5.0),
             rad_all > 5.0]
    h = [m.mean() * 100 for m in masks]
    lab = ["≤1px", "1–2px", "2–3px", "3–5px", ">5px"]
    ax[2].bar(lab, h, color=[C_RED, "#e39090", "#f0c27b", C_GT, "#2f6f4e"])
    for i, v in enumerate(h):
        ax[2].text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8.5)
    ax[2].set_ylim(0, 66)
    ax[2].set_title("(c) 血管像素的半宽（距离变换）分布", fontsize=10)
    ax[2].set_ylabel("像素占比 (%)", fontsize=9)
    ax[2].tick_params(labelsize=8.5)
    ax[2].grid(axis="y", alpha=0.25)
    for s in ["top", "right"]:
        ax[2].spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig1_data.png"), dpi=220)
    plt.close()


def fig_skeleton():
    """Synthetic 6-px tube: correct soft skeleton vs the legacy iterative-erosion version."""
    n = 96
    g = torch.zeros(1, 1, n, n)
    yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    g[0, 0][(yy - 48).abs() <= 3] = 1.0      # horizontal tube r=3
    g[0, 0][(xx - 48).abs() <= 3] = 1.0      # vertical tube r=3  -> cross
    sk_new = soft_skel(g, 10)
    sk_old = legacy_soft_skel(g, 8)
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.5))
    ax[0].imshow(g[0, 0], cmap="gray_r"); ax[0].set_title("(a) 合成血管（半径 3px）", fontsize=10)
    ax[1].imshow(sk_new[0, 0], cmap="magma"); ax[1].set_title(
        f"(b) 论文软骨架 soft_skel：质量 {sk_new.sum():.1f}", fontsize=10)
    ax[2].imshow(sk_old[0, 0], cmap="magma", vmin=0, vmax=float(sk_new.sum()))
    ax[2].set_title(f"(c) 旧实现（迭代腐蚀，8×）：质量 {sk_old.sum():.1f}", fontsize=10)
    for a in ax:
        a.axis("off")
        a.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig2_skeleton.png"), dpi=200, bbox_inches="tight")
    plt.close()
    return float(sk_new.sum()), float(sk_old.sum())


def fig_protocol():
    ps = json.load(open(os.path.join(RES, "protocol_sensitivity.json")))
    keys = ["G0_native", "Strict512", "G0_512", "G5_512"]
    names = ["原生分辨率", "两侧 0.5 严格阈值", "G0：两侧 >0", "预测>0 / GT 0.5"]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    x = np.arange(len(keys))
    ev = json.load(open(os.path.join(RES, "oof_eval.json")))
    for i, tag in enumerate(["ab512", "w512"]):
        if tag not in ps:
            continue
        thrk = str(ev["tags"][tag]["thr_best"])
        v = [ps[tag][thrk][k] for k in keys]
        ax.bar(x + (i - 0.5) * 0.34, v, 0.34, label=f"{tag}（thr={thrk}）",
               color=[C_BASE, C_CLD][i])
        for xi, vi in zip(x + (i - 0.5) * 0.34, v):
            ax.text(xi, vi + 0.004, f"{vi:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0.7, 0.86); ax.set_ylabel("Dice（512 网格口径）", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig3_protocol.png"), dpi=220)
    plt.close()


def fig_metrics(tags=("ab512", "w512", "cldice512")):
    ev = json.load(open(os.path.join(RES, "oof_eval.json")))
    tags = [t for t in tags if t in ev["tags"]]
    keys = ["dice_official_best", "cldice", "thin_recall"]
    names = ["Dice（G0, 最优阈值）", "clDice 指标（原生）", "细血管召回"]
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    x = np.arange(len(keys))
    w = 0.8 / len(tags)
    cols = {"ab512": C_BASE, "w512": "#8172b2", "ens512": C_GT, "cldice512": C_CLD}
    for i, t in enumerate(tags):
        v = [ev["tags"][t]["dice_official_best"], ev["tags"][t]["native_at_best"]["cldice"],
             ev["tags"][t]["native_at_best"]["thin_recall"]]
        ax.bar(x + (i - (len(tags) - 1) / 2) * w, v, w, label=t, color=cols.get(t, C_BLUE))
        for xi, vi in zip(x + (i - (len(tags) - 1) / 2) * w, v):
            ax.text(xi, vi + 0.004, f"{vi:.3f}", ha="center", fontsize=7.2)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0.6, 0.92); ax.grid(axis="y", alpha=0.25)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False, ncol=len(tags))
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig5_metrics.png"), dpi=220)
    plt.close()


def fig_qual(tags=("ab512", "cldice512")):
    ev = json.load(open(os.path.join(RES, "oof_eval.json")))
    tags = [t for t in tags if t in ev["tags"]]
    probs = {t: _oof(t, "t") for t in tags}
    ids = ["12", "5"]
    fig, axes = plt.subplots(len(ids), 3 + len(tags), figsize=(16, 6.4))
    for r, n in enumerate(ids):
        rgb, mk, fov = load_raw(n, "train")
        g = (mk * fov).astype(bool)
        axes[r][0].imshow(rgb); axes[r][0].set_title(f"id={n} 原图", fontsize=9.5)
        axes[r][1].imshow(g, cmap="gray"); axes[r][1].set_title("标签", fontsize=9.5)
        # skeleton overlay on gt
        sk = skeleton(g)
        axes[r][2].imshow(rgb)
        axes[r][2].imshow(np.ma.masked_where(~sk, sk), cmap="spring", alpha=0.9)
        axes[r][2].set_title("真值中心线（1 px 骨架）", fontsize=9.5)
        for c, t in enumerate(tags):
            thr = ev["tags"][t]["thr_best"]
            p = (probs[t][n] > thr) * fov
            err = np.zeros(g.shape + (3,), np.float32)
            err[..., 0] = (p.astype(bool) & ~g)      # FP red
            err[..., 2] = (g & ~p.astype(bool))      # FN blue
            axes[r][3 + c].imshow(err)
            rr = topology_report(p.astype(np.uint8), mk, fov)
            axes[r][3 + c].set_title(
                f"{t}: Dice={rr['dice_native']:.3f} clDice={rr['cldice']:.3f} β0err={rr['b0_err']}",
                fontsize=8.6)
    for a in axes.ravel():
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig4_qual.png"), dpi=200)
    plt.close()


def fig_scatter(tags=("ab512", "cldice512")):
    ev = json.load(open(os.path.join(RES, "oof_eval.json")))
    tags = [t for t in tags if t in ev["tags"]]
    if len(tags) < 2:
        return
    pa, pb = ev["tags"][tags[0]]["per_image_dice_best"], ev["tags"][tags[1]]["per_image_dice_best"]
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.8))
    xa = [pa[n] for n in IDS]; xb = [pb[n] for n in IDS]
    ax[0].plot([0.6, 0.9], [0.6, 0.9], "k--", lw=1, alpha=0.5)
    ax[0].scatter(xa, xb, s=26, c=C_BLUE)
    for n, a, b in zip(IDS, xa, xb):
        if abs(a - b) > 0.02 or a < 0.75:
            ax[0].annotate(n, (a, b), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax[0].set_xlabel(f"{tags[0]} 每图 Dice", fontsize=9); ax[0].set_ylabel(f"{tags[1]} 每图 Dice", fontsize=9)
    ax[0].set_title("(a) 逐图配对对比（G0 口径）", fontsize=9.5)
    # per-image clDice metric
    ca = [ev["tags"][tags[0]]["per_image_native"][n]["cldice"] for n in IDS]
    cb = [ev["tags"][tags[1]]["per_image_native"][n]["cldice"] for n in IDS]
    idx = np.arange(len(IDS))
    ax[1].plot(idx, ca, "o-", ms=3.5, lw=0.9, label=tags[0], color=C_BASE)
    ax[1].plot(idx, cb, "s-", ms=3.5, lw=0.9, label=tags[1], color=C_CLD)
    ax[1].set_xticks(idx); ax[1].set_xticklabels(IDS, fontsize=7)
    ax[1].set_xlabel("图像编号", fontsize=9); ax[1].set_ylabel("clDice 指标", fontsize=9)
    ax[1].set_title("(b) 逐图 clDice 指标", fontsize=9.5)
    ax[1].legend(fontsize=7.5, frameon=False)
    ax[1].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig6_scatter.png"), dpi=220)
    plt.close()


if __name__ == "__main__":
    print("skeleton masses:", fig_skeleton())
    fig_data()
    fig_protocol()
    fig_metrics()
    fig_qual()
    fig_scatter()
    print("figures ->", FIG)
