"""Forest plot of paired bootstrap Dice deltas (512 group + 384 group)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results")
FIG = os.path.join(REPO, "figures")
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

e512 = json.load(open(os.path.join(RES, "oof_eval.json")))
e384 = json.load(open(os.path.join(RES, "oof_eval_384.json")))

# (label, bootstrap key 'A-B' meaning A minus B, sign to flip to the label's direction)
rows = [
    ("512: +clDice (λ=0.3)  -  ab512", "ab512-cldice512", -1, e512),
    ("512: w512 (宽度加权)  -  cldice512", "w512-cldice512", +1, e512),
    ("512: ab512  -  ens512", "ab512-ens512", +1, e512),
    ("384: 旧cldice384 (坏骨架)  -  base384", "base384-cldice384", -1, e384),
    ("384: cldice384fix (好骨架)  -  base384", "base384-cldice384fix", -1, e384),
    ("384: cldice384fix  -  旧cldice384", "cldice384-cldice384fix", -1, e384),
]
fig, ax = plt.subplots(figsize=(7.2, 3.3))
ys = np.arange(len(rows))[::-1]
for y, (lab, key, sign, ev) in zip(ys, rows):
    b = ev["bootstrap"][key]
    d = sign * b["delta_mean"] * 100
    ci = sorted([sign * b["ci95"][0] * 100, sign * b["ci95"][1] * 100])
    lo, hi = ci
    sig = not (lo <= 0 <= hi)
    c = "#2b6cb0" if sig else "#7a7a7a"
    ax.plot([lo, hi], [y, y], color=c, lw=1.6, zorder=2)
    ax.plot(d, y, "o", color=c, ms=6, zorder=3)
    ax.text(hi + 0.04, y, f"{d:+.2f}  [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=8.5)
ax.axvline(0, color="k", lw=0.8, ls="--")
ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in rows], fontsize=8.8)
ax.set_xlabel("成对 bootstrap 的 Dice(G0) 差值（百分点；TTA，1 万次重采样）", fontsize=9.5)
ax.set_xlim(-0.65, 1.55)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="x", labelsize=8.5)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig6_forest.png"), dpi=220, bbox_inches="tight")
print("saved fig6_forest.png")
