"""CPU unit tests for the clDice implementation (run: python tests/test_cldice.py)."""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from losses import (BCEDice, BCEDiceClDice, LegacyClDice, PaperLc,  # noqa: E402
                    soft_cldice, soft_skel)


def tube(n=64, r=3):
    """A straight horizontal tube of radius r (binary, float, 1,1,n,n)."""
    img = torch.zeros(1, 1, n, n)
    c = n // 2
    img[:, :, c - r:c + r + 1, 4:n - 4] = 1.0
    return img


def main():
    ok = []

    # 1. clDice(pred == gt) == 1
    g = tube()
    cld, _ = soft_cldice(g, g, 8)
    ok.append(("identity clDice==1", abs(cld.item() - 1.0) < 1e-4, cld.item()))

    # 2. soft skeleton is thin w.r.t. the tube: mass should be ~ one-pixel line
    s = soft_skel(g, 8)
    ratio = s.sum().item() / g.sum().item()
    ok.append(("soft skel mass << tube mass", ratio < 0.5, ratio))

    # 2b. legacy 'iterated erosion' is NOT a skeleton (mass collapses / differs)
    from losses import legacy_soft_skel
    sl = legacy_soft_skel(g, 8)
    ok.append(("legacy skel differs from soft skel",
               abs(sl.sum().item() - s.sum().item()) > 0.2 * s.sum().item(),
               (sl.sum().item(), s.sum().item())))

    # 3. a gap in the prediction lowers clDice more than Dice (topology signal)
    p = g.clone()
    p[:, :, :, 20:30] = 0.0                     # cut a 10px gap
    cld_gap, _ = soft_cldice(p, g, 8)
    inter = (p * g).sum()
    dice_gap = (2 * inter / (p.sum() + g.sum())).item()
    ok.append(("clDice < Dice on a cut", cld_gap.item() < dice_gap,
               (cld_gap.item(), dice_gap)))

    # 4. a fake side branch lowers Tprec: clDice < 1 while Dice stays high
    b = g.clone()
    b[:, :, 8:32, 32] = 1.0                     # vertical spur (false positive)
    cld_spur, _ = soft_cldice(b, g, 8)
    ok.append(("spur lowers clDice", cld_spur.item() < 0.999, cld_spur.item()))

    # 5. gradients flow through the soft skeleton to the logits
    logit = torch.zeros(1, 1, 64, 64, requires_grad=True)
    loss = BCEDiceClDice(w_cld=1.0)(logit, g)
    loss.backward()
    gr = logit.grad
    ok.append(("grad non-zero & finite", gr is not None and torch.isfinite(gr).all()
               and gr.abs().sum().item() > 0, float(gr.abs().sum())))

    # 6. all loss variants are finite and backprop on a batch of 2
    tgt = torch.cat([tube(64, 3), tube(64, 2)], 0)
    for name, fn in (("bcedice", BCEDice()), ("bcedicecldice", BCEDiceClDice()),
                     ("lc05", PaperLc(0.5)), ("legacy", LegacyClDice())):
        lg = torch.zeros(2, 1, 64, 64, requires_grad=True)
        l = fn(lg, tgt)
        l.backward()
        ok.append((f"{name} finite+grad", torch.isfinite(l) and lg.grad is not None, l.item()))

    # 7. soft_skel shift equivariance (shape kept away from the border)
    g3 = torch.zeros(1, 1, 96, 96)
    g3[:, :, 30:36, 20:70] = 1.0
    g3b = torch.roll(g3, shifts=5, dims=3)
    diff = (soft_skel(g3, 8) - torch.roll(soft_skel(g3b, 8), shifts=-5, dims=3)).abs().max()
    ok.append(("skel shift-equivariant", diff.item() < 1e-5, diff.item()))

    bad = 0
    for name, passed, val in ok:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {val}")
        bad += (not passed)
    print(f"\n{len(ok) - bad}/{len(ok)} passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
