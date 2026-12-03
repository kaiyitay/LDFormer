r"""Cross-model AUROC summary.
"""

from __future__ import annotations

import sys
import matplotlib
import matplotlib.pyplot as plt
import numpy as np


def fp(p):
    e = int(np.floor(np.log10(p)))
    m = p / 10 ** e
    return f"$p = {m:.1f}{{\\times}}10^{{{e}}}$"


def run():
    """Run the analysis. Paths are the constants above."""
    matplotlib.use("Agg")
    OUT = sys.argv[1] if len(sys.argv) > 1 else "fig2.png"

    # label, grp, >=190 (auc, lo, hi, d, p), >=160 (same)
    ROWS = [
        ("LDFormer", 0,
         (.769, .757, .782, None, None),
         (.765, .755, .775, None, None)),
        ("PGS000890", 1,
         (.718, .704, .732, .052, 1.8e-13),
         (.693, .682, .704, .072, 1.98e-38)),
        ("Cohort-derived PRS", 1,
         (.693, .678, .707, .077, 3.51e-23),
         (.722, .711, .732, .044, 4.9e-13)),
        ("Additive LR (20,436)", 2,
         (.749, .735, .762, .021, 1.0e-4),
         (.731, .720, .742, .034, 7.7e-17)),
        ("Additive LR (620 leads)", 2,
         (.751, .738, .764, .019, 1.3e-4),
         (.729, .718, .739, .036, 3.9e-19)),
        ("Random forest", 2,
         (.734, .720, .748, .035, 2.1e-10),
         (.727, .716, .738, .038, 1.0e-21)),
    ]
    COL = {0: "#111111", 1: "#1f77b4", 2: "#d62728"}
    XLO, XHI = .665, .850
    pos = np.arange(len(ROWS))[::-1]
    fig, axs = plt.subplots(1, 2, sharey=True, figsize=(12, 4.0))
    for ax, k, ttl in zip(axs, (2, 3),
                          ("LDL-C $\\geq$190 vs <100 mg/dL",
                           "LDL-C $\\geq$160 vs <100 mg/dL")):
        ref = ROWS[0][k][0]
        ax.axvline(ref, color="#111111", ls="--", lw=1, zorder=0)
        for y, r in zip(pos, ROWS):
            auc, lo, hi, d, p = r[k]
            big = r[1] == 0
            ax.errorbar(auc, y, xerr=[[auc - lo], [hi - auc]],
                        fmt="o", color=COL[r[1]], capsize=3,
                        markersize=9 if big else 6,
                        lw=2.2 if big else 1.6)
            txt = f"{auc:.3f}" if d is None else (
                f"{auc:.3f}    $-${d:.3f}, {fp(p)}")
            ax.annotate(txt, (XHI - .004, y), ha="right",
                        va="center", fontsize=8,
                        weight="bold" if big else "normal")
        ax.set_xlim(XLO, XHI)
        ax.set_xticks([.68, .70, .72, .74, .76, .78])
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("AUROC (95% CI)")
        ax.grid(axis="x", alpha=.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    axs[0].set_yticks(pos)
    axs[0].set_yticklabels([r[0] for r in ROWS], fontsize=9)
    for t in axs[0].get_yticklabels():
        if t.get_text() == "LDFormer":
            t.set_weight("bold")
    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"[OK] {OUT}")


if __name__ == "__main__":
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        raise SystemExit("usage: python -m ldformer.comparison.figure [OUT.png]")
    run()
