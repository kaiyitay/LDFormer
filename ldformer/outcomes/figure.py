r"""Decile and odds-ratio panels.
"""

from __future__ import annotations

import glob, json, os, sys
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter


def onm(s):
    """Outcome key ignoring underscores/case."""
    return str(s).replace("_", "").lower()


def sty(s):
    for k, v in STY.items():
        if k in str(s).lower():
            return v
    return ("#555555", str(s))


def fp(p):
    if p is None or p != p:
        return "p n/a"
    e = int(np.floor(np.log10(p)))
    m = p / 10 ** e
    return f"$p={m:.1f}{{\\times}}10^{{{e}}}$"


def find(pre):
    """(key, label, path, stem, incident) per stratum."""
    hits = sorted(glob.glob(f"{ROOT}/*/{pre}*.tsv"))
    hits += sorted(glob.glob(f"{ROOT}/{pre}*.tsv"))
    out = []
    for p in hits:
        st = os.path.basename(p)[len(pre):-4]
        thr = "190" if "190" in st else "160"
        inc = "incident" in st.lower()
        txt = (f"LDL-C $\\geq${thr} vs <100 mg/dL"
               + (", incident" if inc else ""))
        out.append(((0 if thr == "190" else 1, int(inc)),
                    txt, p, st, inc))
    return sorted(out)


def wil(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def order(sc):
    return sorted(sc, key=lambda s: (
        0 if "vit" in str(s).lower() else 1, str(s)))


def run():
    """Run the analysis. Paths are the constants above."""
    # Module-level helpers read these.
    global ROOT, STY
    matplotlib.use("Agg")
    ROOT, OUT = sys.argv[1], sys.argv[2]
    OC = sys.argv[3] if len(sys.argv) > 3 else "Premature_CAD"
    STY = {"vit": ("#1f77b4", "LDFormer"),
           "prs": ("#ff7f0e", "PGS000890")}
    ADJ = "adj_age_sex_ldl"
    S = [x for x in find("decile_prevalence_") if not x[4]]
    fig, axs = plt.subplots(1, len(S), sharey=True,
                            figsize=(5.2 * len(S), 4.4))
    axs = np.atleast_1d(axs)
    for ax, (_, txt, path, st, _) in zip(axs, S):
        d = pd.read_csv(path, sep="\t")
        d = d[d.outcome.map(onm) == onm(OC)]
        if d.empty:
            raise SystemExit(
                f"[ERR] no rows outcome={OC} in {path}; present: "
                f"{sorted(pd.read_csv(path, sep=chr(9)).outcome.unique())}")
        js = f"{os.path.dirname(path)}/comorbidity_{st}.json"
        tr = (json.load(open(js))["trend_tests"]
              if os.path.exists(js) else {})
        bits = []
        ords = order(d.score.unique())
        for j, sc in enumerate(ords):
            off = (j - (len(ords) - 1) / 2) * .16
            c = d[d.score == sc].sort_values("bin")
            col, nm = sty(sc)
            pr = c.prevalence.values * 100
            ci = np.array([wil(int(a), int(b)) for a, b
                           in zip(c.events, c.n)]) * 100
            ax.errorbar(c.bin + off, pr,
                        yerr=[pr - ci[:, 0], ci[:, 1] - pr],
                        color=col, marker="o", capsize=2.5,
                        label=nm)
            t = {k.replace("_", ""): v
                 for k, v in tr.get(sc, {}).items()}
            bits.append(
                f"{nm} {fp(t.get(OC.replace('_', ''), {}).get('p'))}")
        ax.set_title(f"{txt}\n" + "  ".join(bits), fontsize=9)
        ax.set_xlabel("Predicted-risk decile")
        ax.set_xticks(range(1, 11))
        ax.grid(alpha=.25)
    axs[0].set_ylabel(f"{OC.replace('_', ' ')} prevalence (%)")
    axs[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}a.png", dpi=200, bbox_inches="tight")
    print(f"[OK] {OUT}a.png")

    # ---- (b) odds-ratio forest, all strata ----
    rows = []
    for _, txt, path, _, _ in find("assoc_models_"):
        d = pd.read_csv(path, sep="\t")
        d = d[(d.outcome.map(onm) == onm(OC))
              & (d.model == ADJ)]
        if d.empty:
            raise SystemExit(
                f"[ERR] no rows outcome={OC} model={ADJ} in {path}")
        for sc in order(d.score.unique()):
            r = d[d.score == sc].iloc[0]
            rows.append((txt, *sty(sc), r.or_per_sd, r.or_lo,
                         r.or_hi, r.p_value))
    rows = rows[::-1]
    xmax = max(r[5] for r in rows)
    fig, ax = plt.subplots(figsize=(9, .46 * len(rows) + 1.8))
    for i, (txt, col, nm, o, lo, hi, p) in enumerate(rows):
        ax.errorbar(o, i, xerr=[[o - lo], [hi - o]], fmt="o",
                    color=col, capsize=3)
        ax.annotate(f"{o:.2f} [{lo:.2f}-{hi:.2f}]  {fp(p)}",
                    (1.02, i), xycoords=("axes fraction", "data"),
                    va="center", fontsize=8, annotation_clip=False)
    ax.axvline(1, color="k", lw=1)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([f"{r[0]} \u2014 {r[2]}" for r in rows])
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(ScalarFormatter())
    ax.set_xlim(right=xmax * 1.06)
    ax.set_xlabel("Odds ratio per 1 SD (95% CI)")
    ax.set_title(f"{OC.replace('_', ' ')}, "
                 "adjusted for age, sex and LDL-C")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig(f"{OUT}b.png", dpi=200, bbox_inches="tight")
    print(f"[OK] {OUT}b.png")


if __name__ == "__main__":
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        raise SystemExit("usage: python -m ldformer.outcomes.figure "
                         "OUTCOMES_DIR OUT_PREFIX [OUTCOME]")
    run()
