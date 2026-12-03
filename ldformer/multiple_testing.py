r"""Benjamini-Hochberg adjustment.
"""

from __future__ import annotations

import argparse
import glob
import os
import numpy as np
import pandas as pd
EFFECT_COLS = ("or_per_sd", "hr_per_sd")


def bh(p):
    """Benjamini-Hochberg q-values.

    Missing p-values are excluded from the family and get a
    missing q-value.
    """
    p = np.asarray(p, dtype=float)
    out = np.full(p.size, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = pv.size
    if n == 0:
        return out
    order = np.argsort(pv)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = n - rank
        prev = min(prev, pv[i] * n / k)
        q[i] = prev
    out[ok] = np.clip(q, 0, 1)
    return out


def find_tables(roots, pattern):
    """Collect result tables under each root."""
    paths = []
    for root in roots:
        root = root.rstrip("/")
        paths += glob.glob(f"{root}/*/{pattern}")
        paths += glob.glob(f"{root}/{pattern}")
    return sorted(set(paths))


def effect_col(df):
    for c in EFFECT_COLS:
        if c in df.columns:
            return c
    return None


def kind_of(path):
    """Analysis kind, used as the default family key."""
    base = os.path.basename(path)
    parent = os.path.basename(os.path.dirname(path))
    if base.startswith("cox_models"):
        return "cox"
    if "incident" in base or "incident" in parent:
        return "logistic_incident"
    return "logistic_prevalent"


def run():
    ap = argparse.ArgumentParser(
        description="BH q-values for outcome associations."
    )
    ap.add_argument("roots", nargs="+",
                    help="Directories holding result tables.")
    ap.add_argument(
        "--pattern", default="*models_*.tsv",
        help="Glob for result tables. The default matches "
             "assoc_models_*.tsv and cox_models_*.tsv.",
    )
    ap.add_argument("--model", default="adj_age_sex_ldl",
                    help="Adjustment set to correct.")
    ap.add_argument(
        "--family", default="kind",
        choices=("kind", "dir", "pooled"),
        help="How tests are grouped into BH families.",
    )
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    paths = [p for p in find_tables(args.roots, args.pattern)
             if not p.endswith(".bh.tsv")]
    if not paths:
        raise SystemExit(
            f"[ERR] no files matching {args.pattern} under "
            f"{', '.join(args.roots)}"
        )

    frames, orig_cols = [], {}
    for p in paths:
        d = pd.read_csv(p, sep="\t")
        ec = effect_col(d)
        if ec is None:
            print(f"[SKIP] {p}: no or_per_sd/hr_per_sd",
                  flush=True)
            continue
        if "p_value" not in d.columns:
            print(f"[SKIP] {p}: no p_value", flush=True)
            continue
        orig_cols[p] = list(d.columns)
        d["__src"] = p
        d["__dir"] = os.path.basename(os.path.dirname(p))
        d["__kind"] = kind_of(p)
        d["__effect"] = d[ec]
        frames.append(d)
    if not frames:
        raise SystemExit("[ERR] no usable tables")

    all_d = pd.concat(frames, ignore_index=True)
    fam = all_d[all_d["model"] == args.model].copy()
    if fam.empty:
        have = sorted(all_d["model"].unique())
        raise SystemExit(
            f"[ERR] no rows with model={args.model}; "
            f"available: {', '.join(have)}"
        )

    keys = ["score"]
    if args.family == "kind":
        keys.append("__kind")
    elif args.family == "dir":
        keys.append("__dir")

    fam["q_value"] = np.nan
    print(f"[BH] model={args.model} family={args.family}",
          flush=True)
    for key, g in fam.groupby(keys, dropna=False):
        q = bh(g["p_value"].values)
        fam.loc[g.index, "q_value"] = q
        label = key if isinstance(key, str) else "/".join(
            str(k) for k in key
        )
        n_p = int((g["p_value"] < args.alpha).sum())
        n_q = int((q < args.alpha).sum())
        print(
            f"  {label:<34} {int(g['p_value'].notna().sum()):>3} tests, "
            f"{n_p:>2} p<{args.alpha}, {n_q:>2} q<{args.alpha}",
            flush=True,
        )

    lost = fam[(fam["p_value"] < args.alpha)
               & (fam["q_value"] >= args.alpha)]
    if len(lost):
        print("\n[BH] lose significance after correction:",
              flush=True)
        # iterrows, not itertuples: pandas renames any
        # column starting with an underscore, so r.__dir
        # does not exist on the namedtuple.
        for _, r in lost.sort_values("p_value").iterrows():
            print(
                f"  {r['__dir']:<18} {r['outcome']:<16} "
                f"effect={r['__effect']:.4g} "
                f"p={r['p_value']:.4g} "
                f"q={r['q_value']:.4g}",
                flush=True,
            )
    else:
        print(
            "\n[BH] every nominally significant result "
            "survives correction.",
            flush=True,
        )

    # Concatenating logistic and Cox tables unions their
    # columns, so write each file back with only the columns
    # it actually had, plus q_value.
    for src, g in fam.groupby("__src"):
        out = os.path.splitext(src)[0] + ".bh.tsv"
        cols = orig_cols[src] + ["q_value"]
        g[cols].to_csv(out, sep="\t", index=False)
        print(f"[OK] {out}", flush=True)


if __name__ == "__main__":
    run()
