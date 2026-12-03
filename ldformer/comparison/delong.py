r"""Paired two-sided DeLong test.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import numpy as np
import pandas as pd


# ------------------------------------------------
# Fast DeLong (Sun & Xu 2014)
# ------------------------------------------------
def compute_midrank(x):
    """Midranks, averaging ranks within tied groups."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N, dtype=np.float64)
    out[J] = T
    return out


def fast_delong(preds, n_pos):
    """
    preds : (k, n) scores, POSITIVES FIRST along axis 1.
    n_pos : number of positives.

    Returns (aucs, cov) with aucs shape (k,) and cov the
    k x k covariance matrix of the AUC estimates.
    """
    m = int(n_pos)
    n = preds.shape[1] - m
    k = preds.shape[0]

    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = compute_midrank(preds[r, :m])
        ty[r, :] = compute_midrank(preds[r, m:])
        tz[r, :] = compute_midrank(preds[r, :])

    aucs = (
        tz[:, :m].sum(axis=1) / m / n
        - float(m + 1.0) / 2.0 / n
    )
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    if k == 1:
        sx = np.array([[float(sx)]])
        sy = np.array([[float(sy)]])
    cov = sx / m + sy / n
    return aucs, cov


def norm_sf(z):
    """Upper-tail standard normal, no scipy needed."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def norm_ppf(p):
    """Inverse normal CDF (Acklam), |err| < 1.15e-9."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00]
    pl, ph = 0.02425, 1 - 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return ((((((c[0]*q+c[1])*q+c[2])*q+c[3])*q
                  + c[4])*q+c[5])
                / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1))
    if p > ph:
        q = math.sqrt(-2 * math.log(1 - p))
        return -((((((c[0]*q+c[1])*q+c[2])*q+c[3])*q
                   + c[4])*q+c[5])
                 / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1))
    q = p - 0.5
    r = q * q
    return ((((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r
             + a[5])*q
            / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r
                + b[4])*r+1))


def delong_test(y, s1, s2, alpha=0.05):
    """Paired DeLong comparison of two score vectors."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="mergesort")  # pos first
    y_s = y[order]
    n_pos = int((y_s == 1).sum())
    n_neg = int((y_s == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Need both classes present.")

    preds = np.vstack([
        np.asarray(s1, dtype=np.float64)[order],
        np.asarray(s2, dtype=np.float64)[order],
    ])
    aucs, cov = fast_delong(preds, n_pos)

    var1 = float(cov[0, 0])
    var2 = float(cov[1, 1])
    cov12 = float(cov[0, 1])
    var_diff = var1 + var2 - 2.0 * cov12
    diff = float(aucs[0] - aucs[1])

    if var_diff <= 0:
        z = float("inf") if diff != 0 else 0.0
        p = 0.0 if diff != 0 else 1.0
    else:
        z = diff / math.sqrt(var_diff)
        p = 2.0 * norm_sf(abs(z))

    crit = norm_ppf(1.0 - alpha / 2.0)
    ci_lo = diff - crit * math.sqrt(max(var_diff, 0.0))
    ci_hi = diff + crit * math.sqrt(max(var_diff, 0.0))

    def auc_ci(a, v):
        se = math.sqrt(max(v, 0.0))
        return (a - crit * se, a + crit * se)

    lo1, hi1 = auc_ci(float(aucs[0]), var1)
    lo2, hi2 = auc_ci(float(aucs[1]), var2)

    return {
        "n": int(len(y)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auc_model1": float(aucs[0]),
        "auc_model1_ci95": [lo1, hi1],
        "auc_model2": float(aucs[1]),
        "auc_model2_ci95": [lo2, hi2],
        "auc_difference": diff,
        "auc_difference_ci95": [ci_lo, ci_hi],
        "se_difference": math.sqrt(max(var_diff, 0.0)),
        "z": z,
        "p_value": p,
        "var_model1": var1,
        "var_model2": var2,
        "cov_model1_model2": cov12,
    }


# ------------------------------------------------
# IO helpers
# ------------------------------------------------
def norm_ids(df):
    df["FID"] = df["FID"].astype(str).str.strip()
    df["IID"] = df["IID"].astype(str).str.strip()
    return df


def load_vit(pred_path, ids_path):
    p = pd.read_csv(pred_path, sep="\t")
    ids = pd.read_csv(ids_path, sep="\t", dtype=str)
    if len(p) != len(ids):
        raise ValueError(
            f"LDFormer rows {len(p)} != id rows {len(ids)}. "
            "Regenerate both from the same `evaluate` run."
        )
    ids = norm_ids(ids)
    out = pd.DataFrame({
        "FID": ids["FID"].values,
        "IID": ids["IID"].values,
        "y_true": p["y_true"].astype(float).values,
        "score_vit": p["y_prob"].astype(float).values,
    })
    return out


def load_prs(pred_path):
    p = pd.read_csv(pred_path, sep="\t", dtype=str)
    p = norm_ids(p)
    return pd.DataFrame({
        "FID": p["FID"].values,
        "IID": p["IID"].values,
        "y_true_prs": pd.to_numeric(p["y_true"]).values,
        "score_prs": pd.to_numeric(
            p["prob"] if "prob" in p.columns
            else p["y_prob"]).values,
    })


# ------------------------------------------------
# Main
# ------------------------------------------------
def run():
    ap = argparse.ArgumentParser(
        description="Paired DeLong test: LDFormer vs a comparator."
    )
    ap.add_argument("--vit_pred", required=True,
                    help="LDFormer <split>_predictions.tsv")
    ap.add_argument("--vit_ids", required=True,
                    help="LDFormer <split>_pred_ids.tsv")
    ap.add_argument("--prs_pred", required=True,
                    help="Comparator predictions: FID, IID, y_true, prob")
    ap.add_argument("--label", default="task",
                    help="Tag for output, e.g. 100v190")
    ap.add_argument("--out_dir", default="",
                    help="Where to write results")
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    vit = load_vit(args.vit_pred, args.vit_ids)
    prs = load_prs(args.prs_pred)
    print(
        f"[INFO] LDFormer rows={len(vit)} "
        f"PRS rows={len(prs)}",
        flush=True,
    )

    if vit.duplicated(["FID", "IID"]).any():
        raise ValueError("Duplicate IDs in LDFormer preds.")
    if prs.duplicated(["FID", "IID"]).any():
        raise ValueError("Duplicate IDs in PRS preds.")

    mg = vit.merge(prs, on=["FID", "IID"], how="inner")
    print(
        f"[INFO] paired on {len(mg)} individuals",
        flush=True,
    )
    if len(mg) == 0:
        raise ValueError(
            "No overlapping IDs. Check that both files "
            "come from the same task and split."
        )
    n_drop = max(len(vit), len(prs)) - len(mg)
    if n_drop:
        print(
            f"[WARN] {n_drop} rows unmatched and dropped;"
            " the test uses the intersection only.",
            flush=True,
        )

    # The two pipelines derive labels independently, so
    # a mismatch means they are not the same cohort/task.
    bad = (mg["y_true"] != mg["y_true_prs"]).sum()
    if bad:
        raise ValueError(
            f"{int(bad)} individuals disagree on y_true "
            "between LDFormer and comparator files."
        )
    for col in ("score_vit", "score_prs"):
        n_bad = int((~np.isfinite(mg[col].astype(float))).sum())
        if n_bad:
            raise ValueError(f"{n_bad} non-finite values in {col}")
    n_pos = int((mg["y_true"] == 1).sum())
    n_neg = int((mg["y_true"] == 0).sum())
    if min(n_pos, n_neg) < 2:
        raise ValueError(
            f"need at least 2 cases and 2 controls; got {n_pos} "
            f"cases, {n_neg} controls")

    res = delong_test(
        mg["y_true"].values,
        mg["score_vit"].values,
        mg["score_prs"].values,
        alpha=args.alpha,
    )
    res["label"] = args.label
    res["model1"] = "LDFormer"
    res["model2"] = "comparator"
    res["vit_pred"] = args.vit_pred
    res["prs_pred"] = args.prs_pred

    a1 = res["auc_model1"]
    a2 = res["auc_model2"]
    l1, h1 = res["auc_model1_ci95"]
    l2, h2 = res["auc_model2_ci95"]
    dl, dh = res["auc_difference_ci95"]
    p = res["p_value"]

    print("\n" + "=" * 52, flush=True)
    print(
        f"  DeLong paired AUROC test - {args.label}",
        flush=True,
    )
    print("=" * 52, flush=True)
    print(
        f"  n = {res['n']} "
        f"(pos={res['n_pos']}, neg={res['n_neg']})",
        flush=True,
    )
    print(
        f"  LDFormer AUROC = {a1:.4f} "
        f"[{l1:.4f}, {h1:.4f}]",
        flush=True,
    )
    print(
        f"  Comparator AUROC = {a2:.4f} "
        f"[{l2:.4f}, {h2:.4f}]",
        flush=True,
    )
    print(
        f"  Difference = {res['auc_difference']:+.4f} "
        f"[{dl:+.4f}, {dh:+.4f}]",
        flush=True,
    )
    print(
        f"  SE(diff)  = {res['se_difference']:.4f}",
        flush=True,
    )
    print(f"  z = {res['z']:.4f}", flush=True)
    if p < 1e-16:
        print("  p < 1e-16", flush=True)
    else:
        print(f"  p = {p:.3e}", flush=True)
    verdict = (
        "significant" if p < args.alpha
        else "not significant"
    )
    print(
        f"  -> {verdict} at alpha={args.alpha}",
        flush=True,
    )
    print("=" * 52 + "\n", flush=True)

    if args.out_dir.strip():
        os.makedirs(args.out_dir, exist_ok=True)
        jp = os.path.join(
            args.out_dir,
            f"delong_{args.label}.json",
        )
        with open(jp, "w") as f:
            json.dump(res, f, indent=2)
        print(f"[OK] {jp}", flush=True)

        tp = os.path.join(
            args.out_dir,
            f"delong_{args.label}.tsv",
        )
        pd.DataFrame([{
            "label": args.label,
            "n": res["n"],
            "n_pos": res["n_pos"],
            "n_neg": res["n_neg"],
            "auroc_vit": round(a1, 6),
            "auroc_vit_lo": round(l1, 6),
            "auroc_vit_hi": round(h1, 6),
            "auroc_prs": round(a2, 6),
            "auroc_prs_lo": round(l2, 6),
            "auroc_prs_hi": round(h2, 6),
            "diff": round(res["auc_difference"], 6),
            "diff_lo": round(dl, 6),
            "diff_hi": round(dh, 6),
            "se_diff": round(res["se_difference"], 6),
            "z": round(res["z"], 6),
            "p_value": res["p_value"],
        }]).to_csv(tp, sep="\t", index=False)
        print(f"[OK] {tp}", flush=True)


if __name__ == "__main__":
    run()
