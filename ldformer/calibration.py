"""Calibration slope, calibration-in-the-large and intercept recalibration.

``calibration_in_the_large`` is mean predicted probability minus the
observed event proportion, not the logistic calibration intercept.
The recalibration offset is fitted and scored on the same data, so
the ``*_recalibrated`` metrics are apparent performance.
"""

from __future__ import annotations

import argparse
import json
import os
import numpy as np
import pandas as pd


def bce(y, v):
    v = np.clip(v, 1e-7, 1 - 1e-7)
    return -float(np.mean(
        y * np.log(v) + (1 - y) * np.log(1 - v)
    ))


def run():
    ap = argparse.ArgumentParser(
        description="Calibration of a predictions file."
    )
    ap.add_argument("--pred", required=True)
    ap.add_argument("--label", default="pred")
    ap.add_argument("--out_dir", default="")
    args = ap.parse_args()

    t = pd.read_csv(args.pred, sep="\t")
    y = t["y_true"].values.astype(np.float64)
    if "y_logit" in t.columns:
        lg = t["y_logit"].values.astype(np.float64)
    else:
        p0 = np.clip(
            t["y_prob"].values.astype(np.float64),
            1e-7, 1 - 1e-7,
        )
        lg = np.log(p0 / (1 - p0))
    p = 1.0 / (1.0 + np.exp(-lg))

    # intercept-only recalibration by Newton
    a = 0.0
    for _ in range(50):
        q = 1.0 / (1.0 + np.exp(-(lg + a)))
        g = float(np.mean(q - y))
        h = float(np.mean(q * (1.0 - q))) + 1e-12
        step = g / h
        a -= step
        if abs(step) < 1e-10:
            break
    r = 1.0 / (1.0 + np.exp(-(lg + a)))

    try:
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=1e6, max_iter=5000)
        lr.fit(lg.reshape(-1, 1), y.astype(int))
        slope = float(lr.coef_[0][0])
    except Exception:
        slope = float("nan")

    obs = float(np.mean(y))
    out = {
        "label": args.label,
        "pred_file": args.pred,
        "n": int(len(y)),
        "mean_predicted": round(float(np.mean(p)), 6),
        "observed": round(obs, 6),
        "calibration_in_the_large": round(
            float(np.mean(p)) - obs, 6),
        "calibration_slope": round(slope, 6),
        "recal_offset": round(float(a), 6),
        "brier_raw": round(
            float(np.mean((p - y) ** 2)), 6),
        "brier_recalibrated": round(
            float(np.mean((r - y) ** 2)), 6),
        "brier_base_rate": round(obs * (1 - obs), 6),
        "bce_raw": round(bce(y, p), 6),
        "bce_recalibrated": round(bce(y, r), 6),
        "bce_base_rate": round(
            bce(y, np.full_like(y, obs)), 6),
    }

    print("=" * 52, flush=True)
    print(f"  CALIBRATION - {args.label}", flush=True)
    print("=" * 52, flush=True)
    print(f"  n              = {out['n']}", flush=True)
    print(f"  mean predicted = "
          f"{out['mean_predicted']:.4f}", flush=True)
    print(f"  observed       = "
          f"{out['observed']:.4f}", flush=True)
    print(f"  slope          = "
          f"{out['calibration_slope']:.4f}"
          "   (1.0 = ideal)", flush=True)
    print(f"  offset applied = "
          f"{out['recal_offset']:+.4f}", flush=True)
    print(f"  Brier  {out['brier_raw']:.4f} -> "
          f"{out['brier_recalibrated']:.4f}"
          f"   (base rate {out['brier_base_rate']:.4f})",
          flush=True)
    print(f"  BCE    {out['bce_raw']:.4f} -> "
          f"{out['bce_recalibrated']:.4f}"
          f"   (base rate {out['bce_base_rate']:.4f})",
          flush=True)
    print("=" * 52, flush=True)

    if args.out_dir.strip():
        os.makedirs(args.out_dir, exist_ok=True)
        fp = os.path.join(
            args.out_dir,
            f"calibration_{args.label}.json",
        )
        with open(fp, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[OK] {fp}", flush=True)


if __name__ == "__main__":
    run()
