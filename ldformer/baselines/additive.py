"""Logistic regression and random forest on the LDFormer input variants."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import numpy as np
import pandas as pd
import torch


COV_DEFAULT = "Age,Sex"


def torch_load(path):
    """
    torch.load across versions. `weights_only` does not
    exist before torch 2.0 (the base python3.8 env), and
    defaults to True from 2.6 (which refuses numpy
    objects in meta.pt). Try it, fall back if unknown.
    """
    try:
        return torch.load(path, map_location="cpu",
                          weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


# ------------------------------------------------
# Labels
# ------------------------------------------------
def task_thresholds(task):
    if task == "normal100vshigh190":
        return 100.0, 190.0
    if task == "normal100vshigh160":
        return 100.0, 160.0
    raise ValueError(
        "task must be normal100vshigh190 or "
        "normal100vshigh160"
    )


# ------------------------------------------------
# Shard loading
# ------------------------------------------------
def load_split(data_dir, split, n_valid):
    """
    Concatenate a split's shards and keep only the valid
    columns of each block. Returns (X, M, ids).
    """
    # Shards sit in a per-split subdirectory
    # (<data_dir>/train/train_0000.pt); a flat layout
    # is accepted too.
    paths = sorted(glob.glob(
        os.path.join(data_dir, split, f"{split}_*.pt")
    ))
    if not paths:
        paths = sorted(glob.glob(
            os.path.join(data_dir, f"{split}_*.pt")
        ))
    if not paths:
        raise FileNotFoundError(
            f"no {split}_*.pt shards under "
            f"{data_dir}/{split}/ or {data_dir}/"
        )
    xs, ms, ids = [], [], []
    for k, p in enumerate(paths):
        sh = torch_load(p)
        x = sh["x"].float().numpy()
        m = sh["m"].numpy()
        cols_x, cols_m = [], []
        for pid, nv in enumerate(n_valid):
            if nv <= 0:
                continue
            cols_x.append(x[:, pid, :nv])
            cols_m.append(m[:, pid, :nv])
        xs.append(np.concatenate(cols_x, axis=1))
        ms.append(np.concatenate(cols_m, axis=1))
        ids.extend([
            (str(a).strip(), str(b).strip())
            for a, b in sh["ids"]
        ])
        if (k + 1) % 20 == 0 or k + 1 == len(paths):
            print(
                f"[LOAD] {split}: {k+1}/{len(paths)} shards",
                flush=True,
            )
    X = np.concatenate(xs, axis=0).astype(np.float32)
    M = np.concatenate(ms, axis=0).astype(np.uint8)
    return X, M, ids


def label_and_cov(ids, ph, low, high, cov_names):
    """Labels + covariates for a list of (FID,IID)."""
    y, cov, keep = [], [], []
    for i, key in enumerate(ids):
        if key not in ph.index:
            continue
        row = ph.loc[key]
        ldl = row.get("LDL", np.nan)
        if isinstance(ldl, pd.Series):
            ldl = ldl.iloc[0]
        ldl = pd.to_numeric(ldl, errors="coerce")
        if pd.isna(ldl):
            continue
        if ldl < low:
            lab = 0
        elif ldl >= high:
            lab = 1
        else:
            continue
        vals = []
        for c in cov_names:
            v = row.get(c, np.nan)
            if isinstance(v, pd.Series):
                v = v.iloc[0]
            v = pd.to_numeric(v, errors="coerce")
            vals.append(
                float(v) if not pd.isna(v) else np.nan
            )
        y.append(lab)
        cov.append(vals)
        keep.append(i)
    return (
        np.array(y, dtype=np.int32),
        np.array(cov, dtype=np.float64)
        if cov_names else np.zeros((len(y), 0)),
        np.array(keep, dtype=np.int64),
    )


# ------------------------------------------------
# Metrics
# ------------------------------------------------
def compute_confusion(y, prob, thr):
    pred = (prob >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return tn, fp, fn, tp


def precision_recall_f1(tn, fp, fn, tp):
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * prec * rec / (prec + rec)
        if (prec + rec) > 0 else 0.0
    )
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-12)
    return prec, rec, f1, acc


def best_threshold_by_f1(y, prob, grid=101):
    best = (-1.0, 0.5, None)
    for t in np.linspace(0, 1, grid):
        tn, fp, fn, tp = compute_confusion(y, prob, t)
        prec, rec, f1, acc = precision_recall_f1(
            tn, fp, fn, tp
        )
        if f1 > best[0]:
            best = (f1, float(t),
                    (tn, fp, fn, tp, prec, rec, acc))
    return best


# ------------------------------------------------
# Main
# ------------------------------------------------
def run():
    ap = argparse.ArgumentParser(
        description="Additive baseline on LD-block "
                    "variants (LDFormer ablation)."
    )
    ap.add_argument("--data_dir", required=True,
                    help="Shard dir containing meta.pt")
    ap.add_argument("--pheno_tsv", required=True)
    ap.add_argument("--task", required=True,
                    choices=["normal100vshigh190",
                             "normal100vshigh160"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--covars", default=COV_DEFAULT,
                    help="Comma-separated; '' for none")
    ap.add_argument(
        "--C_grid", default="1e-4,1e-3,1e-2,1e-1,1",
        help="Inverse-regularisation values; the best "
             "on VALIDATION is applied to test.",
    )
    ap.add_argument("--max_iter", type=int, default=2000)
    ap.add_argument("--model", default="logreg",
                    choices=["logreg", "rf"])
    ap.add_argument("--rf_trees", type=int, default=400)
    ap.add_argument("--rf_max_features", default="sqrt",
                    help="RF features considered per split: "
                         "sqrt, log2, or a fraction such as "
                         "0.05. Default sqrt(20436)=143 is "
                         "only 0.7 percent of features, which "
                         "is why RF struggles on wide "
                         "sparse-signal genotype data.")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cov_names = [c.strip() for c in args.covars.split(",")
                 if c.strip()]
    low, high = task_thresholds(args.task)

    meta = torch_load(
        os.path.join(args.data_dir, "meta.pt")
    )
    n_max = int(meta["n_max"])
    patch_n = np.asarray(
        meta["patch_n_snps"], dtype=np.int64
    )
    n_valid = [min(int(v), n_max) for v in patch_n]
    D = int(sum(n_valid))
    print(
        f"[INFO] P={len(n_valid)} n_max={n_max} "
        f"features={D} (blocks truncated at n_max, "
        f"exactly what LDFormer sees)",
        flush=True,
    )

    ph = pd.read_csv(args.pheno_tsv, sep="\t", dtype=str)
    ph.columns = [c.lstrip("#").strip() for c in ph.columns]
    ph["FID"] = ph["FID"].astype(str).str.strip()
    ph["IID"] = ph["IID"].astype(str).str.strip()
    ph = ph.set_index(["FID", "IID"])

    data = {}
    for split in ("train", "val", "test"):
        X, M, ids = load_split(
            args.data_dir, split, n_valid
        )
        y, cov, keep = label_and_cov(
            ids, ph, low, high, cov_names
        )
        X, M = X[keep], M[keep]
        kept_ids = [ids[int(i)] for i in keep]
        data[split] = (X, M, y, cov, kept_ids)
        print(
            f"[DATA] {split}: n={len(y)} "
            f"pos={int(y.sum())} neg={int((y==0).sum())}",
            flush=True,
        )

    Xtr, Mtr, ytr, ctr, _ = data["train"]
    Xva, Mva, yva, cva, _ = data["val"]
    Xte, Mte, yte, cte, ids_te = data["test"]

    # --- standardise on TRAIN observed values only ---
    obs = Mtr.astype(np.float64)
    cnt = obs.sum(axis=0)
    cnt[cnt == 0] = 1.0
    mu = (Xtr * obs).sum(axis=0) / cnt
    var = (((Xtr - mu) ** 2) * obs).sum(axis=0) / cnt
    sd = np.sqrt(np.maximum(var, 0.0)) + 1e-8

    def prep(X, M):
        Z = (X - mu) / sd
        Z[M == 0] = 0.0        # missing -> train mean
        return Z.astype(np.float64)

    Ztr, Zva, Zte = (
        prep(Xtr, Mtr), prep(Xva, Mva), prep(Xte, Mte)
    )
    del Xtr, Xva, Xte, Mtr, Mva, Mte

    if cov_names:
        cmu = np.nanmean(ctr, axis=0)
        csd = np.nanstd(ctr, axis=0) + 1e-8

        def prepc(c):
            z = (c - cmu) / csd
            return np.nan_to_num(z, nan=0.0)

        Ztr = np.hstack([Ztr, prepc(ctr)])
        Zva = np.hstack([Zva, prepc(cva)])
        Zte = np.hstack([Zte, prepc(cte)])
        print(
            f"[INFO] covariates appended: {cov_names}",
            flush=True,
        )

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        roc_auc_score, average_precision_score,
    )

    if args.model == "rf":
        from sklearn.ensemble import RandomForestClassifier
        mf = args.rf_max_features
        try:
            mf = float(mf)
        except ValueError:
            pass
        rf = RandomForestClassifier(
            n_estimators=args.rf_trees, n_jobs=-1,
            max_features=mf,
            min_samples_leaf=5, random_state=42,
        )
        rf.fit(Ztr, ytr)
        pv = rf.predict_proba(Zva)[:, 1]
        val_auc = float(roc_auc_score(yva, pv))
        C_best, model = args.rf_trees, rf
        rows = [{"model": "rf", "max_features": str(mf),
                 "val_auroc": round(val_auc, 6)}]
        print(f"[TUNE] rf({args.rf_trees}, mf={mf}) "
              f"val AUROC={val_auc:.4f}", flush=True)
    grid = [] if args.model == "rf" else [
        float(c) for c in args.C_grid.split(",")]
    rows = rows if args.model == "rf" else []
    best = (-1.0, None, None)
    for C in grid:
        lr = LogisticRegression(
            C=C, max_iter=args.max_iter, solver="lbfgs",
        )
        lr.fit(Ztr, ytr)
        pv = lr.predict_proba(Zva)[:, 1]
        a = float(roc_auc_score(yva, pv))
        rows.append({"C": C, "val_auroc": round(a, 6)})
        print(f"[TUNE] C={C:g} val AUROC={a:.4f}",
              flush=True)
        if a > best[0]:
            best = (a, C, lr)
    if args.model != "rf":
        val_auc, C_best, model = best
    print(
        f"[TUNE] selected C={C_best:g} "
        f"(val AUROC={val_auc:.4f})",
        flush=True,
    )

    prob = model.predict_proba(Zte)[:, 1]
    auc = float(roc_auc_score(yte, prob))
    auprc = float(average_precision_score(yte, prob))
    brier = float(np.mean((prob - yte) ** 2))
    eps = 1e-7
    bce = -float(np.mean(
        yte * np.log(prob + eps)
        + (1 - yte) * np.log(1 - prob + eps)
    ))
    tn, fp, fn, tp = compute_confusion(yte, prob, 0.5)
    prec, rec, f1, acc = precision_recall_f1(
        tn, fp, fn, tp
    )
    # threshold chosen on VAL, applied to test
    pva = model.predict_proba(Zva)[:, 1]
    _, thr_v, _ = best_threshold_by_f1(yva, pva)
    tn2, fp2, fn2, tp2 = compute_confusion(
        yte, prob, thr_v
    )
    p2, r2, f2, a2 = precision_recall_f1(
        tn2, fp2, fn2, tp2
    )

    summary = {
        "model": "additive_logreg_ld_blocks",
        "split": "test",
        "task": args.task,
        "n_features_genotype": D,
        "n_covariates": len(cov_names),
        "covariates": cov_names,
        "C_selected": C_best,
        "val_auroc": round(val_auc, 6),
        "n": int(len(yte)),
        "n_pos": int(yte.sum()),
        "n_neg": int((yte == 0).sum()),
        "pos_rate": round(float(np.mean(yte)), 6),
        "auroc": round(auc, 6),
        "auprc": round(auprc, 6),
        "brier_score": round(brier, 6),
        "loss_bce": round(bce, 6),
        "threshold_0.5": {
            "accuracy": round(acc, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        },
        "threshold_from_val": {
            "threshold": round(thr_v, 6),
            "accuracy": round(a2, 6),
            "precision": round(p2, 6),
            "recall": round(r2, 6),
            "f1": round(f2, 6),
            "tn": tn2, "fp": fp2, "fn": fn2, "tp": tp2,
        },
        "tuning": rows,
    }
    jp = os.path.join(
        args.out_dir, "ablation_metrics_summary.json"
    )
    with open(jp, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] {jp}", flush=True)

    pd.DataFrame({
        "FID": [a for a, _ in ids_te],
        "IID": [b for _, b in ids_te],
        "y_true": yte.astype(int),
        "y_prob": np.round(prob, 6),
    }).to_csv(
        os.path.join(args.out_dir, "test_predictions.tsv"),
        sep="\t", index=False,
    )
    pd.DataFrame({
        "FID": [a for a, _ in ids_te],
        "IID": [b for _, b in ids_te],
    }).to_csv(
        os.path.join(args.out_dir, "test_pred_ids.tsv"),
        sep="\t", index=False,
    )
    print(
        f"[OK] predictions + ids in {args.out_dir}",
        flush=True,
    )

    print("\n" + "=" * 54, flush=True)
    print(
        f"  ADDITIVE ON LD BLOCKS - {args.task}",
        flush=True,
    )
    print("=" * 54, flush=True)
    print(f"  features   = {D} genotype "
          f"+ {len(cov_names)} covariate", flush=True)
    print(f"  C selected = {C_best:g} "
          f"(val AUROC {val_auc:.4f})", flush=True)
    print(f"  AUROC      = {auc:.4f}", flush=True)
    print(f"  AUPRC      = {auprc:.4f}", flush=True)
    print(f"  Brier      = {brier:.4f}", flush=True)
    print(f"  BCE        = {bce:.4f}", flush=True)
    print(f"  F1@0.5     = {f1:.4f}", flush=True)
    print(f"  F1@val-thr = {f2:.4f} "
          f"(thr={thr_v:.2f})", flush=True)
    print("=" * 54, flush=True)
    print(
        "\nCompare AUROC against LDFormer on the SAME "
        "test split:\n"
        "  close to LDFormer -> the LD block CONTENT is "
        "the value\n"
        "  LDFormer ahead    -> the ATTENTION is the "
        "value",
        flush=True,
    )


if __name__ == "__main__":
    run()
