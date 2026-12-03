"""Logistic regression and random forest on lead SNPs and covariates."""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split
from ..compat import read_plink_table


def read_psam(psam_path: str) -> pd.DataFrame:
    df = read_plink_table(psam_path)
    df.columns = [c.lstrip("#") for c in df.columns]
    if "FID" not in df.columns or "IID" not in df.columns:
        raise ValueError(f"PSAM missing FID/IID: {psam_path}")
    return df[["FID", "IID"]].copy()


def read_pheno(pheno_path: str, pheno_col: str) -> pd.DataFrame:
    ph = pd.read_csv(pheno_path, sep="\t", dtype=str)
    ph.columns = [c.lstrip("#").strip() for c in ph.columns]
    req = ["FID", "IID", pheno_col]
    missing = [c for c in req if c not in ph.columns]
    if missing:
        raise ValueError(f"Phenotype table missing columns: {missing}")
    for c in ["FID", "IID"]:
        ph[c] = ph[c].astype(str).str.strip()
    ph[pheno_col] = pd.to_numeric(ph[pheno_col], errors="coerce")
    return ph


def make_extreme_labels(
    merged: pd.DataFrame,
    pheno_col: str,
    low_thr: float,
    high_thr: float,
) -> pd.DataFrame:
    x = merged.copy()
    x["y"] = np.nan
    x.loc[x[pheno_col] < low_thr, "y"] = 0.0
    x.loc[x[pheno_col] >= high_thr, "y"] = 1.0
    x = x.dropna(subset=["y"]).copy()
    x["y"] = x["y"].astype(int)
    return x


def parse_bin_edges(s: str) -> List[float]:
    vals = [float(x.strip()) for x in s.split(",") if x.strip()]
    if len(vals) == 0:
        raise ValueError("bin_edges is empty.")
    if any(vals[i] >= vals[i + 1] for i in range(len(vals) - 1)):
        raise ValueError(f"bin_edges must be strictly increasing, got: {vals}")
    return vals


def make_multiclass_labels(
    merged: pd.DataFrame,
    pheno_col: str,
    edges: List[float],
) -> pd.DataFrame:
    """
    Convert continuous LDL into bin IDs:
    y=0: LDL < edges[0]
    y=1: edges[0] <= LDL < edges[1]
    ...
    y=K: LDL >= edges[-1]
    """
    x = merged.dropna(subset=[pheno_col]).copy()
    v = x[pheno_col].to_numpy(dtype=float)
    y = np.digitize(v, bins=np.array(edges, dtype=float), right=False).astype(int)
    x["y"] = y
    return x


def read_pvar_ids(pvar_path: str) -> pd.DataFrame:
    pvar = read_plink_table(pvar_path)
    pvar.columns = [c.lstrip("#") for c in pvar.columns]
    req = ["ID"]
    for c in req:
        if c not in pvar.columns:
            raise ValueError(f"PVAR missing required column {c}: {pvar_path}")
    pvar = pvar.reset_index().rename(columns={"index": "var_idx"})
    pvar["var_idx"] = pvar["var_idx"].astype(int)
    return pvar


def resolve_lead_var_indices(lead: pd.DataFrame, pvar: pd.DataFrame) -> pd.DataFrame:
    lead = lead.copy()
    lead.columns = [c.strip() for c in lead.columns]

    if "var_idx" in lead.columns:
        out = lead[["var_idx"]].copy()
        out["var_idx"] = pd.to_numeric(out["var_idx"], errors="coerce")
        out = out.dropna().drop_duplicates()
        out["var_idx"] = out["var_idx"].astype(int)
        out = out[(out["var_idx"] >= 0) & (out["var_idx"] < len(pvar))]
        if len(out) == 0:
            raise ValueError("No valid var_idx rows found in lead table.")
        return out

    key_candidates = ["plink_id", "variant_id", "lead_rsid", "lead_key", "rsid"]
    key_col = None
    for c in key_candidates:
        if c in lead.columns:
            key_col = c
            break
    if key_col is None:
        raise ValueError(
            "Lead table has no var_idx and no key column among: "
            + ", ".join(key_candidates)
        )

    key_df = lead[[key_col]].rename(columns={key_col: "ID"}).dropna().drop_duplicates()
    out = key_df.merge(pvar[["var_idx", "ID"]], on="ID", how="inner")[["var_idx"]]
    out = out.drop_duplicates()
    if len(out) == 0:
        raise ValueError(f"Could not map any lead variants using column {key_col}.")
    return out


def load_lead_dosage_matrix(
    pgen_path: str,
    n_samples: int,
    n_variants: int,
    var_indices: np.ndarray,
) -> np.ndarray:
    import pgenlib  # local import; only needed for genotype feature modes

    reader = pgenlib.PgenReader(pgen_path.encode("utf-8"), int(n_samples), int(n_variants))
    try:
        buf = np.empty(n_samples, dtype=np.float32)
        mat = np.zeros((n_samples, len(var_indices)), dtype=np.float32)
        for j, vidx in enumerate(var_indices):
            reader.read_dosages(int(vidx), buf)
            v = buf.copy()
            v[v < 0] = np.nan
            mat[:, j] = v
    finally:
        try:
            reader.close()
        except Exception:
            pass
    return mat


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    thrs = np.linspace(0.0, 1.0, 101)
    best_f1 = -1.0
    best_t = 0.5
    for t in thrs:
        pred = (p >= t).astype(int)
        f1 = f1_score(y, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_t = float(t)
    return best_t, best_f1


def boot_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 2000,
            seed: int = 42):
    """
    Percentile bootstrap 95% CI for AUROC and AUPRC,
    resampling individuals with replacement. Draws in which
    only one class survives are skipped.
    """
    rng = np.random.default_rng(seed)
    yi = np.asarray(y).astype(int)
    pa = np.asarray(p, dtype=float)
    aa, pp = [], []
    for _ in range(n_boot):
        i = rng.integers(0, yi.size, yi.size)
        if yi[i].min() == yi[i].max():
            continue
        aa.append(roc_auc_score(yi[i], pa[i]))
        pp.append(average_precision_score(yi[i], pa[i]))
    def q(v):
        return (float(np.quantile(v, 0.025)),
                float(np.quantile(v, 0.975)))
    return q(aa), q(pp)


def eval_binary(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    out: Dict[str, float] = {}
    out["auroc"] = float(roc_auc_score(y, p))
    out["auprc"] = float(average_precision_score(y, p))
    (alo, ahi), (plo, phi) = boot_ci(y, p)
    out["auroc_lo95"], out["auroc_hi95"] = alo, ahi
    out["auprc_lo95"], out["auprc_hi95"] = plo, phi

    pred = (p >= 0.5).astype(int)
    out["accuracy"] = float(accuracy_score(y, pred))
    out["precision"] = float(precision_score(y, pred, zero_division=0))
    out["recall"] = float(recall_score(y, pred, zero_division=0))
    out["f1"] = float(f1_score(y, pred, zero_division=0))

    bt, bf = best_f1_threshold(y, p)
    out["best_thr"] = bt
    out["best_f1"] = bf

    # Table 3 reports log loss against a base-rate reference,
    # i.e. a model predicting the observed case proportion for
    # everyone. Probabilities are clipped so a confident wrong
    # call cannot send the loss to infinity.
    yi = np.asarray(y).astype(int)
    pc = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    out["log_loss"] = float(log_loss(yi, pc, labels=[0, 1]))
    br = float(yi.mean())
    out["log_loss_base_rate"] = float(
        log_loss(yi, np.full(yi.shape, br), labels=[0, 1]))
    return out


def eval_continuous(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    out: Dict[str, float] = {}
    out["r2"] = float(r2_score(y, pred))
    out["mae"] = float(mean_absolute_error(y, pred))
    out["rmse"] = float(np.sqrt(mean_squared_error(y, pred)))
    # robust correlation summaries
    if np.std(y) > 0 and np.std(pred) > 0:
        out["pearson"] = float(np.corrcoef(y, pred)[0, 1])
        out["spearman"] = float(pd.Series(y).rank().corr(pd.Series(pred).rank(), method="pearson"))
    else:
        out["pearson"] = float("nan")
        out["spearman"] = float("nan")
    return out


def eval_multiclass(y: np.ndarray, proba: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    out: Dict[str, float] = {}
    out["accuracy"] = float(accuracy_score(y, pred))
    out["precision_macro"] = float(precision_score(y, pred, average="macro", zero_division=0))
    out["recall_macro"] = float(recall_score(y, pred, average="macro", zero_division=0))
    out["f1_macro"] = float(f1_score(y, pred, average="macro", zero_division=0))
    out["f1_weighted"] = float(f1_score(y, pred, average="weighted", zero_division=0))
    classes = np.unique(y)
    if len(classes) > 1 and proba.shape[1] == len(classes):
        y_onehot = label_binarize(y, classes=classes)
        try:
            out["auroc_ovr_macro"] = float(
                roc_auc_score(y_onehot, proba, average="macro", multi_class="ovr")
            )
        except Exception:
            out["auroc_ovr_macro"] = float("nan")
        try:
            out["auprc_ovr_macro"] = float(average_precision_score(y_onehot, proba, average="macro"))
        except Exception:
            out["auprc_ovr_macro"] = float("nan")
    else:
        out["auroc_ovr_macro"] = float("nan")
        out["auprc_ovr_macro"] = float("nan")
    return out


def build_covariates(df: pd.DataFrame, covariates: List[str]) -> np.ndarray:
    x = df.copy()
    for c in covariates:
        if c not in x.columns:
            x[c] = np.nan
        x[c] = pd.to_numeric(x[c], errors="coerce")
    return x[covariates].to_numpy(dtype=np.float32)


def run() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pfile_prefix", required=True, help="PLINK2 pfile prefix")
    ap.add_argument("--lead_snps_in_cohort", required=True)
    ap.add_argument("--pheno_tsv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pheno_col", default="LDL")
    ap.add_argument("--binary_low_threshold", type=float, default=100.0)
    ap.add_argument("--binary_high_threshold", type=float, default=190.0)
    ap.add_argument(
        "--target_mode",
        choices=["binary", "multiclass_3bin", "multiclass_5bin", "continuous"],
        default="binary",
    )
    ap.add_argument(
        "--bin_edges",
        default="",
        help="Comma-separated LDL bin edges for multiclass modes; "
        "default: 110,160 (3-bin) or 100,130,160,190 (5-bin)",
    )
    ap.add_argument(
        "--feature_set",
        choices=["lead_snp", "covariate", "lead_plus_covariate"],
        default="lead_snp",
    )
    ap.add_argument("--model", choices=["logreg", "rf", "ridge", "rf_reg"], default="rf")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--split_ids_dir", default="",
                    help="data_dir holding train_ids.tsv and "
                         "test_ids.tsv from `export`")
    ap.add_argument("--max_leads", type=int, default=0, help="0 means use all leads")
    ap.add_argument("--rf_trees", type=int, default=600)
    ap.add_argument("--permute_y", action="store_true", help="Permutation sanity check: shuffle target before split.")
    ap.add_argument("--permute_seed", type=int, default=12345)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(args.seed)

    psam_path = args.pfile_prefix + ".psam"
    pvar_path = args.pfile_prefix + ".pvar"
    pgen_path = args.pfile_prefix + ".pgen"
    for fp in [psam_path, pvar_path, pgen_path]:
        if not os.path.exists(fp):
            raise FileNotFoundError(fp)

    print("[INFO] loading sample table and phenotype")
    psam = read_psam(psam_path)
    ph = read_pheno(args.pheno_tsv, args.pheno_col)
    merged = psam.merge(ph, on=["FID", "IID"], how="inner")
    if args.target_mode == "binary":
        labeled = make_extreme_labels(
            merged,
            pheno_col=args.pheno_col,
            low_thr=args.binary_low_threshold,
            high_thr=args.binary_high_threshold,
        )
        if len(labeled) == 0:
            raise ValueError("No labeled samples after LDL threshold filtering.")
        y = labeled["y"].to_numpy(dtype=int)
        print(
            f"[INFO] labeled_n={len(labeled)} y0={(y==0).sum()} y1={(y==1).sum()} "
            f"pos_rate={y.mean():.4f}"
        )
    elif args.target_mode in ("multiclass_3bin", "multiclass_5bin"):
        if args.bin_edges.strip():
            edges = parse_bin_edges(args.bin_edges)
        elif args.target_mode == "multiclass_3bin":
            edges = [110.0, 160.0]
        else:
            edges = [100.0, 130.0, 160.0, 190.0]
        labeled = make_multiclass_labels(merged, pheno_col=args.pheno_col, edges=edges)
        if len(labeled) == 0:
            raise ValueError("No samples with continuous LDL values for multiclass labels.")
        y = labeled["y"].to_numpy(dtype=int)
        uniq, cnt = np.unique(y, return_counts=True)
        dist = ", ".join([f"class{int(k)}={int(v)}" for k, v in zip(uniq, cnt)])
        print(f"[INFO] multiclass_n={len(labeled)} edges={edges} classes={len(uniq)} [{dist}]")
    else:
        labeled = merged.dropna(subset=[args.pheno_col]).copy()
        if len(labeled) == 0:
            raise ValueError("No samples with continuous LDL values.")
        y = labeled[args.pheno_col].to_numpy(dtype=float)
        print(
            f"[INFO] continuous_n={len(labeled)} LDL_mean={float(np.mean(y)):.4f} "
            f"LDL_sd={float(np.std(y)):.4f}"
        )

    sample_key = psam["FID"].astype(str) + "::" + psam["IID"].astype(str)
    labeled_key = labeled["FID"].astype(str) + "::" + labeled["IID"].astype(str)
    sample_to_psam_idx = {k: i for i, k in enumerate(sample_key.tolist())}
    sample_idx = np.array([sample_to_psam_idx[k] for k in labeled_key.tolist()], dtype=np.int64)

    x_parts: List[np.ndarray] = []
    feature_names: List[str] = []

    if args.feature_set in ("lead_snp", "lead_plus_covariate"):
        print("[INFO] building lead SNP dosage features")
        lead = pd.read_csv(args.lead_snps_in_cohort, sep="\t", dtype=str)
        pvar = read_pvar_ids(pvar_path)
        lead_idx_df = resolve_lead_var_indices(lead, pvar)
        lead_idx = np.sort(lead_idx_df["var_idx"].to_numpy(dtype=np.int64))
        if args.max_leads > 0:
            lead_idx = lead_idx[: args.max_leads]
        print(f"[INFO] lead variants used={len(lead_idx)}")

        lead_dose_all = load_lead_dosage_matrix(
            pgen_path=pgen_path,
            n_samples=len(psam),
            n_variants=len(pvar),
            var_indices=lead_idx,
        )
        lead_dose = lead_dose_all[sample_idx, :]
        x_parts.append(lead_dose.astype(np.float32))
        feature_names.extend([f"lead_var_{int(v)}" for v in lead_idx.tolist()])

    covariates = ["Age", "Sex"]
    if args.feature_set in ("covariate", "lead_plus_covariate"):
        print("[INFO] building covariate features")
        x_cov = build_covariates(labeled, covariates)
        x_parts.append(x_cov)
        feature_names.extend([f"cov_{c}" for c in covariates])

    if len(x_parts) == 0:
        raise ValueError("No features were built.")
    X = np.concatenate(x_parts, axis=1).astype(np.float32)
    print(f"[INFO] X shape={X.shape}")

    if args.permute_y:
        rng = np.random.default_rng(args.permute_seed)
        y = y.copy()
        rng.shuffle(y)
        print(f"[WARN] permute_y enabled with permute_seed={args.permute_seed}")

    idx_all = np.arange(len(y))
    if args.split_ids_dir:
        # Use the frozen 70/15/15 split from `export`, so
        # this model is tested on the same individuals as
        # LDFormer: train on train_ids.tsv, evaluate on
        # test_ids.tsv.
        def _keys(fn):
            t = pd.read_csv(
                os.path.join(args.split_ids_dir, fn),
                sep="\t", dtype=str, header=None)
            if str(t.iloc[0, 0]).lstrip("#").upper() == "FID":
                t = t.iloc[1:]
            return (t[0].str.strip() + "::"
                    + t[1].str.strip()).tolist()
        lk = labeled_key.to_numpy()
        tr_idx = np.where(np.isin(lk, _keys("train_ids.tsv")))[0]
        va_idx = np.where(np.isin(lk, _keys("test_ids.tsv")))[0]
        print("[SPLIT] frozen: train=%d test=%d"
              % (len(tr_idx), len(va_idx)))
        if len(tr_idx) == 0 or len(va_idx) == 0:
            raise ValueError("frozen split matched no samples")
    elif args.target_mode in ("binary", "multiclass_3bin",
                              "multiclass_5bin"):
        tr_idx, va_idx = train_test_split(
            idx_all, test_size=args.val_frac,
            random_state=args.seed, stratify=y)
    else:
        tr_idx, va_idx = train_test_split(
            idx_all, test_size=args.val_frac,
            random_state=args.seed, stratify=None)

    X_tr = X[tr_idx]
    y_tr = y[tr_idx]
    X_va = X[va_idx]
    y_va = y[va_idx]

    imp = SimpleImputer(strategy="median")
    X_tr = imp.fit_transform(X_tr)
    X_va = imp.transform(X_va)

    print(f"[INFO] train={len(tr_idx)} val={len(va_idx)}")
    print(f"[INFO] model={args.model} feature_set={args.feature_set}")

    if args.target_mode == "binary":
        if args.model == "logreg":
            clf = LogisticRegression(
                max_iter=400,
                C=1.0,
                class_weight="balanced",
                solver="lbfgs",
                n_jobs=1,
                random_state=args.seed,
            )
        elif args.model == "rf":
            clf = RandomForestClassifier(
                n_estimators=args.rf_trees,
                random_state=args.seed,
                n_jobs=-1,
                class_weight="balanced_subsample",
                min_samples_leaf=2,
            )
        else:
            raise ValueError("For binary mode, model must be logreg or rf.")

        clf.fit(X_tr, y_tr)
        p_va = clf.predict_proba(X_va)[:, 1]
        m = eval_binary(y_va, p_va)
        pred_out = p_va
    elif args.target_mode in ("multiclass_3bin", "multiclass_5bin"):
        if args.model == "logreg":
            clf = LogisticRegression(
                max_iter=500,
                C=1.0,
                class_weight="balanced",
                solver="lbfgs",
                n_jobs=1,
                random_state=args.seed,
                multi_class="auto",
            )
        elif args.model == "rf":
            clf = RandomForestClassifier(
                n_estimators=args.rf_trees,
                random_state=args.seed,
                n_jobs=-1,
                class_weight="balanced_subsample",
                min_samples_leaf=2,
            )
        else:
            raise ValueError("For multiclass mode, model must be logreg or rf.")

        clf.fit(X_tr, y_tr)
        pred_va_cls = clf.predict(X_va).astype(int)
        proba_va = clf.predict_proba(X_va)
        m = eval_multiclass(y_va.astype(int), proba_va, pred_va_cls)
        pred_out = pred_va_cls
    else:
        if args.model == "ridge":
            clf = Ridge(alpha=1.0, random_state=args.seed)
        elif args.model == "rf_reg":
            clf = RandomForestRegressor(
                n_estimators=args.rf_trees,
                random_state=args.seed,
                n_jobs=-1,
                min_samples_leaf=2,
            )
        else:
            raise ValueError("For continuous mode, model must be ridge or rf_reg.")

        clf.fit(X_tr, y_tr)
        pred_va = clf.predict(X_va).astype(float)
        m = eval_continuous(y_va.astype(float), pred_va)
        pred_out = pred_va

    metrics = {
        "feature_set": args.feature_set,
        "model": args.model,
        "target_mode": args.target_mode,
        "permute_y": bool(args.permute_y),
        "seed": int(args.seed),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_features": int(X.shape[1]),
        **{k: float(v) for k, v in m.items()},
    }

    with open(os.path.join(args.out_dir, "metrics_summary.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    if args.target_mode == "binary":
        pred_df = pd.DataFrame(
            {
                "y_true": y_va.astype(int),
                "y_pred_or_prob": pred_out.astype(float),
            }
        )
    elif args.target_mode in ("multiclass_3bin", "multiclass_5bin"):
        pred_df = pd.DataFrame(
            {
                "y_true": y_va.astype(int),
                "y_pred_or_prob": pred_out.astype(int),
            }
        )
    else:
        pred_df = pd.DataFrame(
            {
                "y_true": y_va.astype(float),
                "y_pred_or_prob": pred_out.astype(float),
            }
        )
    # Carry FID/IID for the paired DeLong test against
    # LDFormer. Rows are in va_idx order. The comparison
    # reads the score column as "prob" or "y_prob", so
    # alias it.
    _k = [s.split("::") for s in labeled_key.to_numpy()[va_idx]]
    pred_df.insert(0, "FID", [a for a, b in _k])
    pred_df.insert(1, "IID", [b for a, b in _k])
    if args.target_mode == "binary":
        pred_df["prob"] = pred_df["y_pred_or_prob"]
    pred_df.to_csv(os.path.join(args.out_dir, "validation_predictions.tsv"), sep="\t", index=False)

    if args.model == "rf" and hasattr(clf, "feature_importances_"):
        imp_df = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": clf.feature_importances_.astype(float),
            }
        ).sort_values("importance", ascending=False)
        imp_df.to_csv(os.path.join(args.out_dir, "feature_importance.tsv"), sep="\t", index=False)

    print("[DONE] baseline metrics")
    print(json.dumps(metrics, indent=2))
    print(f"[DONE] wrote: {args.out_dir}")


if __name__ == "__main__":
    run()
