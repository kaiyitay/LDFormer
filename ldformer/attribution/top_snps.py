"""Top SNPs from the tabular baselines."""

from __future__ import annotations

import argparse
import math
import os
import re
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from ..compat import read_plink_table


RUN_RE = re.compile(
    r"^bsl_bin_(?P<low>\d+)v(?P<high>\d+)_feat-(?P<feat>.+)_model-(?P<model>logreg|rf)_seed(?P<seed>\d+)$"
)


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


def read_pvar(pvar_path: str) -> pd.DataFrame:
    pvar = read_plink_table(pvar_path)
    pvar.columns = [c.lstrip("#") for c in pvar.columns]
    req = ["ID"]
    for c in req:
        if c not in pvar.columns:
            raise ValueError(f"PVAR missing required column: {c}")
    pvar = pvar.reset_index().rename(columns={"index": "var_idx"})
    pvar["var_idx"] = pvar["var_idx"].astype(int)

    # Harmonize optional columns
    col_map = {}
    if "CHROM" in pvar.columns:
        col_map["CHROM"] = "chrom"
    elif "chrom" in pvar.columns:
        col_map["chrom"] = "chrom"
    if "POS" in pvar.columns:
        col_map["POS"] = "pos"
    elif "pos" in pvar.columns:
        col_map["pos"] = "pos"
    if "REF" in pvar.columns:
        col_map["REF"] = "ref"
    if "ALT" in pvar.columns:
        col_map["ALT"] = "alt"
    pvar = pvar.rename(columns=col_map)
    for c in ["chrom", "pos", "ref", "alt"]:
        if c not in pvar.columns:
            pvar[c] = pd.NA
    return pvar


def resolve_lead_var_indices(lead: pd.DataFrame, pvar: pd.DataFrame) -> np.ndarray:
    lead = lead.copy()
    lead.columns = [c.strip() for c in lead.columns]

    if "var_idx" in lead.columns:
        out = pd.to_numeric(lead["var_idx"], errors="coerce").dropna().astype(int)
        out = out[(out >= 0) & (out < len(pvar))].drop_duplicates().to_numpy(dtype=np.int64)
        if out.size == 0:
            raise ValueError("No valid var_idx found in lead_snps table.")
        return np.sort(out)

    key_candidates = ["plink_id", "variant_id", "lead_rsid", "lead_key", "rsid"]
    key_col = None
    for c in key_candidates:
        if c in lead.columns:
            key_col = c
            break
    if key_col is None:
        raise ValueError(
            "lead_snps table has no var_idx and no key column among "
            + ", ".join(key_candidates)
        )

    key_df = lead[[key_col]].rename(columns={key_col: "ID"}).dropna().drop_duplicates()
    out = (
        key_df.merge(pvar[["var_idx", "ID"]], on="ID", how="inner")["var_idx"]
        .drop_duplicates()
        .astype(int)
        .to_numpy(dtype=np.int64)
    )
    if out.size == 0:
        raise ValueError(f"Could not map any lead variants using {key_col}.")
    return np.sort(out)


def load_lead_dosage_matrix(
    pgen_path: str,
    n_samples: int,
    n_variants: int,
    var_indices: np.ndarray,
) -> np.ndarray:
    import pgenlib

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


def make_binary_labels(merged: pd.DataFrame, pheno_col: str, low: float, high: float) -> pd.DataFrame:
    x = merged.copy()
    x["y"] = np.nan
    x.loc[x[pheno_col] < low, "y"] = 0.0
    x.loc[x[pheno_col] >= high, "y"] = 1.0
    x = x.dropna(subset=["y"]).copy()
    x["y"] = x["y"].astype(int)
    return x


def build_covariates(df: pd.DataFrame, covariates: List[str]) -> np.ndarray:
    x = df.copy()
    for c in covariates:
        if c not in x.columns:
            x[c] = np.nan
        x[c] = pd.to_numeric(x[c], errors="coerce")
    return x[covariates].to_numpy(dtype=np.float32)


def parse_run_name(run_name: str) -> Optional[Dict[str, object]]:
    m = RUN_RE.match(run_name)
    if not m:
        return None
    return {
        "run_name": run_name,
        "low": int(m.group("low")),
        "high": int(m.group("high")),
        "feature_set": str(m.group("feat")),
        "model": str(m.group("model")),
        "seed": int(m.group("seed")),
    }


def concentration_stats(norm_importance: np.ndarray) -> Dict[str, float]:
    p = norm_importance[norm_importance > 0]
    if p.size == 0:
        return {
            "top1_share": float("nan"),
            "top5_share": float("nan"),
            "top10_share": float("nan"),
            "effective_snp_count": float("nan"),
            "entropy_norm": float("nan"),
        }
    ps = np.sort(p)[::-1]
    ent = -float(np.sum(p * np.log(p + 1e-15)))
    ent_norm = ent / math.log(len(p)) if len(p) > 1 else 0.0
    return {
        "top1_share": float(ps[:1].sum()),
        "top5_share": float(ps[:5].sum()),
        "top10_share": float(ps[:10].sum()),
        "effective_snp_count": float(1.0 / np.sum(p * p)),
        "entropy_norm": float(ent_norm),
    }


def load_variant_annotation(annot_path: str) -> pd.DataFrame:
    ann = pd.read_csv(annot_path, sep="\t", dtype=str)
    ann.columns = [c.strip() for c in ann.columns]
    keep_pref = [
        "var_idx",
        "variant_id",
        "plink_id",
        "ID",
        "rsid",
        "chrom",
        "pos",
        "gene_symbol",
        "nearest_gene",
        "distance_to_gene",
        "consequence",
        "is_coding",
        "is_lof",
        "is_missense",
        "is_splice",
        "is_regulatory",
    ]
    keep_cols = [c for c in keep_pref if c in ann.columns]
    if len(keep_cols) == 0:
        raise ValueError(f"Annotation file has none of expected columns: {annot_path}")
    ann = ann[keep_cols].copy()
    if "var_idx" in ann.columns:
        ann["var_idx"] = pd.to_numeric(ann["var_idx"], errors="coerce")
        ann = ann.dropna(subset=["var_idx"]).copy()
        ann["var_idx"] = ann["var_idx"].astype(int)
    return ann


def merge_annotation(run_df: pd.DataFrame, ann: pd.DataFrame) -> pd.DataFrame:
    out = run_df.copy()
    # Priority: var_idx exact merge
    if "var_idx" in ann.columns:
        a = ann.drop_duplicates(subset=["var_idx"])
        out = out.merge(a, on="var_idx", how="left", suffixes=("", "_ann"))
        return out

    # Fallback by variant id columns
    for key in ["variant_id", "plink_id", "ID", "rsid"]:
        if key in ann.columns:
            a = ann.drop_duplicates(subset=[key]).rename(columns={key: "variant_id"})
            out = out.merge(a, on="variant_id", how="left", suffixes=("", "_ann"))
            return out
    return out


def run() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline_metrics_tsv", required=True, help="baseline_all_metrics.tsv")
    ap.add_argument("--pfile_prefix", required=True, help="PLINK2 pfile prefix")
    ap.add_argument("--lead_snps_in_cohort", required=True)
    ap.add_argument("--pheno_tsv_no_cov", required=True)
    ap.add_argument("--pheno_tsv_with_cov", required=True)
    ap.add_argument("--pheno_col", default="LDL")
    ap.add_argument("--include_feature_sets", default="lead_snp,lead_plus_covariate")
    ap.add_argument("--include_models", default="logreg,rf")
    ap.add_argument("--min_auroc", type=float, default=0.0)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--rf_trees", type=int, default=600)
    ap.add_argument(
        "--variant_annotation_tsv",
        default="",
        help="Optional annotated variant table (e.g. variants_annotated.tsv) "
        "to append gene/consequence fields.",
    )
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    per_run_dir = os.path.join(args.out_dir, "per_run")
    os.makedirs(per_run_dir, exist_ok=True)

    include_feats = {x.strip() for x in args.include_feature_sets.split(",") if x.strip()}
    include_models = {x.strip() for x in args.include_models.split(",") if x.strip()}

    print("[INFO] reading baseline metrics table")
    base = pd.read_csv(args.baseline_metrics_tsv, sep="\t")
    if "run_name" in base.columns:
        run_name_col = "run_name"
    elif "run_dir" in base.columns:
        run_name_col = "run_dir"
    else:
        raise ValueError("baseline_metrics_tsv missing run_name/run_dir column")

    if "target_mode" in base.columns:
        base = base[base["target_mode"].astype(str) == "binary"].copy()
    if "permute_y" in base.columns:
        base = base[base["permute_y"].astype(str).str.lower() != "true"].copy()
    if "auroc" in base.columns:
        base["auroc"] = pd.to_numeric(base["auroc"], errors="coerce")
        base = base[base["auroc"] >= args.min_auroc].copy()

    parsed_rows = []
    for _, r in base.iterrows():
        run_name = str(r[run_name_col])
        p = parse_run_name(run_name)
        if p is None:
            continue
        if p["feature_set"] not in include_feats:
            continue
        if p["model"] not in include_models:
            continue
        if "auroc" in r:
            p["auroc_val"] = float(r["auroc"]) if pd.notna(r["auroc"]) else float("nan")
        else:
            p["auroc_val"] = float("nan")
        parsed_rows.append(p)

    runs = pd.DataFrame(parsed_rows)
    if len(runs) == 0:
        raise ValueError("No binary runs selected after filtering.")
    runs = runs.sort_values(["high", "low", "feature_set", "model", "seed"]).reset_index(drop=True)
    runs.to_csv(os.path.join(args.out_dir, "selected_runs.tsv"), sep="\t", index=False)
    print(f"[INFO] selected runs: {len(runs)}")

    psam_path = args.pfile_prefix + ".psam"
    pvar_path = args.pfile_prefix + ".pvar"
    pgen_path = args.pfile_prefix + ".pgen"
    for fp in [psam_path, pvar_path, pgen_path]:
        if not os.path.exists(fp):
            raise FileNotFoundError(fp)

    print("[INFO] loading psam/pvar/leads and precomputing lead dosage matrix")
    psam = read_psam(psam_path)
    pvar = read_pvar(pvar_path)
    lead = pd.read_csv(args.lead_snps_in_cohort, sep="\t", dtype=str)
    lead_idx = resolve_lead_var_indices(lead, pvar)

    lead_meta = pvar.loc[lead_idx, ["var_idx", "ID", "chrom", "pos", "ref", "alt"]].copy()
    lead_meta = lead_meta.rename(columns={"ID": "variant_id"})
    lead_meta["lead_feature_idx"] = np.arange(len(lead_meta), dtype=int)

    ann = None
    if args.variant_annotation_tsv:
        print(f"[INFO] loading optional annotation table: {args.variant_annotation_tsv}")
        ann = load_variant_annotation(args.variant_annotation_tsv)

    lead_dose_all = load_lead_dosage_matrix(
        pgen_path=pgen_path,
        n_samples=len(psam),
        n_variants=len(pvar),
        var_indices=lead_idx,
    )

    covariates = ["Age", "Sex"]
    ph_no_cov = read_pheno(args.pheno_tsv_no_cov, args.pheno_col)
    ph_with_cov = read_pheno(args.pheno_tsv_with_cov, args.pheno_col)

    sample_key = psam["FID"].astype(str) + "::" + psam["IID"].astype(str)
    sample_to_psam_idx = {k: i for i, k in enumerate(sample_key.tolist())}

    all_rows: List[pd.DataFrame] = []
    conc_rows: List[Dict[str, object]] = []

    for i, run in runs.iterrows():
        run_name = str(run["run_name"])
        low = float(run["low"])
        high = float(run["high"])
        feat = str(run["feature_set"])
        model = str(run["model"])
        seed = int(run["seed"])

        ph = ph_with_cov if feat in ("covariate", "lead_plus_covariate") else ph_no_cov
        merged = psam.merge(ph, on=["FID", "IID"], how="inner")
        labeled = make_binary_labels(merged, args.pheno_col, low, high)

        labeled_key = labeled["FID"].astype(str) + "::" + labeled["IID"].astype(str)
        sample_idx = np.array([sample_to_psam_idx[k] for k in labeled_key.tolist()], dtype=np.int64)
        y = labeled["y"].to_numpy(dtype=int)

        x_lead = lead_dose_all[sample_idx, :]
        if feat == "lead_snp":
            X = x_lead
        elif feat == "lead_plus_covariate":
            x_cov = build_covariates(labeled, covariates)
            X = np.concatenate([x_lead, x_cov], axis=1)
        else:
            # covariate-only has no SNP effects; skip for this analysis
            continue
        X = X.astype(np.float32)

        idx_all = np.arange(len(y))
        tr_idx, va_idx = train_test_split(
            idx_all,
            test_size=0.2,
            random_state=seed,
            stratify=y,
        )
        X_tr = X[tr_idx]
        y_tr = y[tr_idx]

        imp = SimpleImputer(strategy="median")
        X_tr = imp.fit_transform(X_tr)

        if model == "logreg":
            clf = LogisticRegression(
                max_iter=400,
                C=1.0,
                class_weight="balanced",
                solver="lbfgs",
                n_jobs=1,
                random_state=seed,
            )
            clf.fit(X_tr, y_tr)
            coef = clf.coef_[0, : len(lead_idx)].astype(float)
            imp_raw = np.abs(coef)
            direction = np.sign(coef)
        elif model == "rf":
            clf = RandomForestClassifier(
                n_estimators=args.rf_trees,
                random_state=seed,
                n_jobs=-1,
                class_weight="balanced_subsample",
                min_samples_leaf=2,
            )
            clf.fit(X_tr, y_tr)
            imp_raw = clf.feature_importances_[: len(lead_idx)].astype(float)
            direction = np.full_like(imp_raw, np.nan, dtype=float)
        else:
            continue

        s = float(np.sum(imp_raw))
        imp_norm = imp_raw / s if s > 0 else np.zeros_like(imp_raw)
        order = np.argsort(-imp_norm)
        rank = np.empty_like(order)
        rank[order] = np.arange(1, len(order) + 1)

        stats = concentration_stats(imp_norm)
        conc_rows.append(
            {
                "run_name": run_name,
                "low_thr": low,
                "high_thr": high,
                "feature_set": feat,
                "model": model,
                "seed": seed,
                "n_labeled": int(len(labeled)),
                "n_pos": int((y == 1).sum()),
                "n_neg": int((y == 0).sum()),
                "top1_share": stats["top1_share"],
                "top5_share": stats["top5_share"],
                "top10_share": stats["top10_share"],
                "effective_snp_count": stats["effective_snp_count"],
                "entropy_norm": stats["entropy_norm"],
            }
        )

        run_df = lead_meta.copy()
        run_df["run_name"] = run_name
        run_df["low_thr"] = low
        run_df["high_thr"] = high
        run_df["feature_set"] = feat
        run_df["model"] = model
        run_df["seed"] = seed
        run_df["importance_raw"] = imp_raw
        run_df["importance_norm"] = imp_norm
        run_df["direction"] = direction
        run_df["rank"] = rank.astype(int)
        if ann is not None:
            run_df = merge_annotation(run_df, ann)

        top_df = run_df.sort_values("rank").head(args.top_k).copy()
        top_path = os.path.join(per_run_dir, f"{run_name}.top{args.top_k}.tsv")
        top_df.to_csv(top_path, sep="\t", index=False)
        print(
            f"[RUN {i+1}/{len(runs)}] {run_name}: "
            f"top1_share={stats['top1_share']:.4f} top10_share={stats['top10_share']:.4f} "
            f"effective_snp_count={stats['effective_snp_count']:.1f}"
        )
        all_rows.append(run_df)

    if len(all_rows) == 0:
        raise ValueError("No run rows were generated for SNP effect analysis.")

    all_imp = pd.concat(all_rows, ignore_index=True)
    all_imp_path = os.path.join(args.out_dir, "all_run_snp_importance.tsv")
    all_imp.to_csv(all_imp_path, sep="\t", index=False)

    grp_cols = ["var_idx", "variant_id", "chrom", "pos", "ref", "alt"]
    extra_grp = [
        "gene_symbol",
        "nearest_gene",
        "distance_to_gene",
        "consequence",
        "is_coding",
        "is_lof",
        "is_missense",
        "is_splice",
        "is_regulatory",
    ]
    grp_cols = grp_cols + [c for c in extra_grp if c in all_imp.columns]
    agg = (
        all_imp.groupby(grp_cols, dropna=False)
        .agg(
            n_runs_present=("run_name", "nunique"),
            mean_importance_norm=("importance_norm", "mean"),
            median_importance_norm=("importance_norm", "median"),
            max_importance_norm=("importance_norm", "max"),
            mean_rank=("rank", "mean"),
            best_rank=("rank", "min"),
        )
        .reset_index()
        .sort_values(["mean_importance_norm", "max_importance_norm"], ascending=[False, False])
    )
    agg_path = os.path.join(args.out_dir, "snp_importance_across_runs.tsv")
    agg.to_csv(agg_path, sep="\t", index=False)

    conc = pd.DataFrame(conc_rows).sort_values(["high_thr", "low_thr", "feature_set", "model", "seed"])
    conc_path = os.path.join(args.out_dir, "run_signal_concentration.tsv")
    conc.to_csv(conc_path, sep="\t", index=False)

    top_summary = os.path.join(args.out_dir, "summary_top20_across_runs.tsv")
    agg.head(20).to_csv(top_summary, sep="\t", index=False)

    print("[DONE] wrote SNP effect outputs:")
    print(f"  {all_imp_path}")
    print(f"  {agg_path}")
    print(f"  {conc_path}")
    print(f"  {top_summary}")
    print(f"  {per_run_dir}/")


if __name__ == "__main__":
    run()
