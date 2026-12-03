r"""Polygenic score baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
from ..compat import read_plink_table, torch_load


# Covariates given to the PRS model by default: the
# same Age and Sex that LDFormer uses, so both models
# get matched information.
COV_NAMES_DEFAULT = ("Age", "Sex")


# ------------------------------------------------
# PRS weights parser
# ------------------------------------------------
def norm_chrom(s):
    s = s.astype(str).str.strip()
    s = s.str.replace(r"^chr", "", regex=True, case=False)
    s = s.str.replace(r"^0+(?=\d)", "", regex=True)
    s = s.replace({"23": "X", "24": "Y", "25": "X",
                   "26": "MT", "M": "MT"})
    return s.str.upper()


def parse_prs_weights(path):
    """
    Auto-detect format. Returns (DataFrame, mode).

    mode="id"  columns raw_id, rsid, a1, beta
      3-col: ID(rsID_A/G)  ALLELE1  BETA
      6-col PRS-CS: CHR SNP BP A1 A2 BETA

    mode="pos" columns chrom, pos, a1, a2, beta
      PGS Catalog cleaned: CHROM POS EA OA BETA
      Used because PGS Catalog scores key on chr/pos and
      often carry no rsID, while this cohort's pvar IDs
      look like rs3131972_A/G -- so a bare rsID matches
      nothing. Positions are matched instead and the
      pvar's own ID is what gets handed to plink2.
      REQUIRES the PGS file and the pvar to be on the
      same genome build.
    """
    head = pd.read_csv(path, sep="\t", dtype=str, nrows=1)
    hc = {c.strip().upper() for c in head.columns}
    if {"CHROM", "POS", "EA", "OA", "BETA"} <= hc:
        df = pd.read_csv(path, sep="\t", dtype=str)
        df.columns = [c.strip().upper() for c in df.columns]
        out = pd.DataFrame({
            "chrom": norm_chrom(df["CHROM"]).values,
            "pos": pd.to_numeric(
                df["POS"], errors="coerce").values,
            "a1": df["EA"].str.upper().str.strip().values,
            "a2": df["OA"].str.upper().str.strip().values,
            "beta": pd.to_numeric(
                df["BETA"], errors="coerce").values,
        })
        out = out.dropna(subset=["beta", "pos"])
        out = out[out["beta"] != 0.0]
        out["pos"] = out["pos"].astype(np.int64)
        return out.reset_index(drop=True), "pos"

    df = read_plink_table(path)
    nc = len(df.columns)
    if nc >= 6:
        snp = df.iloc[:, 1].astype(str)
        a1 = df.iloc[:, 3].astype(str)
        beta = pd.to_numeric(df.iloc[:, 5], errors="coerce")
    else:
        snp = df.iloc[:, 0].astype(str)
        a1 = df.iloc[:, 1].astype(str)
        beta = pd.to_numeric(
            df.iloc[:, 2], errors="coerce"
        )
    rsid = snp.str.replace(
        r"_[ACGT]+/[ACGT]+$", "", regex=True
    )
    out = pd.DataFrame({
        "raw_id": snp.values,
        "rsid": rsid.values,
        "a1": a1.str.upper().values,
        "beta": beta.values,
    })
    out = out.dropna(subset=["beta"])
    out = out[out["beta"] != 0.0].reset_index(drop=True)
    return out, "id"


# ------------------------------------------------
# pvar reader — ID/REF/ALT only (memory-light:
# the cohort pvar can be tens of millions of rows)
# ------------------------------------------------
def read_pvar_min(pvar_path):
    skip = 0
    header = ""
    with open(pvar_path) as f:
        for line in f:
            if line.startswith("##"):
                skip += 1
            else:
                header = line
                break
    cols = header.lstrip("#").split()
    want = ["CHROM", "POS", "ID", "REF", "ALT"]
    for c in want:
        if c not in cols:
            raise ValueError(
                f"pvar missing column: {c}"
            )
    pairs = sorted(
        (cols.index(c), c) for c in want
    )
    df = pd.read_csv(
        pvar_path, sep=r"\s+", dtype=str,
        skiprows=skip,
        usecols=[i for i, _ in pairs],
    )
    df.columns = [c for _, c in pairs]
    df["REF"] = df["REF"].str.upper()
    df["ALT"] = df["ALT"].str.upper()
    df["CHROM"] = norm_chrom(df["CHROM"])
    df["POS"] = pd.to_numeric(df["POS"], errors="coerce")
    df = df.dropna(subset=["POS"])
    df["POS"] = df["POS"].astype(np.int64)
    return df.reset_index(drop=True)


# ------------------------------------------------
# Confusion / metrics helpers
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
    thrs = np.linspace(0, 1, grid)
    best = (-1, 0.5, None)
    for t in thrs:
        tn, fp, fn, tp = compute_confusion(y, prob, t)
        prec, rec, f1, acc = precision_recall_f1(
            tn, fp, fn, tp
        )
        if f1 > best[0]:
            best = (
                f1, t,
                (tn, fp, fn, tp, prec, rec, acc),
            )
    return best


# ------------------------------------------------
# Main
# ------------------------------------------------
def run():
    ap = argparse.ArgumentParser(
        description="PRS baseline evaluation."
    )
    ap.add_argument(
        "--prs_weights", required=True,
        help="PRS weights file",
    )
    ap.add_argument(
        "--meta_pt", required=True,
        help="Training meta.pt (with sample_ids/splits)",
    )
    ap.add_argument(
        "--pheno_tsv", required=True,
        help="Phenotype TSV with FID/IID/LDL",
    )
    ap.add_argument(
        "--pfile_prefix", default="",
        help="Genome-wide pfile (default: meta pfile_prefix)",
    )
    ap.add_argument(
        "--task", default="100v190",
        choices=["100v190", "100v160"],
    )
    ap.add_argument(
        "--out_dir", required=True,
        help="Output directory",
    )
    ap.add_argument(
        "--covars", default=",".join(COV_NAMES_DEFAULT),
        help="Comma-separated covariates added to the "
             "PRS->probability model. Defaults to the "
             "same Age and Sex LDFormer uses, so the "
             "two models get matched information. A GWAS "
             "adjusted for covariates REMOVES them from "
             "the SNP betas, so the raw PRS carries none "
             "of that information on its own. Pass "
             "--covars '' for the genetics-only PRS.",
    )
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    covar_names = [
        c.strip() for c in args.covars.split(",")
        if c.strip()
    ]
    if covar_names:
        print(
            f"[INFO] covariates in PRS model: "
            f"{covar_names}",
            flush=True,
        )
    else:
        print(
            "[INFO] PRS model uses the score alone "
            "(no covariates)",
            flush=True,
        )

    # --- load meta ---
    print("[INFO] loading meta.pt", flush=True)
    meta = torch_load(args.meta_pt)
    sample_ids = meta["sample_ids"]
    # A plain list (snp_indices and patch_offsets are
    # tensors); only iterated below, so list, tensor or
    # ndarray all work.
    train_idx = meta["train_idx"]
    test_idx = meta["test_idx"]
    pfile = (
        args.pfile_prefix.strip()
        or str(meta.get("pfile_prefix", ""))
    )

    # --- load phenotype ---
    print("[INFO] loading phenotype", flush=True)
    # Explicit tab: a whitespace regex would collapse
    # empty cells and shift later columns.
    ph = pd.read_csv(
        args.pheno_tsv,
        sep="\t",
        dtype=str,
    )
    ph.columns = [
        c.lstrip("#").strip() for c in ph.columns
    ]
    ph["FID"] = ph["FID"].astype(str).str.strip()
    ph["IID"] = ph["IID"].astype(str).str.strip()
    ph["LDL"] = pd.to_numeric(
        ph["LDL"], errors="coerce"
    )
    ph = ph.set_index(["FID", "IID"])

    # --- task thresholds ---
    if args.task == "100v190":
        neg_thr, pos_thr = 100.0, 190.0
    else:
        neg_thr, pos_thr = 100.0, 160.0
    print(
        f"[INFO] task={args.task} "
        f"neg<{neg_thr} pos>={pos_thr}",
        flush=True,
    )

    # --- parse PRS weights ---
    print("[INFO] loading PRS weights", flush=True)
    prs, match_mode = parse_prs_weights(args.prs_weights)
    print(
        f"[INFO] {len(prs)} non-zero PRS variants",
        flush=True,
    )

    # --- match to pvar ---
    pvar_path = pfile + ".pvar"
    print(f"[INFO] reading {pvar_path}", flush=True)
    pvar = read_pvar_min(pvar_path)
    print(
        f"[INFO] pvar has {len(pvar)} variants",
        flush=True,
    )

    # plink2 --score errors on duplicate variant IDs;
    # drop them so the run does not abort.
    dup = pvar["ID"].duplicated(keep=False)
    if dup.any():
        print(
            f"[WARN] {int(dup.sum())} pvar rows have "
            f"duplicate IDs; excluded from scoring.",
            flush=True,
        )
        pvar = pvar[~dup]

    if match_mode == "pos":
        # PGS Catalog path: match on CHROM:POS, then use
        # the pvar's own ID so plink2 --score can find it.
        prs_matched = prs.merge(
            pvar, left_on=["chrom", "pos"],
            right_on=["CHROM", "POS"], how="inner",
        )
        n_id_match = len(prs_matched)
        print(
            f"[INFO] CHROM:POS match: {n_id_match}/"
            f"{len(prs)} ({n_id_match/max(len(prs),1):.1%})",
            flush=True,
        )
        if n_id_match == 0:
            print(
                "[ERROR] zero position matches -- almost "
                "certainly a genome-build mismatch.\n"
                f"  PGS  e.g. {prs['chrom'].iloc[0]}:"
                f"{prs['pos'].iloc[0]}\n"
                f"  pvar e.g. {pvar['CHROM'].iloc[0]}:"
                f"{pvar['POS'].iloc[0]}",
                flush=True,
            )
            sys.exit(1)
        if n_id_match / len(prs) < 0.5:
            print(
                "[WARN] under half the PGS variants were "
                "found. Check the genome build -- an "
                "under-matched PRS looks artificially "
                "weak as a baseline.",
                flush=True,
            )
    else:
        prs_matched = None

    # PRS IDs may be plain rsIDs or rsID_REF/ALT.
    # Try both keys and keep whichever matches more.
    pvar_ids = set(pvar["ID"].values)
    n_strip = 0 if match_mode == "pos" else int(
        prs["rsid"].isin(pvar_ids).sum())
    n_raw = 0 if match_mode == "pos" else int(
        prs["raw_id"].isin(pvar_ids).sum())
    if match_mode != "pos":
        key = "rsid" if n_strip >= n_raw else "raw_id"
        n_id_match = max(n_strip, n_raw)
        print(
            f"[INFO] ID match: stripped={n_strip} "
            f"raw={n_raw} -> using '{key}'",
            flush=True,
        )
    if match_mode != "pos" and n_id_match == 0:
        print(
            "[ERROR] zero ID matches.\n"
            f"  pvar IDs : {list(pvar['ID'].head(5))}\n"
            f"  PRS rsids: {list(prs['rsid'].head(5))}\n"
            f"  PRS raw  : {list(prs['raw_id'].head(5))}",
            flush=True,
        )
        sys.exit(1)

    if match_mode != "pos":
        prs_matched = prs.merge(
            pvar, left_on=key, right_on="ID", how="inner"
        )

    # plink2 --score aborts if the effect allele is not
    # one of the variant's alleles, so drop those here
    # (strand flips / allele-code mismatches).
    alt_sets = [
        set(str(a).split(","))
        for a in prs_matched["ALT"]
    ]
    allele_ok = np.array([
        (a1 == ref) or (a1 in alts)
        for a1, ref, alts in zip(
            prs_matched["a1"],
            prs_matched["REF"],
            alt_sets,
        )
    ])
    if match_mode == "pos":
        # Position alone can collide with a different
        # variant at the same coordinate (multi-allelic
        # sites), so require the OTHER allele to match
        # the pvar too.
        other_ok = np.array([
            (a2 == ref) or (a2 in alts)
            for a2, ref, alts in zip(
                prs_matched["a2"],
                prs_matched["REF"],
                alt_sets,
            )
        ])
        allele_ok = allele_ok & other_ok
    n_bad = int((~allele_ok).sum())
    if n_bad:
        print(
            f"[WARN] {n_bad} variants dropped: effect "
            f"allele not in pvar REF/ALT (strand flip?)",
            flush=True,
        )
    prs_matched = prs_matched[allele_ok]
    prs_matched = prs_matched.drop_duplicates(
        subset="ID", keep="first"
    )
    n_match = len(prs_matched)
    print(
        f"[INFO] usable {n_match}/{len(prs)} "
        f"PRS variants",
        flush=True,
    )
    if n_match == 0:
        print(
            "[ERROR] no usable variants after allele "
            "check.",
            flush=True,
        )
        sys.exit(1)

    # --- write plink2 score file ---
    score_path = os.path.join(
        args.out_dir, "prs_score_input.txt"
    )
    score_df = pd.DataFrame({
        "ID": prs_matched["ID"].values,
        "A1": prs_matched["a1"].values,
        "BETA": prs_matched["beta"].values,
    })
    score_df.to_csv(
        score_path, sep="\t", index=False
    )
    print(
        f"[INFO] score file: {score_path} "
        f"({len(score_df)} variants)",
        flush=True,
    )

    # --- run plink2 --score ---
    prs_prefix = os.path.join(args.out_dir, "prs")
    cmd = [
        "plink2",
        "--pfile", pfile,
        "--score", score_path, "1", "2", "3",
        "header",
        "--out", prs_prefix,
    ]
    print(
        f"[PRS] {' '.join(cmd)}",
        flush=True,
    )
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, flush=True)
        print(r.stderr, flush=True)
        sys.exit(1)
    print("[OK] plink2 --score done", flush=True)

    # --- read .sscore ---
    sscore_path = prs_prefix + ".sscore"
    ss = read_plink_table(sscore_path)
    ss.columns = [c.lstrip("#") for c in ss.columns]
    if "IID" not in ss.columns:
        raise ValueError(
            f"{sscore_path} has no IID column: "
            f"{list(ss.columns)}"
        )
    ss["IID"] = ss["IID"].astype(str).str.strip()
    if "FID" in ss.columns:
        ss["FID"] = ss["FID"].astype(str).str.strip()
    else:
        # plink2 omits FID when every FID is 0.
        print(
            "[WARN] .sscore has no FID column; "
            "joining on IID with FID='0'.",
            flush=True,
        )
        ss["FID"] = "0"
    score_cols = [
        c for c in ss.columns
        if "SCORE" in c.upper()
    ]
    if not score_cols:
        score_cols = [ss.columns[-1]]
    score_col = score_cols[-1]
    ss["prs"] = pd.to_numeric(
        ss[score_col], errors="coerce"
    )
    ss = ss.set_index(["FID", "IID"])
    print(
        f"[INFO] PRS computed for {len(ss)} "
        f"individuals (col={score_col})",
        flush=True,
    )

    # --- build split arrays ---
    def get_split(indices):
        ys, scores = [], []
        fids, iids = [], []
        covs = []
        for idx in indices:
            fid, iid = sample_ids[int(idx)]
            fid = str(fid).strip()
            iid = str(iid).strip()
            key = (fid, iid)
            if key not in ph.index:
                continue
            ldl = ph.loc[key, "LDL"]
            if isinstance(ldl, pd.Series):
                ldl = ldl.iloc[0]
            if pd.isna(ldl):
                continue
            if ldl < neg_thr:
                y = 0
            elif ldl >= pos_thr:
                y = 1
            else:
                continue
            if key not in ss.index:
                continue
            p = ss.loc[key, "prs"]
            if isinstance(p, pd.Series):
                p = p.iloc[0]
            if pd.isna(p):
                continue
            row = ph.loc[key] if covar_names else None
            cvals = []
            for c in covar_names:
                v = row.get(c, np.nan)
                if isinstance(v, pd.Series):
                    v = v.iloc[0]
                v = pd.to_numeric(v, errors="coerce")
                cvals.append(
                    float(v) if not pd.isna(v) else np.nan
                )
            ys.append(y)
            scores.append(float(p))
            fids.append(fid)
            iids.append(iid)
            covs.append(cvals)
        cov_arr = (
            np.array(covs, dtype=np.float64)
            if covar_names
            else np.zeros((len(ys), 0))
        )
        return (
            np.array(ys),
            np.array(scores),
            fids,
            iids,
            cov_arr,
        )

    y_tr, prs_tr, _, _, cov_tr = get_split(train_idx)
    y_te, prs_te, fids_te, iids_te, cov_te = get_split(
        test_idx
    )
    print(
        f"[INFO] train: n={len(y_tr)} "
        f"pos={int(y_tr.sum())} "
        f"neg={int((y_tr==0).sum())}",
        flush=True,
    )
    print(
        f"[INFO] test:  n={len(y_te)} "
        f"pos={int(y_te.sum())} "
        f"neg={int((y_te==0).sum())}",
        flush=True,
    )

    # --- logistic regression: PRS -> P(high LDL) ---
    # Standardize with TRAIN mean/std before fitting.
    # Raw PRS values are ~1e-4 (betas are ~1e-5), and
    # sklearn's default L2 penalty would shrink the
    # coefficient to ~0 on that scale, flattening every
    # probability to the base rate and wrecking
    # Brier/BCE/F1. z-scoring + C=1e6 keeps the fit
    # effectively unpenalized. Same train-stats-only
    # convention as cov_fit elsewhere in the pipeline.
    from sklearn.linear_model import LogisticRegression

    prs_mu = float(np.mean(prs_tr))
    prs_sd = float(np.std(prs_tr)) + 1e-12
    z_tr = ((prs_tr - prs_mu) / prs_sd).reshape(-1, 1)
    z_te = ((prs_te - prs_mu) / prs_sd).reshape(-1, 1)
    print(
        f"[PRS] train mu={prs_mu:.8g} "
        f"sd={prs_sd:.8g}",
        flush=True,
    )

    # Covariates: z-scored on TRAIN stats, missing values
    # imputed to the train mean (i.e. 0 after scaling).
    cov_stats = {}
    if covar_names:
        c_tr = cov_tr.copy()
        c_te = cov_te.copy()
        for j, name in enumerate(covar_names):
            col = c_tr[:, j]
            mu = float(np.nanmean(col))
            sd = float(np.nanstd(col)) + 1e-12
            cov_stats[name] = (mu, sd)
            n_miss_tr = int(np.isnan(col).sum())
            n_miss_te = int(np.isnan(c_te[:, j]).sum())
            print(
                f"[COV] {name}: mu={mu:.6g} sd={sd:.6g} "
                f"miss train={n_miss_tr} test={n_miss_te}",
                flush=True,
            )
            c_tr[:, j] = (col - mu) / sd
            c_te[:, j] = (c_te[:, j] - mu) / sd
        c_tr = np.nan_to_num(c_tr, nan=0.0)
        c_te = np.nan_to_num(c_te, nan=0.0)
        X_tr = np.hstack([z_tr, c_tr])
        X_te = np.hstack([z_te, c_te])
    else:
        X_tr, X_te = z_tr, z_te

    lr = LogisticRegression(C=1e6, max_iter=5000)
    lr.fit(X_tr, y_tr)
    prob_te = lr.predict_proba(X_te)[:, 1]
    coef = float(lr.coef_[0][0])
    intercept = float(lr.intercept_[0])
    term_coefs = {"PRS": coef}
    for j, name in enumerate(covar_names, start=1):
        term_coefs[name] = float(lr.coef_[0][j])
    print(
        f"[LR] coef={coef:.6f} "
        f"intercept={intercept:.6f} (on z-scored PRS)",
        flush=True,
    )
    if covar_names:
        extra = "  ".join(
            f"{k}={v:+.4f}"
            for k, v in term_coefs.items() if k != "PRS"
        )
        print(f"[LR] covariate coefs: {extra}", flush=True)
    if coef < 0:
        print(
            "[WARN] negative LR coef — higher PRS "
            "predicts LOWER LDL? Check PRS direction.",
            flush=True,
        )

    # --- metrics ---
    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
    )

    auc = float(roc_auc_score(y_te, prob_te))
    auprc = float(
        average_precision_score(y_te, prob_te)
    )
    # Raw-score AUROC: rank-only, no calibration step.
    # Differs from `auc` only in direction if coef < 0.
    auc_raw = float(roc_auc_score(y_te, prs_te))
    brier = float(
        np.mean((prob_te - y_te.astype(np.float64)) ** 2)
    )
    eps = 1e-7
    bce = -float(np.mean(
        y_te * np.log(prob_te + eps)
        + (1 - y_te) * np.log(1 - prob_te + eps)
    ))

    tn, fp, fn, tp = compute_confusion(
        y_te, prob_te, 0.5
    )
    prec, rec, f1, acc = precision_recall_f1(
        tn, fp, fn, tp
    )
    thr05 = (tn, fp, fn, tp, prec, rec, f1, acc)

    best_f1, best_thr, best_extra = (
        best_threshold_by_f1(y_te, prob_te)
    )
    tn2, fp2, fn2, tp2, prec2, rec2, acc2 = best_extra

    summary = {
        "split": "test",
        "model": "PRS_baseline",
        "task": args.task,
        "n": int(len(y_te)),
        "n_pos": int(y_te.sum()),
        "n_neg": int((y_te == 0).sum()),
        "pos_rate": round(float(np.mean(y_te)), 6),
        "n_prs_variants_matched": n_match,
        "n_prs_variants_used": len(score_df),
        "loss_bce": round(bce, 6),
        "auroc": round(auc, 6),
        "auroc_raw_prs": round(auc_raw, 6),
        "auprc": round(auprc, 6),
        "brier_score": round(brier, 6),
        "threshold_0.5": {
            "threshold": 0.5,
            "accuracy": round(float(acc), 6),
            "precision": round(float(prec), 6),
            "recall": round(float(rec), 6),
            "f1": round(float(f1), 6),
            "tn": int(tn), "fp": int(fp),
            "fn": int(fn), "tp": int(tp),
        },
        "threshold_best_f1_same_split": {
            "threshold": round(float(best_thr), 6),
            "accuracy": round(float(acc2), 6),
            "precision": round(float(prec2), 6),
            "recall": round(float(rec2), 6),
            "f1": round(float(best_f1), 6),
            "tn": int(tn2), "fp": int(fp2),
            "fn": int(fn2), "tp": int(tp2),
        },
        "probability_summary": {
            "pos_mean": round(float(
                np.mean(prob_te[y_te == 1])
            ), 6),
            "neg_mean": round(float(
                np.mean(prob_te[y_te == 0])
            ), 6),
            "pos_median": round(float(
                np.median(prob_te[y_te == 1])
            ), 6),
            "neg_median": round(float(
                np.median(prob_te[y_te == 0])
            ), 6),
        },
        "covariates": list(covar_names),
        "logistic_regression": {
            "coef": round(coef, 6),
            "intercept": round(intercept, 6),
            "prs_train_mean": prs_mu,
            "prs_train_std": prs_sd,
            "term_coefs": {
                k: round(v, 6)
                for k, v in term_coefs.items()
            },
            "covariate_train_stats": {
                k: [round(v[0], 6), round(v[1], 6)]
                for k, v in cov_stats.items()
            },
            "note": "fit on z-scored PRS + z-scored "
                    "covariates, train split",
        },
    }

    out_json = os.path.join(
        args.out_dir, "prs_metrics_summary.json"
    )
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] {out_json}", flush=True)

    # --- predictions TSV ---
    pred_df = pd.DataFrame({
        "FID": fids_te,
        "IID": iids_te,
        "y_true": y_te.astype(int),
        "prs_raw": np.round(prs_te, 8),
        "prob": np.round(prob_te, 6),
        "pred_0.5": (prob_te >= 0.5).astype(int),
        "pred_best": (
            prob_te >= best_thr
        ).astype(int),
    })
    pred_path = os.path.join(
        args.out_dir, "prs_predictions.tsv"
    )
    pred_df.to_csv(pred_path, sep="\t", index=False)
    print(f"[OK] {pred_path}", flush=True)

    # --- thresholds TSV ---
    thr_df = pd.DataFrame([
        {
            "kind": "threshold_0.5",
            "threshold": 0.5,
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "tn": int(tn), "fp": int(fp),
            "fn": int(fn), "tp": int(tp),
        },
        {
            "kind": "threshold_best_f1_same_split",
            "threshold": float(best_thr),
            "accuracy": float(acc2),
            "precision": float(prec2),
            "recall": float(rec2),
            "f1": float(best_f1),
            "tn": int(tn2), "fp": int(fp2),
            "fn": int(fn2), "tp": int(tp2),
        },
    ])
    thr_path = os.path.join(
        args.out_dir, "prs_metrics_thresholds.tsv"
    )
    thr_df.to_csv(thr_path, sep="\t", index=False)
    print(f"[OK] {thr_path}", flush=True)

    # --- plots ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import (
            roc_curve,
            precision_recall_curve,
        )

        # ROC
        fpr, tpr, _ = roc_curve(y_te, prob_te)
        plt.figure()
        plt.plot(fpr, tpr, lw=2,
                 label=f"PRS AUROC={auc:.4f}")
        plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC — PRS baseline {args.task}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        roc_path = os.path.join(
            args.out_dir, "prs_roc.png"
        )
        plt.savefig(
            roc_path, dpi=150, bbox_inches="tight"
        )
        plt.close()
        print(f"[OK] {roc_path}", flush=True)

        # PR
        pr_prec, pr_rec, _ = precision_recall_curve(
            y_te, prob_te
        )
        plt.figure()
        plt.plot(pr_rec, pr_prec, lw=2,
                 label=f"PRS AUPRC={auprc:.4f}")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"PR — PRS baseline {args.task}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        pr_path = os.path.join(
            args.out_dir, "prs_pr.png"
        )
        plt.savefig(
            pr_path, dpi=150, bbox_inches="tight"
        )
        plt.close()
        print(f"[OK] {pr_path}", flush=True)

        # Calibration
        n_bins = 10
        bin_edges = np.linspace(0, 1, n_bins + 1)
        centers, means = [], []
        for i in range(n_bins):
            lo = bin_edges[i]
            hi = bin_edges[i + 1]
            if i < n_bins - 1:
                mask = (prob_te >= lo) & (prob_te < hi)
            else:
                mask = (prob_te >= lo) & (prob_te <= hi)
            if mask.sum() > 0:
                centers.append(float((lo + hi) / 2))
                means.append(float(y_te[mask].mean()))
        if centers:
            plt.figure()
            plt.plot(
                [0, 1], [0, 1], "k--", alpha=0.4
            )
            plt.bar(
                centers, means,
                width=1 / n_bins,
                alpha=0.7,
                edgecolor="black",
            )
            plt.xlabel("Predicted probability")
            plt.ylabel("Observed frequency")
            plt.title(
                f"Calibration — PRS {args.task}"
            )
            plt.grid(True, alpha=0.3)
            cal_path = os.path.join(
                args.out_dir,
                "prs_calibration.png",
            )
            plt.savefig(
                cal_path, dpi=150,
                bbox_inches="tight",
            )
            plt.close()
            print(f"[OK] {cal_path}", flush=True)

    except ImportError:
        print(
            "[WARN] matplotlib/sklearn not available;"
            " skipping plots.",
            flush=True,
        )

    # --- summary ---
    print("\n" + "=" * 50, flush=True)
    print(
        f"PRS BASELINE — {args.task}", flush=True
    )
    print(f"  AUROC      = {auc:.4f}", flush=True)
    print(
        f"  AUROC(raw) = {auc_raw:.4f}", flush=True
    )
    print(f"  AUPRC      = {auprc:.4f}", flush=True)
    print(f"  Brier      = {brier:.4f}", flush=True)
    print(f"  BCE        = {bce:.4f}", flush=True)
    print(f"  F1@0.5     = {f1:.4f}", flush=True)
    print(
        f"  F1@best    = {best_f1:.4f} "
        f"(thr={best_thr:.4f})",
        flush=True,
    )
    print(
        f"  variants   = {len(score_df)} matched",
        flush=True,
    )
    print(
        "  covariates = "
        + (", ".join(covar_names) if covar_names
           else "none (PRS alone)"),
        flush=True,
    )
    print("=" * 50, flush=True)


if __name__ == "__main__":
    run()
