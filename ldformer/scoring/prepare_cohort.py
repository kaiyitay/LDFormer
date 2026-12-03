r"""Normalise an external cohort phenotype.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import numpy as np
import pandas as pd


def clean_ldl(val) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    s = re.sub(r"[Mm][Gg]/[Dd][Ll]", "", s).strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


def read_fam(fam_path: str) -> pd.DataFrame:
    df = pd.read_csv(fam_path, sep=r"\s+", header=None, dtype=str,
                     names=["FID", "IID", "father", "mother", "sex_fam", "pheno_fam"])
    df["FID"] = df["FID"].str.strip()
    df["IID"] = df["IID"].str.strip()
    return df


def read_xlsx_ldl(xlsx_path: str) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    if "LDL" not in df.columns:
        raise ValueError(f"LDL column not found in {xlsx_path}. Columns: {df.columns.tolist()}")
    df["LDL"] = df["LDL"].apply(clean_ldl)
    for c in ["AGE", "SEX"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def try_join(fam: pd.DataFrame, ldl: pd.DataFrame):
    fam_ids = set(fam["FID"].tolist()) | set(fam["IID"].tolist())

    candidates = []
    for col in ["TWB2ID", "SurveyID"]:
        if col not in ldl.columns:
            continue
        ldl_ids = set(ldl[col].dropna().astype(str).str.strip().tolist())
        overlap = len(fam_ids & ldl_ids)
        if overlap > 0:
            candidates.append((col, overlap))

    if not candidates:
        return None, 0

    best_col, best_n = max(candidates, key=lambda x: x[1])
    return best_col, best_n


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bfile_prefix", required=True,
                    help="PLINK bfile prefix for TWB2 (hg19)")
    ap.add_argument("--ldl_xlsx", required=True,
                    help="external cohort LDL xlsx")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--convert_to_pfile", action="store_true",
                    help="Run plink2 --bfile → --make-pgen")
    ap.add_argument("--plink2_bin", default="plink2")
    ap.add_argument("--exclude_dup_cmuh", action="store_true",
                    help="Exclude samples flagged DUP_CMUH=1 (duplicates with CMUH training cohort)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # --- 1) Read fam ---
    fam_path = args.bfile_prefix + ".fam"
    if not os.path.exists(fam_path):
        raise FileNotFoundError(f"FAM file not found: {fam_path}")
    fam = read_fam(fam_path)
    print(f"[FAM] {fam_path}: {len(fam)} samples", flush=True)
    print(f"[FAM] sample FIDs (first 5): {fam['FID'].head().tolist()}", flush=True)
    print(f"[FAM] sample IIDs (first 5): {fam['IID'].head().tolist()}", flush=True)

    # --- 2) Read LDL xlsx ---
    print(f"[XLSX] reading {args.ldl_xlsx}", flush=True)
    ldl = read_xlsx_ldl(args.ldl_xlsx)
    print(f"[XLSX] {len(ldl)} rows, columns: {ldl.columns.tolist()}", flush=True)
    print(f"[XLSX] LDL range: {ldl['LDL'].min():.1f} - {ldl['LDL'].max():.1f}, "
          f"missing={ldl['LDL'].isna().sum()}", flush=True)

    # --- 3) Exclude CMUH duplicates ---
    if args.exclude_dup_cmuh and "DUP_CMUH" in ldl.columns:
        n_before = len(ldl)
        ldl["DUP_CMUH"] = pd.to_numeric(ldl["DUP_CMUH"], errors="coerce").fillna(0).astype(int)
        n_dup = int((ldl["DUP_CMUH"] == 1).sum())
        ldl = ldl[ldl["DUP_CMUH"] == 0].copy()
        print(f"[DUP] excluded {n_dup} CMUH duplicates, {len(ldl)} remain", flush=True)

    # --- 4) Auto-join fam ↔ xlsx ---
    join_col, join_n = try_join(fam, ldl)
    if join_col is None:
        print("[ERROR] no ID overlap found between fam FID/IID and xlsx TWB2ID/SurveyID!", flush=True)
        print("  fam FID (first 5):", fam["FID"].head().tolist(), flush=True)
        print("  fam IID (first 5):", fam["IID"].head().tolist(), flush=True)
        for col in ["TWB2ID", "SurveyID"]:
            if col in ldl.columns:
                print(f"  xlsx {col} (first 5): {ldl[col].head().tolist()}", flush=True)
        sys.exit(1)

    print(f"[JOIN] best match: xlsx.{join_col} ↔ fam, overlap={join_n}", flush=True)

    fid_overlap = len(set(fam["FID"]) & set(ldl[join_col].astype(str).str.strip()))
    iid_overlap = len(set(fam["IID"]) & set(ldl[join_col].astype(str).str.strip()))
    fam_key = "FID" if fid_overlap >= iid_overlap else "IID"
    print(f"[JOIN] using fam.{fam_key} = xlsx.{join_col} "
          f"(FID overlap={fid_overlap}, IID overlap={iid_overlap})", flush=True)

    ldl["_join_key"] = ldl[join_col].astype(str).str.strip()
    fam["_join_key"] = fam[fam_key].astype(str).str.strip()

    merged = fam[["FID", "IID", "_join_key"]].merge(
        ldl, on="_join_key", how="inner"
    ).drop(columns=["_join_key"])
    print(f"[JOIN] merged: {len(merged)} samples with LDL", flush=True)

    # --- 5) Rename + recode covariates to the model's coding ---
    # Model: 1 = male, 0 = female. Source: SEX 1 = male, 2 = female.
    SEX_MALE_CODE = 1.0
    SEX_FEMALE_CODE = 0.0
    if "AGE" in merged.columns:
        merged = merged.rename(columns={"AGE": "Age"})
    if "SEX" in merged.columns:
        merged = merged.rename(columns={"SEX": "Sex"})
        sex_num = pd.to_numeric(merged["Sex"], errors="coerce")
        merged["Sex"] = sex_num.map({1.0: SEX_MALE_CODE, 2.0: SEX_FEMALE_CODE})
        n_unmapped = int(sex_num.notna().sum() - merged["Sex"].notna().sum())
        print(f"[SEX] recoded TWB2 1/2 -> CMUH {SEX_MALE_CODE}/{SEX_FEMALE_CODE} "
              f"(Male/Female); unmapped set to NaN: {n_unmapped}", flush=True)

    # --- 6) Output phenotype TSV ---
    out_cols = ["FID", "IID", "LDL"]
    for c in ["Age", "Sex", "BMI", "Smoking", "Drinking"]:
        if c in merged.columns:
            out_cols.append(c)
        else:
            merged[c] = np.nan
            out_cols.append(c)

    out = merged[out_cols].copy()
    pheno_path = os.path.join(args.out_dir, "TWB2_LDL_phenotype.tsv")
    out.to_csv(pheno_path, sep="\t", index=False)
    print(f"[OK] wrote {pheno_path} ({len(out)} samples)", flush=True)

    # --- 7) Summary stats ---
    n_total = len(out)
    n_ldl_valid = int(out["LDL"].notna().sum())
    n_low = int((out["LDL"] < 100).sum())
    n_mid = int(((out["LDL"] >= 100) & (out["LDL"] < 190)).sum())
    n_high190 = int((out["LDL"] >= 190).sum())
    n_high160 = int((out["LDL"] >= 160).sum())
    print(f"[SUMMARY] total={n_total} ldl_valid={n_ldl_valid}", flush=True)
    print(f"[SUMMARY] LDL<100: {n_low}  100<=LDL<190: {n_mid}  LDL>=190: {n_high190}", flush=True)
    print(f"[SUMMARY] LDL>=160: {n_high160} (for 100v160 task)", flush=True)
    print(f"[SUMMARY] 100v190 usable (extreme only): {n_low + n_high190}", flush=True)
    print(f"[SUMMARY] 100v160 usable (extreme only): {n_low + n_high160}", flush=True)
    if "Age" in out.columns:
        print(f"[SUMMARY] Age: mean={out['Age'].mean():.1f} std={out['Age'].std():.1f} "
              f"missing={out['Age'].isna().sum()}", flush=True)
    if "Sex" in out.columns:
        print(f"[SUMMARY] Sex (CMUH coding): {out['Sex'].value_counts().to_dict()} "
              f"({SEX_MALE_CODE}=Male, {SEX_FEMALE_CODE}=Female)", flush=True)

    # --- 8) Convert bfile → pfile ---
    if args.convert_to_pfile:
        pfile_out = os.path.join(args.out_dir, "twb2_pfile")
        cmd = [
            args.plink2_bin,
            "--bfile", args.bfile_prefix,
            "--make-pgen", "--sort-vars",
            "--out", pfile_out,
        ]
        print(f"[PLINK2] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        print(f"[OK] pfile written to {pfile_out}.pgen/.pvar/.psam", flush=True)


if __name__ == "__main__":
    run()
