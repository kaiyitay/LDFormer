r"""GWAS Catalog lead SNPs, de-duplicated.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .utils import clean_str, metric_row, mkdir, normalize_chrom, parse_numeric, read_table, write_tsv


def build_parser():
    parser = argparse.ArgumentParser(description="Clean and deduplicate GWAS Catalog lead SNPs.")
    parser.add_argument("--gwas_catalog", required=True, help="Raw GWAS Catalog TSV or CSV.")
    parser.add_argument("--out_dir", required=True, help="Output directory.")
    parser.add_argument("--rsid_col", default="SNPS")
    parser.add_argument("--chrom_col", default="CHR_ID")
    parser.add_argument("--pos_col", default="CHR_POS")
    parser.add_argument("--trait_col", default="DISEASE/TRAIT")
    parser.add_argument("--pvalue_col", default="P-VALUE")
    parser.add_argument("--study_col", default="STUDY ACCESSION")
    parser.add_argument("--dedup_strategy", choices=["lowest_pvalue", "first"], default="lowest_pvalue")
    return parser


def normalize_rsid(value: str) -> str:
    raw = clean_str(value)
    if not raw:
        return ""
    tokens = [tok.strip() for tok in raw.replace(";", ",").split(",") if tok.strip()]
    rs_tokens = [tok for tok in tokens if tok.lower().startswith("rs")]
    if rs_tokens:
        return rs_tokens[0]
    return raw


def run():
    args = build_parser().parse_args()
    out_dir = mkdir(args.out_dir)
    raw = read_table(args.gwas_catalog, dtype=str)

    required_any = [args.rsid_col, args.chrom_col, args.pos_col]
    present = [col for col in required_any if col in raw.columns]
    if not present:
        raise ValueError("Input must contain at least one of %s" % required_any)

    df = raw.copy()
    df["lead_rsid"] = df[args.rsid_col].map(normalize_rsid) if args.rsid_col in df.columns else ""
    df["chrom"] = df[args.chrom_col].map(normalize_chrom) if args.chrom_col in df.columns else ""
    df["pos"] = df[args.pos_col].map(lambda x: int(parse_numeric(x, np.nan)) if clean_str(x) else -1) if args.pos_col in df.columns else -1
    df["trait"] = df[args.trait_col].map(clean_str) if args.trait_col in df.columns else ""
    df["study_accession"] = df[args.study_col].map(clean_str) if args.study_col in df.columns else ""
    df["pvalue"] = df[args.pvalue_col].map(parse_numeric) if args.pvalue_col in df.columns else np.nan
    df["has_rsid"] = (df["lead_rsid"] != "").astype(int)
    df["has_position"] = ((df["chrom"] != "") & (df["pos"] > 0)).astype(int)
    df["lead_key"] = np.where(
        df["has_rsid"] == 1,
        df["lead_rsid"],
        np.where(df["has_position"] == 1, df["chrom"].astype(str) + ":" + df["pos"].astype(str), ""),
    )
    df = df[df["lead_key"] != ""].copy()
    df = df.reset_index(drop=True)
    df["lead_id"] = ["lead_%06d" % i for i in range(len(df))]

    qc_rows = [
        metric_row("prepare_gwas", "input_rows", len(raw)),
        metric_row("prepare_gwas", "rows_with_usable_identifier", len(df)),
        metric_row("prepare_gwas", "rows_with_rsid", int(df["has_rsid"].sum())),
        metric_row("prepare_gwas", "rows_with_position", int(df["has_position"].sum())),
    ]

    cleaned = df[
        ["lead_id", "lead_key", "lead_rsid", "chrom", "pos", "trait", "study_accession", "pvalue", "has_rsid", "has_position"]
    ].copy()
    write_tsv(cleaned, out_dir / "lead_snps_raw_cleaned.tsv")

    if args.dedup_strategy == "lowest_pvalue":
        cleaned = cleaned.sort_values(["lead_key", "pvalue", "lead_id"], na_position="last").reset_index(drop=True)
    dedup = cleaned.drop_duplicates(subset=["lead_key"], keep="first").copy().reset_index(drop=True)
    dedup["lead_id"] = ["lead_%06d" % i for i in range(len(dedup))]
    qc_rows.append(metric_row("prepare_gwas", "deduplicated_rows", len(dedup)))

    qc = pd.DataFrame(qc_rows)
    write_tsv(dedup, out_dir / "lead_snps_dedup.tsv")
    write_tsv(qc, out_dir / "lead_snp_qc.tsv")


if __name__ == "__main__":
    run()
