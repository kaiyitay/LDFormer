r"""Expand each lead into a preliminary locus.
"""

from __future__ import annotations

import argparse
import pandas as pd
from .utils import metric_row, mkdir, read_table, write_tsv


def build_parser():
    parser = argparse.ArgumentParser(description="Define preliminary lead loci from lead LD.")
    parser.add_argument("--lead_snps_in_cohort", required=True)
    parser.add_argument("--lead_variant_ld", required=True)
    parser.add_argument("--out_dir", required=True)
    return parser


def run():
    args = build_parser().parse_args()
    out_dir = mkdir(args.out_dir)
    leads = read_table(args.lead_snps_in_cohort, dtype=str)
    ld = read_table(args.lead_variant_ld, dtype=str)

    lead_members = []
    for row in leads.itertuples(index=False):
        lead_members.append(
            {
                "lead_id": row.lead_id,
                "lead_rsid": row.lead_rsid,
                "lead_var_idx": int(row.var_idx),
                "var_idx": int(row.var_idx),
                "variant_id": row.variant_id,
                "plink_id": getattr(row, "plink_id", row.variant_id),
                "chrom": row.chrom,
                "pos": int(row.pos),
                "membership_source": "lead_self",
                "lead_to_variant_r2": 1.0,
            }
        )

    if len(ld):
        temp = ld.copy()
        temp["membership_source"] = "lead_ld"
        temp["lead_to_variant_r2"] = pd.to_numeric(temp["r2"], errors="coerce").fillna(0.0)
        temp = temp.rename(columns={"lead_var_idx": "lead_var_idx"})
        if "plink_id" not in temp.columns:
            temp["plink_id"] = temp["variant_id"].astype(str)
        lead_members.extend(
            temp[["lead_id", "lead_rsid", "lead_var_idx", "var_idx", "variant_id", "plink_id", "chrom", "pos", "membership_source", "lead_to_variant_r2"]].to_dict("records")
        )

    membership = pd.DataFrame(lead_members).drop_duplicates(subset=["lead_id", "var_idx"], keep="first").copy()
    membership["lead_var_idx"] = pd.to_numeric(membership["lead_var_idx"], errors="coerce").astype("Int64")
    membership["var_idx"] = pd.to_numeric(membership["var_idx"], errors="coerce").astype("Int64")
    membership["pos"] = pd.to_numeric(membership["pos"], errors="coerce")
    membership["chrom"] = membership["chrom"].astype(str)
    membership = membership.dropna(subset=["lead_id", "var_idx", "pos"]).copy()
    membership["lead_var_idx"] = membership["lead_var_idx"].astype(int)
    membership["var_idx"] = membership["var_idx"].astype(int)
    membership["pos"] = membership["pos"].astype(int)

    loci = (
        membership.groupby("lead_id", sort=False)
        .agg(
            lead_rsid=("lead_rsid", "first"),
            lead_var_idx=("lead_var_idx", "first"),
            chrom=("chrom", "first"),
            locus_start=("pos", "min"),
            locus_end=("pos", "max"),
            n_variants=("var_idx", "nunique"),
        )
        .reset_index()
    )
    loci["locus_bp"] = loci["locus_end"] - loci["locus_start"] + 1
    membership = membership.merge(loci[["lead_id", "chrom", "locus_start", "locus_end"]], on="lead_id", how="left")

    qc = pd.DataFrame(
        [
            metric_row("lead_loci", "n_lead_loci", len(loci)),
            metric_row("lead_loci", "membership_rows", len(membership)),
            metric_row("lead_loci", "mean_variants_per_locus", round(float(loci["n_variants"].mean()) if len(loci) else 0.0, 4)),
            metric_row("lead_loci", "max_locus_bp", int(loci["locus_bp"].max()) if len(loci) else 0),
        ]
    )

    write_tsv(loci, out_dir / "lead_loci.tsv")
    write_tsv(membership, out_dir / "variant_to_lead_locus.tsv")
    write_tsv(qc, out_dir / "lead_locus_membership_qc.tsv")


if __name__ == "__main__":
    run()
