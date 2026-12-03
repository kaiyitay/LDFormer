r"""Merge overlapping loci.
"""

from __future__ import annotations

import argparse
import pandas as pd
from .utils import metric_row, mkdir, read_table, write_tsv


def build_parser():
    parser = argparse.ArgumentParser(description="Merge overlapping preliminary lead loci.")
    parser.add_argument("--lead_loci", required=True)
    parser.add_argument("--variant_to_lead_locus", required=True)
    parser.add_argument("--out_dir", required=True)
    return parser


def run():
    args = build_parser().parse_args()
    out_dir = mkdir(args.out_dir)
    loci = read_table(args.lead_loci, dtype=str)
    vmap = read_table(args.variant_to_lead_locus, dtype=str)
    loci["locus_start"] = loci["locus_start"].astype(int)
    loci["locus_end"] = loci["locus_end"].astype(int)

    merged_rows = []
    lead_to_merged = []
    merged_id_counter = 0

    for chrom, sub in loci.sort_values(["chrom", "locus_start", "locus_end", "lead_id"]).groupby("chrom", sort=False):
        current = None
        for row in sub.itertuples(index=False):
            if current is None or int(row.locus_start) > current["end"]:
                if current is not None:
                    merged_rows.append(current)
                current = {
                    "merged_locus_id": "merged_locus_%06d" % merged_id_counter,
                    "chrom": chrom,
                    "start": int(row.locus_start),
                    "end": int(row.locus_end),
                    "lead_ids": [row.lead_id],
                }
                merged_id_counter += 1
            else:
                current["end"] = max(current["end"], int(row.locus_end))
                current["lead_ids"].append(row.lead_id)
            lead_to_merged.append({"lead_id": row.lead_id, "merged_locus_id": current["merged_locus_id"]})
        if current is not None:
            merged_rows.append(current)

    merged = pd.DataFrame(merged_rows)
    merged["n_leads"] = merged["lead_ids"].map(len)
    merged["lead_ids"] = merged["lead_ids"].map(lambda x: ",".join(sorted(set(x))))
    merged["merged_locus_start"] = merged["start"]
    merged["merged_locus_end"] = merged["end"]
    merged["merged_locus_bp"] = merged["end"] - merged["start"] + 1
    lead_to_merged_df = pd.DataFrame(lead_to_merged).drop_duplicates()
    variant_to_merged = (
        vmap.merge(lead_to_merged_df, on="lead_id", how="left")
        .dropna(subset=["merged_locus_id"])
        .copy()
    )
    variant_to_merged["pos"] = variant_to_merged["pos"].astype(int)
    variant_to_merged = variant_to_merged.sort_values(["merged_locus_id", "var_idx", "lead_id"]).drop_duplicates(
        subset=["merged_locus_id", "var_idx"], keep="first"
    )
    merged_variant_counts = variant_to_merged.groupby("merged_locus_id")["var_idx"].nunique().rename("n_variants")
    merged = merged.merge(merged_variant_counts, on="merged_locus_id", how="left").fillna({"n_variants": 0})

    qc = pd.DataFrame(
        [
            metric_row("merged_loci", "input_lead_loci", len(loci)),
            metric_row("merged_loci", "merged_loci", len(merged)),
            metric_row("merged_loci", "mean_leads_per_merged_locus", round(float(merged["n_leads"].mean()) if len(merged) else 0.0, 4)),
            metric_row("merged_loci", "mean_variants_per_merged_locus", round(float(merged["n_variants"].mean()) if len(merged) else 0.0, 4)),
        ]
    )

    write_tsv(merged[["merged_locus_id", "chrom", "merged_locus_start", "merged_locus_end", "merged_locus_bp", "n_leads", "n_variants", "lead_ids"]], out_dir / "merged_loci.tsv")
    write_tsv(lead_to_merged_df, out_dir / "lead_to_merged_locus.tsv")
    write_tsv(variant_to_merged, out_dir / "variant_to_merged_locus.tsv")
    write_tsv(qc, out_dir / "merged_locus_qc.tsv")


if __name__ == "__main__":
    run()
