r"""Per-variant annotation table.
"""

from __future__ import annotations

import argparse
import pandas as pd
from .utils import (
    clean_str,
    consequence_flags,
    metric_row,
    mkdir,
    parse_delimited_set,
    parse_vep_location,
    read_bim,
    read_pvar,
    read_table,
    write_tsv,
)


def build_parser():
    parser = argparse.ArgumentParser(description="Create annotated variant table.")
    parser.add_argument("--pvar", help="Cohort .pvar")
    parser.add_argument("--bim", help="Cohort .bim")
    parser.add_argument("--vep", required=True)
    parser.add_argument("--variant_to_merged_locus", required=True)
    parser.add_argument("--out_dir", required=True)
    return parser


def load_vep(path: str) -> pd.DataFrame:
    with (open(path, "rt") if not path.endswith(".gz") else __import__("gzip").open(path, "rt")) as handle:
        header = None
        rows = []
        for line in handle:
            if line.startswith("##"):
                continue
            if line.startswith("#"):
                header = line.lstrip("#").rstrip("\n").split("\t")
                break
        if header is None:
            raise ValueError("Could not find VEP header.")
        df = pd.read_csv(handle, sep="\t", names=header, dtype=str)
    return df.fillna("")


def run():
    args = build_parser().parse_args()
    if not args.pvar and not args.bim:
        raise ValueError("Provide either --pvar or --bim.")
    out_dir = mkdir(args.out_dir)
    pvar = read_pvar(args.pvar) if args.pvar else read_bim(args.bim)
    locus_map = read_table(args.variant_to_merged_locus, dtype=str)
    vep = load_vep(args.vep)

    vep["Uploaded_variation"] = vep.get("Uploaded_variation", "").map(clean_str)
    vep["Location"] = vep.get("Location", "").map(clean_str)
    vep["Allele"] = vep.get("Allele", "").map(clean_str)
    if "Location" in vep.columns:
        loc = vep["Location"].map(parse_vep_location)
        vep["vep_chrom"] = [c for c, _ in loc]
        vep["vep_pos"] = [p for _, p in loc]
    else:
        vep["vep_chrom"] = ""
        vep["vep_pos"] = -1
    vep["join_uploaded_variation"] = vep["Uploaded_variation"]
    vep["join_loc_allele"] = vep["vep_chrom"].astype(str) + ":" + vep["vep_pos"].astype(str) + "|" + vep["Allele"].astype(str)
    pvar["join_uploaded_variation"] = pvar["rsid"]
    pvar["join_loc_allele"] = pvar["chrom"].astype(str) + ":" + pvar["pos"].astype(str) + "|" + pvar["alt"].astype(str)

    vep_first = vep.groupby("join_uploaded_variation", sort=False).head(1)
    annotated = pvar.merge(vep_first, on="join_uploaded_variation", how="left", suffixes=("", "_vep"))
    fallback = vep.groupby("join_loc_allele", sort=False).head(1).set_index("join_loc_allele")
    missing = annotated["Uploaded_variation"].fillna("").astype(str) == ""
    fill_idx = annotated.loc[missing, "join_loc_allele"].map(lambda x: x in fallback.index)
    if fill_idx.any():
        matched_rows = annotated.loc[missing].copy()
        matched_rows = matched_rows[matched_rows["join_loc_allele"].isin(fallback.index)]
        fb = fallback.loc[matched_rows["join_loc_allele"]].reset_index(drop=True)
        for col in vep.columns:
            if col in annotated.columns:
                annotated.loc[matched_rows.index, col] = fb[col].values

    locus_map = locus_map[["merged_locus_id", "lead_id", "var_idx"]].copy()
    locus_map["var_idx"] = locus_map["var_idx"].astype(int)
    annotated = annotated.merge(
        locus_map.groupby("var_idx").agg(
            merged_locus_id=("merged_locus_id", lambda s: ",".join(sorted(set(map(str, s))))),
            lead_id=("lead_id", lambda s: ",".join(sorted(set(map(str, s))))),
        ),
        on="var_idx",
        how="left",
    )

    for col in ["Consequence", "SYMBOL", "Gene", "NEAREST", "IMPACT"]:
        if col not in annotated.columns:
            annotated[col] = ""
        annotated[col] = annotated[col].map(clean_str)
    if "DISTANCE" not in annotated.columns:
        annotated["DISTANCE"] = ""
    annotated["DISTANCE"] = annotated["DISTANCE"].map(clean_str)
    if "plink_id" not in annotated.columns:
        if "ID" in annotated.columns:
            annotated["plink_id"] = annotated["ID"].astype(str)
        elif "rsid" in annotated.columns:
            annotated["plink_id"] = annotated["rsid"].astype(str)
        else:
            annotated["plink_id"] = annotated["variant_id"].astype(str)

    flags = annotated["Consequence"].map(consequence_flags).apply(pd.Series)
    annotated = pd.concat([annotated, flags], axis=1)
    annotated["gene_symbols_vep"] = annotated["SYMBOL"].map(lambda x: ",".join(parse_delimited_set(x)))
    annotated["nearest_gene_vep"] = annotated["NEAREST"].map(clean_str)
    annotated["nearest_gene_distance_bp_vep"] = pd.to_numeric(annotated["DISTANCE"], errors="coerce")
    annotated["has_vep_annotation"] = (annotated["Consequence"] != "").astype(int)
    annotated["in_merged_locus"] = annotated["merged_locus_id"].fillna("").astype(str).ne("").astype(int)

    keep_cols = [
        "var_idx", "variant_id", "plink_id", "rsid", "chrom", "pos", "ref", "alt",
        "merged_locus_id", "lead_id", "Consequence", "IMPACT", "gene_symbols_vep", "nearest_gene_vep", "nearest_gene_distance_bp_vep",
        "is_coding", "is_lof", "is_missense", "is_splice", "is_regulatory", "has_vep_annotation", "in_merged_locus",
    ]
    am_cols = sorted([c for c in annotated.columns if c.startswith("am_")])
    extra_cols = [c for c in ["Gene", "Feature", "BIOTYPE", "Existing_variation", "gnomAD_AF"] if c in annotated.columns]
    extra_cols += am_cols
    out = annotated[keep_cols + extra_cols].copy()

    qc = pd.DataFrame(
        [
            metric_row("variant_annotation", "variants_total", len(out)),
            metric_row("variant_annotation", "variants_in_merged_loci", int(out["in_merged_locus"].sum())),
            metric_row("variant_annotation", "variants_with_vep", int(out["has_vep_annotation"].sum())),
            metric_row("variant_annotation", "coding_variants", int(out["is_coding"].sum())),
            metric_row("variant_annotation", "lof_variants", int(out["is_lof"].sum())),
        ]
    )

    write_tsv(out, out_dir / "variants_annotated.tsv")
    write_tsv(qc, out_dir / "variant_annotation_qc.tsv")


if __name__ == "__main__":
    run()
