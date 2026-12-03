r"""Match leads to the cohort's own variants.
"""

from __future__ import annotations

import argparse
import pandas as pd
from .utils import clean_str, metric_row, mkdir, read_bim, read_pvar, read_table, write_tsv


def build_parser():
    parser = argparse.ArgumentParser(description="Match GWAS lead SNPs to cohort variants.")
    parser.add_argument("--lead_snps", required=True, help="lead_snps_dedup.tsv")
    parser.add_argument("--pvar", help="Cohort .pvar")
    parser.add_argument("--bim", help="Cohort .bim, used if pvar is not supplied")
    parser.add_argument("--out_dir", required=True)
    return parser


def run():
    args = build_parser().parse_args()
    if not args.pvar and not args.bim:
        raise ValueError("Provide either --pvar or --bim.")

    out_dir = mkdir(args.out_dir)
    leads = read_table(args.lead_snps, dtype=str)
    if args.pvar:
        cohort = read_pvar(args.pvar)
    else:
        cohort = read_bim(args.bim)

    cohort = cohort.copy()
    for col in ["chrom", "pos", "rsid", "variant_id", "var_idx", "ref", "alt"]:
        if col not in cohort.columns:
            raise ValueError("Cohort variant table missing expected column: %s" % col)
    if "plink_id" not in cohort.columns:
        if "ID" in cohort.columns:
            cohort["plink_id"] = cohort["ID"].astype(str)
        elif "rsid" in cohort.columns:
            cohort["plink_id"] = cohort["rsid"].astype(str)
        else:
            cohort["plink_id"] = cohort["variant_id"].astype(str)
    rsid_map = cohort[cohort["rsid"] != ""].groupby("rsid", sort=False).head(1).set_index("rsid", drop=False)
    coord_map = cohort.groupby(["chrom", "pos"], sort=False).head(1).set_index(["chrom", "pos"], drop=False)

    matched_rows = []
    missing_rows = []
    match_counts = {"matched_by_rsid": 0, "matched_by_position": 0, "missing": 0}

    for row in leads.itertuples(index=False):
        lead_rsid = clean_str(getattr(row, "lead_rsid", ""))
        chrom = clean_str(getattr(row, "chrom", ""))
        pos = int(getattr(row, "pos", -1))
        hit = None
        method = ""
        if lead_rsid and lead_rsid in rsid_map.index:
            hit = rsid_map.loc[lead_rsid]
            method = "matched_by_rsid"
        elif chrom and pos > 0 and (chrom, pos) in coord_map.index:
            hit = coord_map.loc[(chrom, pos)]
            method = "matched_by_position"

        base = {
            "lead_id": row.lead_id,
            "lead_rsid": lead_rsid,
            "lead_chrom": chrom,
            "lead_pos": pos,
            "lead_key": row.lead_key,
            "trait": getattr(row, "trait", ""),
            "study_accession": getattr(row, "study_accession", ""),
            "pvalue": getattr(row, "pvalue", ""),
        }
        if hit is None:
            match_counts["missing"] += 1
            missing_rows.append(base)
            continue

        hit_chrom = hit["chrom"] if "chrom" in hit.index else chrom
        hit_pos = int(hit["pos"]) if "pos" in hit.index else pos
        match_counts[method] += 1
        matched_rows.append(
            {
                **base,
                "match_method": method,
                "var_idx": int(hit["var_idx"]),
                "variant_id": hit["variant_id"],
                "plink_id": hit["plink_id"] if "plink_id" in hit.index else (hit["rsid"] if "rsid" in hit.index else hit["variant_id"]),
                "cohort_rsid": hit["rsid"],
                "chrom": hit_chrom,
                "pos": hit_pos,
                "ref": hit["ref"],
                "alt": hit["alt"],
            }
        )

    matched = pd.DataFrame(matched_rows)
    missing = pd.DataFrame(missing_rows)
    qc = pd.DataFrame(
        [
            metric_row("match_leads", "input_leads", len(leads)),
            metric_row("match_leads", "matched_leads", len(matched)),
            metric_row("match_leads", "missing_leads", len(missing)),
            metric_row("match_leads", "matched_by_rsid", match_counts["matched_by_rsid"]),
            metric_row("match_leads", "matched_by_position", match_counts["matched_by_position"]),
        ]
    )

    write_tsv(matched, out_dir / "lead_snps_in_cohort.tsv")
    write_tsv(missing, out_dir / "lead_snps_missing.tsv")
    write_tsv(qc, out_dir / "lead_snps_match_qc.tsv")


if __name__ == "__main__":
    run()
