r"""Lead-centred candidate windows.
"""

from __future__ import annotations

import argparse
import pandas as pd
from .utils import metric_row, mkdir, read_bim, read_pvar, read_table, write_tsv


def build_parser():
    parser = argparse.ArgumentParser(description="Extract lead-centered candidate variants.")
    parser.add_argument("--lead_snps_in_cohort", required=True)
    parser.add_argument("--pvar", help="Cohort .pvar")
    parser.add_argument("--bim", help="Cohort .bim")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--window_bp", type=int, default=1000000, help="Symmetric search window around each lead SNP.")
    return parser


def run():
    args = build_parser().parse_args()
    if not args.pvar and not args.bim:
        raise ValueError("Provide either --pvar or --bim.")
    out_dir = mkdir(args.out_dir)
    leads = read_table(args.lead_snps_in_cohort, dtype=str)
    pvar = read_pvar(args.pvar) if args.pvar else read_bim(args.bim)
    if "plink_id" not in pvar.columns:
        if "ID" in pvar.columns:
            pvar["plink_id"] = pvar["ID"].astype(str)
        elif "rsid" in pvar.columns:
            pvar["plink_id"] = pvar["rsid"].astype(str)
        else:
            pvar["plink_id"] = pvar["variant_id"].astype(str)

    windows = []
    candidate_frames = []
    for row in leads.itertuples(index=False):
        start = max(1, int(row.pos) - args.window_bp)
        end = int(row.pos) + args.window_bp
        windows.append(
            {
                "lead_id": row.lead_id,
                "lead_rsid": row.lead_rsid,
                "chrom": row.chrom,
                "lead_pos": int(row.pos),
                "window_start": int(start),
                "window_end": int(end),
                "window_bp": int(args.window_bp),
            }
        )
        sub = pvar[(pvar["chrom"] == row.chrom) & (pvar["pos"] >= start) & (pvar["pos"] <= end)].copy()
        if len(sub) == 0:
            continue
        sub["lead_id"] = row.lead_id
        sub["lead_rsid"] = row.lead_rsid
        sub["lead_var_idx"] = int(row.var_idx)
        sub["lead_variant_id"] = row.variant_id
        candidate_frames.append(sub[["lead_id", "lead_rsid", "lead_var_idx", "lead_variant_id", "var_idx", "variant_id", "plink_id", "rsid", "chrom", "pos", "ref", "alt"]])

    candidates = pd.concat(candidate_frames, axis=0, ignore_index=True) if candidate_frames else pd.DataFrame(
        columns=["lead_id", "lead_rsid", "lead_var_idx", "lead_variant_id", "var_idx", "variant_id", "plink_id", "rsid", "chrom", "pos", "ref", "alt"]
    )
    candidates["is_lead_variant"] = (candidates["var_idx"].astype(int) == candidates["lead_var_idx"].astype(int)).astype(int) if len(candidates) else []
    windows_df = pd.DataFrame(windows)
    qc = pd.DataFrame(
        [
            metric_row("candidate_universe", "input_leads", len(leads)),
            metric_row("candidate_universe", "windows_defined", len(windows_df)),
            metric_row("candidate_universe", "candidate_rows", len(candidates)),
            metric_row("candidate_universe", "unique_candidate_variants", candidates["var_idx"].nunique() if len(candidates) else 0),
            metric_row("candidate_universe", "mean_candidates_per_lead", round(float(len(candidates) / max(len(leads), 1)), 4)),
        ]
    )

    write_tsv(candidates, out_dir / "lead_variant_candidates.tsv")
    write_tsv(windows_df, out_dir / "lead_candidate_windows.tsv")
    write_tsv(qc, out_dir / "candidate_universe_qc.tsv")


if __name__ == "__main__":
    run()
