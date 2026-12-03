r"""Connected components within each locus.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from .utils import metric_row, mkdir, read_table, write_tsv


def build_parser():
    parser = argparse.ArgumentParser(description="Define within-locus LD blocks.")
    parser.add_argument("--variants_annotated", required=True)
    parser.add_argument("--variant_to_merged_locus", required=True)
    parser.add_argument("--pairwise_ld_within_locus", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--r2", type=float, default=0.8)
    return parser


def connected_components(nodes, edges):
    seen = set()
    for node in nodes:
        if node in seen:
            continue
        comp = []
        queue = deque([node])
        seen.add(node)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in edges.get(cur, []):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        yield sorted(comp)


def run():
    args = build_parser().parse_args()
    out_dir = mkdir(args.out_dir)
    variants = read_table(args.variants_annotated, dtype=str)
    loci = read_table(args.variant_to_merged_locus, dtype=str)
    ld = read_table(args.pairwise_ld_within_locus, dtype=str)

    variants["pos"] = variants["pos"].astype(int)
    loci["var_idx"] = loci["var_idx"].astype(int)
    loci = loci[["merged_locus_id", "var_idx"]].drop_duplicates()
    variant_meta = variants[["var_idx", "variant_id", "chrom", "pos", "rsid"]].copy()
    variant_meta["var_idx"] = variant_meta["var_idx"].astype(int)
    locus_variants = loci.merge(variant_meta, on="var_idx", how="left")

    ld["r2"] = pd.to_numeric(ld["r2"], errors="coerce").fillna(0.0)
    ld = ld[ld["r2"] >= args.r2].copy()
    ld["var_idx_a"] = ld["var_idx_a"].astype(int)
    ld["var_idx_b"] = ld["var_idx_b"].astype(int)

    block_rows = []
    membership_rows = []
    block_counter = 0

    for merged_locus_id, sub in locus_variants.sort_values(["merged_locus_id", "pos", "var_idx"]).groupby("merged_locus_id", sort=False):
        nodes = sub["var_idx"].tolist()
        edges = defaultdict(set)
        sub_ld = ld[ld["merged_locus_id"] == merged_locus_id]
        for row in sub_ld.itertuples(index=False):
            edges[int(row.var_idx_a)].add(int(row.var_idx_b))
            edges[int(row.var_idx_b)].add(int(row.var_idx_a))

        for component in connected_components(nodes, edges):
            comp_meta = sub[sub["var_idx"].isin(component)].sort_values(["pos", "var_idx"]).copy()
            rep = comp_meta.iloc[0]
            block_id = "block_%06d" % block_counter
            block_counter += 1
            block_rows.append(
                {
                    "block_id": block_id,
                    "merged_locus_id": merged_locus_id,
                    "chrom": rep["chrom"],
                    "block_start": int(comp_meta["pos"].min()),
                    "block_end": int(comp_meta["pos"].max()),
                    "n_variants": int(comp_meta["var_idx"].nunique()),
                    "rep_var_idx": int(rep["var_idx"]),
                    "rep_variant_id": rep["variant_id"],
                    "rep_rsid": rep["rsid"],
                }
            )
            for idx in component:
                membership_rows.append({"merged_locus_id": merged_locus_id, "block_id": block_id, "var_idx": int(idx)})

    blocks = pd.DataFrame(block_rows)
    variant_to_block = pd.DataFrame(membership_rows).drop_duplicates()
    counts = variant_to_block.groupby("var_idx")["block_id"].nunique()
    if len(counts) and counts.max() != 1:
        raise ValueError("Each variant must map to exactly one block; found max assignments = %d" % counts.max())

    qc = pd.DataFrame(
        [
            metric_row("ld_blocks", "n_blocks", len(blocks)),
            metric_row("ld_blocks", "n_variant_to_block_rows", len(variant_to_block)),
            metric_row("ld_blocks", "mean_variants_per_block", round(float(blocks["n_variants"].mean()) if len(blocks) else 0.0, 4)),
            metric_row("ld_blocks", "singleton_blocks", int((blocks["n_variants"] == 1).sum()) if len(blocks) else 0),
        ]
    )

    write_tsv(blocks, out_dir / "blocks.tsv")
    write_tsv(variant_to_block, out_dir / "variant_to_block.tsv")
    write_tsv(qc, out_dir / "block_qc.tsv")


if __name__ == "__main__":
    run()
