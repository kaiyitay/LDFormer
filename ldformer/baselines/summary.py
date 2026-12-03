r"""Collate baseline result rows.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List
import pandas as pd


def load_rows(root: str) -> List[Dict]:
    rows: List[Dict] = []
    paths = sorted(glob.glob(os.path.join(root, "*", "metrics_summary.json")))
    for p in paths:
        try:
            with open(p, "r") as f:
                d = json.load(f)
            d["run_dir"] = os.path.basename(os.path.dirname(p))
            d["run_name"] = d["run_dir"]
            d["metrics_path"] = p
            rows.append(d)
        except Exception as e:
            print(f"[WARN] failed to parse {p}: {e}")
    return rows


def run() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline_root", required=True, help="Folder with per-run baseline output dirs")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_rows(args.baseline_root)
    if len(rows) == 0:
        raise ValueError(f"No metrics_summary.json found under: {args.baseline_root}")

    df = pd.DataFrame(rows)
    if "target_mode" not in df.columns:
        # backward compatibility
        df["target_mode"] = "binary"

    # Persist full table (run_name first for easier visual comparison)
    first_cols = ["run_name", "run_dir", "metrics_path"]
    existing_first = [c for c in first_cols if c in df.columns]
    remaining = [c for c in df.columns if c not in existing_first]
    df = df[existing_first + remaining]

    # Persist full table
    out_all = os.path.join(args.out_dir, "baseline_all_metrics.tsv")
    df.to_csv(out_all, sep="\t", index=False)

    # Binary ranking by AUROC then AUPRC
    b = df[df["target_mode"] == "binary"].copy()
    out_bin = os.path.join(args.out_dir, "baseline_binary_ranked.tsv")
    if len(b):
        for c in ["auroc", "auprc", "f1", "accuracy", "precision", "recall", "best_thr", "best_f1"]:
            if c not in b.columns:
                b[c] = pd.NA
        b = b.sort_values(["auroc", "auprc"], ascending=[False, False])
        b = b[[c for c in existing_first if c in b.columns] + [c for c in b.columns if c not in existing_first]]
        b.to_csv(out_bin, sep="\t", index=False)
    else:
        pd.DataFrame().to_csv(out_bin, sep="\t", index=False)

    # Multiclass ranking by macro AUROC then macro F1
    mdf = df[df["target_mode"].isin(["multiclass_3bin", "multiclass_5bin"])].copy()
    out_multi = os.path.join(args.out_dir, "baseline_multiclass_ranked.tsv")
    if len(mdf):
        for c in ["auroc_ovr_macro", "auprc_ovr_macro", "f1_macro", "f1_weighted", "accuracy", "precision_macro", "recall_macro"]:
            if c not in mdf.columns:
                mdf[c] = pd.NA
        mdf = mdf.sort_values(["auroc_ovr_macro", "f1_macro"], ascending=[False, False])
        mdf = mdf[[c for c in existing_first if c in mdf.columns] + [c for c in mdf.columns if c not in existing_first]]
        mdf.to_csv(out_multi, sep="\t", index=False)
    else:
        pd.DataFrame().to_csv(out_multi, sep="\t", index=False)

    # Continuous ranking by R2 then Spearman
    cdf = df[df["target_mode"] == "continuous"].copy()
    out_cont = os.path.join(args.out_dir, "baseline_continuous_ranked.tsv")
    if len(cdf):
        for c in ["r2", "spearman", "pearson", "mae", "rmse"]:
            if c not in cdf.columns:
                cdf[c] = pd.NA
        cdf = cdf.sort_values(["r2", "spearman"], ascending=[False, False])
        cdf = cdf[[c for c in existing_first if c in cdf.columns] + [c for c in cdf.columns if c not in existing_first]]
        cdf.to_csv(out_cont, sep="\t", index=False)
    else:
        pd.DataFrame().to_csv(out_cont, sep="\t", index=False)

    lines: List[str] = []
    lines.append("=== Baseline Summary ===")
    lines.append(f"n_total_runs: {len(df)}")
    lines.append(f"n_binary_runs: {len(b)}")
    lines.append(f"n_multiclass_runs: {len(mdf)}")
    lines.append(f"n_continuous_runs: {len(cdf)}")
    lines.append("")

    if len(b):
        top_b = b.iloc[0]
        lines.append("[Top Binary]")
        lines.append(f"run_dir: {top_b.get('run_dir')}")
        lines.append(f"feature_set: {top_b.get('feature_set')}")
        lines.append(f"model: {top_b.get('model')}")
        lines.append(f"auroc: {top_b.get('auroc')}")
        lines.append(f"auprc: {top_b.get('auprc')}")
        lines.append(f"f1: {top_b.get('f1')}")
        lines.append("")

    if len(mdf):
        top_m = mdf.iloc[0]
        lines.append("[Top Multiclass]")
        lines.append(f"run_name: {top_m.get('run_name')}")
        lines.append(f"target_mode: {top_m.get('target_mode')}")
        lines.append(f"feature_set: {top_m.get('feature_set')}")
        lines.append(f"model: {top_m.get('model')}")
        lines.append(f"auroc_ovr_macro: {top_m.get('auroc_ovr_macro')}")
        lines.append(f"f1_macro: {top_m.get('f1_macro')}")
        lines.append(f"f1_weighted: {top_m.get('f1_weighted')}")
        lines.append("")

    if len(cdf):
        top_c = cdf.iloc[0]
        lines.append("[Top Continuous]")
        lines.append(f"run_dir: {top_c.get('run_dir')}")
        lines.append(f"feature_set: {top_c.get('feature_set')}")
        lines.append(f"model: {top_c.get('model')}")
        lines.append(f"r2: {top_c.get('r2')}")
        lines.append(f"spearman: {top_c.get('spearman')}")
        lines.append(f"rmse: {top_c.get('rmse')}")
        lines.append("")

    out_txt = os.path.join(args.out_dir, "baseline_summary.txt")
    with open(out_txt, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("[DONE] baseline summary written")
    print(f"[DONE] {out_all}")
    print(f"[DONE] {out_bin}")
    print(f"[DONE] {out_multi}")
    print(f"[DONE] {out_cont}")
    print(f"[DONE] {out_txt}")


if __name__ == "__main__":
    run()
