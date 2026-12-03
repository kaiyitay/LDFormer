"""Run tabular baselines over thresholds, models and feature sets."""

from __future__ import annotations

import argparse
import os
import subprocess
from typing import List, Tuple


def parse_thresholds(s: str) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Bad threshold token '{tok}', expected low:high")
        a, b = tok.split(":", 1)
        low = int(float(a))
        high = int(float(b))
        if low >= high:
            raise ValueError(f"Threshold low must be < high, got {low}:{high}")
        out.append((low, high))
    if not out:
        raise ValueError("No thresholds parsed.")
    return out


def parse_csv_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def run() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python_bin", default="python3")
    ap.add_argument("--tabular_py", required=True,
                    help="Path to ldformer/baselines/tabular.py")
    ap.add_argument("--summary_py", required=True,
                    help="Path to ldformer/baselines/summary.py")
    ap.add_argument("--pfile_prefix", required=True)
    ap.add_argument("--lead_snps_in_cohort", required=True)
    ap.add_argument("--pheno_tsv_no_cov", required=True)
    ap.add_argument("--pheno_tsv_with_cov", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--summary_out", required=True)
    ap.add_argument("--pheno_col", default="LDL")
    ap.add_argument("--thresholds", default="100:160,110:160,100:190,110:190")
    ap.add_argument("--models", default="logreg,rf")
    ap.add_argument("--feature_sets", default="lead_snp,covariate,lead_plus_covariate")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--rf_trees", type=int, default=600)
    ap.add_argument("--run_continuous", action="store_true", help="Also run continuous ridge baselines.")
    ap.add_argument("--run_multiclass", action="store_true", help="Also run multiclass baselines.")
    ap.add_argument("--multiclass_modes", default="multiclass_3bin,multiclass_5bin")
    ap.add_argument("--multiclass_3bin_edges", default="110,160")
    ap.add_argument("--multiclass_5bin_edges", default="100,130,160,190")
    ap.add_argument("--run_permutation", action="store_true", help="Also run binary permutation sanity check.")
    ap.add_argument("--permute_seed", type=int, default=20260414)
    ap.add_argument("--force", action="store_true", help="Rerun even if metrics_summary.json exists")
    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    os.makedirs(args.summary_out, exist_ok=True)

    thresholds = parse_thresholds(args.thresholds)
    models = parse_csv_list(args.models)
    feature_sets = parse_csv_list(args.feature_sets)
    seeds = [int(x) for x in parse_csv_list(args.seeds)]
    multiclass_modes = parse_csv_list(args.multiclass_modes)

    n_total = 0
    n_skip = 0
    n_run = 0

    print("[INFO] baseline full stack config")
    print(f"[INFO] thresholds={thresholds}")
    print(f"[INFO] models={models}")
    print(f"[INFO] feature_sets={feature_sets}")
    print(f"[INFO] seeds={seeds}")
    if args.run_multiclass:
        print(f"[INFO] multiclass_modes={multiclass_modes}")

    for low, high in thresholds:
        for feat in feature_sets:
            for model in models:
                for seed in seeds:
                    n_total += 1
                    out_dir = os.path.join(
                        args.out_root,
                        f"bsl_bin_{low}v{high}_feat-{feat}_model-{model}_seed{seed}",
                    )
                    metrics_fp = os.path.join(out_dir, "metrics_summary.json")
                    if (not args.force) and os.path.exists(metrics_fp):
                        n_skip += 1
                        print(f"[SKIP] exists: {metrics_fp}")
                        continue

                    pheno = args.pheno_tsv_with_cov if feat in ("covariate", "lead_plus_covariate") else args.pheno_tsv_no_cov

                    cmd = [
                        args.python_bin,
                        args.tabular_py,
                        "--pfile_prefix",
                        args.pfile_prefix,
                        "--lead_snps_in_cohort",
                        args.lead_snps_in_cohort,
                        "--pheno_tsv",
                        pheno,
                        "--pheno_col",
                        args.pheno_col,
                        "--target_mode",
                        "binary",
                        "--binary_low_threshold",
                        str(low),
                        "--binary_high_threshold",
                        str(high),
                        "--feature_set",
                        feat,
                        "--model",
                        model,
                        "--seed",
                        str(seed),
                        "--val_frac",
                        str(args.val_frac),
                        "--out_dir",
                        out_dir,
                    ]
                    if model == "rf":
                        cmd.extend(["--rf_trees", str(args.rf_trees)])

                    print("[RUN]", " ".join(cmd))
                    subprocess.run(cmd, check=True)
                    n_run += 1

    # Optional continuous baselines (ridge)
    if args.run_continuous:
        for feat in ["lead_snp", "lead_plus_covariate"]:
            for seed in seeds:
                n_total += 1
                out_dir = os.path.join(
                    args.out_root,
                    f"bsl_cont_feat-{feat}_model-ridge_seed{seed}",
                )
                metrics_fp = os.path.join(out_dir, "metrics_summary.json")
                if (not args.force) and os.path.exists(metrics_fp):
                    n_skip += 1
                    print(f"[SKIP] exists: {metrics_fp}")
                    continue

                pheno = args.pheno_tsv_with_cov if feat == "lead_plus_covariate" else args.pheno_tsv_no_cov
                cmd = [
                    args.python_bin,
                    args.tabular_py,
                    "--pfile_prefix",
                    args.pfile_prefix,
                    "--lead_snps_in_cohort",
                    args.lead_snps_in_cohort,
                    "--pheno_tsv",
                    pheno,
                    "--pheno_col",
                    args.pheno_col,
                    "--target_mode",
                    "continuous",
                    "--feature_set",
                    feat,
                    "--model",
                    "ridge",
                    "--seed",
                    str(seed),
                    "--val_frac",
                    str(args.val_frac),
                    "--out_dir",
                    out_dir,
                ]
                print("[RUN]", " ".join(cmd))
                subprocess.run(cmd, check=True)
                n_run += 1

    # Optional multiclass baselines (logreg, rf)
    if args.run_multiclass:
        for mode in multiclass_modes:
            if mode not in ("multiclass_3bin", "multiclass_5bin"):
                raise ValueError(f"Unsupported multiclass mode: {mode}")
            edges = args.multiclass_3bin_edges if mode == "multiclass_3bin" else args.multiclass_5bin_edges

            for feat in feature_sets:
                for model in models:
                    for seed in seeds:
                        n_total += 1
                        out_dir = os.path.join(
                            args.out_root,
                            f"bsl_{mode}_feat-{feat}_model-{model}_seed{seed}",
                        )
                        metrics_fp = os.path.join(out_dir, "metrics_summary.json")
                        if (not args.force) and os.path.exists(metrics_fp):
                            n_skip += 1
                            print(f"[SKIP] exists: {metrics_fp}")
                            continue

                        pheno = (
                            args.pheno_tsv_with_cov
                            if feat in ("covariate", "lead_plus_covariate")
                            else args.pheno_tsv_no_cov
                        )

                        cmd = [
                            args.python_bin,
                            args.tabular_py,
                            "--pfile_prefix",
                            args.pfile_prefix,
                            "--lead_snps_in_cohort",
                            args.lead_snps_in_cohort,
                            "--pheno_tsv",
                            pheno,
                            "--pheno_col",
                            args.pheno_col,
                            "--target_mode",
                            mode,
                            "--bin_edges",
                            edges,
                            "--feature_set",
                            feat,
                            "--model",
                            model,
                            "--seed",
                            str(seed),
                            "--val_frac",
                            str(args.val_frac),
                            "--out_dir",
                            out_dir,
                        ]
                        if model == "rf":
                            cmd.extend(["--rf_trees", str(args.rf_trees)])

                        print("[RUN]", " ".join(cmd))
                        subprocess.run(cmd, check=True)
                        n_run += 1

    # Optional permutation sanity check (binary lead_snp + logreg)
    if args.run_permutation:
        for seed in seeds:
            n_total += 1
            out_dir = os.path.join(
                args.out_root,
                f"bsl_bin_perm_feat-lead_snp_model-logreg_seed{seed}",
            )
            metrics_fp = os.path.join(out_dir, "metrics_summary.json")
            if (not args.force) and os.path.exists(metrics_fp):
                n_skip += 1
                print(f"[SKIP] exists: {metrics_fp}")
                continue

            cmd = [
                args.python_bin,
                args.tabular_py,
                "--pfile_prefix",
                args.pfile_prefix,
                "--lead_snps_in_cohort",
                args.lead_snps_in_cohort,
                "--pheno_tsv",
                args.pheno_tsv_no_cov,
                "--pheno_col",
                args.pheno_col,
                "--target_mode",
                "binary",
                "--binary_low_threshold",
                "100",
                "--binary_high_threshold",
                "190",
                "--feature_set",
                "lead_snp",
                "--model",
                "logreg",
                "--seed",
                str(seed),
                "--val_frac",
                str(args.val_frac),
                "--permute_y",
                "--permute_seed",
                str(args.permute_seed),
                "--out_dir",
                out_dir,
            ]
            print("[RUN]", " ".join(cmd))
            subprocess.run(cmd, check=True)
            n_run += 1

    print(f"[INFO] completed runs: total={n_total} executed={n_run} skipped={n_skip}")

    cmd_sum = [
        args.python_bin,
        args.summary_py,
        "--baseline_root",
        args.out_root,
        "--out_dir",
        args.summary_out,
    ]
    print("[RUN]", " ".join(cmd_sum))
    subprocess.run(cmd_sum, check=True)
    print("[DONE] full baseline stack + summary complete")


if __name__ == "__main__":
    run()
