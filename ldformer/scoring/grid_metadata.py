r"""Export-safe grid metadata and inference-only weights, no
patient data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import numpy as np
import pandas as pd
import torch
from ..compat import read_plink_table, torch_load


# Patient-linked fields with no external use — removed before export.
# Only these fields of meta.pt are exported. Paths, hashes, sample
# counts, split statistics and sample identifiers are not.
EXPORT_KEYS = [
    "schema_version", "P", "n_max", "pad_cutoff",
    "patch_offsets", "patch_n_snps",
    "binary_low_threshold", "binary_high_threshold",
]


COV_NAMES_DEFAULT = ("Age", "Sex")

# Checkpoint arguments kept in the inference-only weights: the
# architecture and the task. Paths and training settings are not.
WEIGHT_ARGS = [
    "task", "d_model", "n_heads", "n_layers", "n_registers",
    "mlp_hidden", "proj_dropout", "tr_dropout", "tokenizer_mode",
    "token_dim", "no_cross_block", "arch",
]
TASK_THRESHOLDS = {
    "normal100vshigh190": (100.0, 190.0),
    "normal100vshigh160": (100.0, 160.0),
}


def grid_fingerprint(grid_variants, patch_offsets) -> str:
    """SHA-256 of the variant grid and block layout. Weights and
    metadata carry the same value, so a pair can be checked."""
    keys = ["%s:%s:%s:%s" % v for v in zip(
        grid_variants["CHROM"], grid_variants["POS"],
        grid_variants["REF"], grid_variants["ALT"])]
    text = ",".join(keys) + "|" + ",".join(map(str, patch_offsets))
    return hashlib.sha256(text.encode()).hexdigest()


def export_weights(ckpt_path, meta, out_dir, fingerprint=None):
    """Write weights.pt: model state and WEIGHT_ARGS only, without
    optimiser or scaler state or file paths."""
    ck = torch_load(ckpt_path)
    ck_args = ck.get("args", {})
    task = ck_args.get("task")
    want = TASK_THRESHOLDS.get(task)
    have = (meta.get("binary_low_threshold"),
            meta.get("binary_high_threshold"))
    if want and None not in have and tuple(map(float, have)) != want:
        raise SystemExit(
            f"[ERROR] checkpoint task {task} does not match the "
            f"metadata thresholds {have}.")
    out = {
        "model": ck["model"],
        "args": {k: ck_args[k] for k in WEIGHT_ARGS if k in ck_args},
    }
    if fingerprint:
        out["grid_sha256"] = fingerprint
    path = os.path.join(out_dir, "weights.pt")
    torch.save(out, path)
    print(f"[OK] wrote {path} (args: {sorted(out['args'])})",
          flush=True)


def read_pvar(pvar_path: str) -> pd.DataFrame:
    df = read_plink_table(pvar_path)
    df.columns = [c.lstrip("#") for c in df.columns]
    for col in ("CHROM", "POS", "ID", "REF", "ALT"):
        if col not in df.columns:
            raise ValueError(f"pvar missing column: {col}")
    return df.reset_index(drop=True)


def build_grid_variants(pvar: pd.DataFrame, snp_indices: np.ndarray, patch_offsets: np.ndarray):
    """
    For each grid position (0..len(snp_indices)-1) record which patch it belongs
    to, its position within the patch, and its genomic identity from the pvar.
    """
    snp_indices = np.asarray(snp_indices, dtype=np.int64)
    patch_offsets = np.asarray(patch_offsets, dtype=np.int64)

    # patch_id per grid position via offsets
    grid_pos = np.arange(len(snp_indices), dtype=np.int64)
    patch_id = np.searchsorted(patch_offsets, grid_pos, side="right") - 1
    within = grid_pos - patch_offsets[patch_id]

    sub = pvar.iloc[snp_indices].reset_index(drop=True)
    out = pd.DataFrame(
        {
            "grid_pos": grid_pos,
            "patch_id": patch_id,
            "within_patch_idx": within,
            "CHROM": sub["CHROM"].astype(str).str.replace("^chr", "", regex=True).values,
            "POS": sub["POS"].values,
            "ID": sub["ID"].values,
            "REF": sub["REF"].values,
            "ALT": sub["ALT"].values,
        }
    )
    return out


def compute_cov_fit(pheno_tsv, sample_ids, train_idx, cov_names):
    """Per-covariate (mean, std) over the TRAINING split (aggregate stats only)."""
    ph = pd.read_csv(pheno_tsv, sep="\t", dtype=str)
    ph.columns = [c.lstrip("#").strip() for c in ph.columns]
    ph["FID"] = ph["FID"].astype(str).str.strip()
    ph["IID"] = ph["IID"].astype(str).str.strip()
    for c in cov_names:
        if c in ph.columns:
            ph[c] = pd.to_numeric(ph[c], errors="coerce")
    ph = ph.set_index(["FID", "IID"])

    cov_data = {c: [] for c in cov_names}
    for idx in train_idx:
        fid, iid = sample_ids[int(idx)]
        key = (str(fid).strip(), str(iid).strip())
        if key not in ph.index:
            continue
        row = ph.loc[key]
        for c in cov_names:
            v = row.get(c, np.nan)
            if isinstance(v, pd.Series):
                v = v.iloc[0]
            cov_data[c].append(float(v) if not pd.isna(v) else np.nan)

    cov_fit = {}
    for c in cov_names:
        arr = np.array(cov_data[c], dtype=np.float64)
        mu = float(np.nanmean(arr))
        sd = float(np.nanstd(arr)) + 1e-8
        cov_fit[c] = (mu, sd)
        print(
            f"[COV_FIT] {c}: mu={mu:.6f} sd={sd:.6f} "
            f"n_valid={int(np.isfinite(arr).sum())} n_miss={int(np.isnan(arr).sum())}",
            flush=True,
        )
    return cov_fit


def run():
    ap = argparse.ArgumentParser(description="Export meta.pt without patient de-identifiers.")
    ap.add_argument("--meta_pt", required=True, help="Full training meta.pt")
    ap.add_argument("--out_dir", default="", help="Output dir (default: alongside meta.pt)")
    ap.add_argument("--pvar", default="", help="CMUH pvar (default: meta['pfile_prefix'].pvar)")
    ap.add_argument("--pheno_tsv", default="",
                    help="Phenotype TSV to compute cov_fit. If omitted, cov_fit is skipped.")
    ap.add_argument("--cov_names", default=",".join(COV_NAMES_DEFAULT),
                    help="Comma-separated covariate names for cov_fit")
    ap.add_argument("--ckpt", default="",
                    help="Training checkpoint; writes inference-only "
                         "weights.pt alongside the metadata.")
    args = ap.parse_args()

    if not os.path.exists(args.meta_pt):
        raise FileNotFoundError(f"meta_pt not found: {args.meta_pt}")
    out_dir = args.out_dir.strip() or os.path.dirname(os.path.abspath(args.meta_pt))
    os.makedirs(out_dir, exist_ok=True)
    cov_names = tuple(c.strip() for c in args.cov_names.split(",") if c.strip())

    print(f"[INFO] loading {args.meta_pt}", flush=True)
    meta = torch_load(args.meta_pt)

    # --- capture what we need BEFORE stripping ---
    sample_ids = meta.get("sample_ids", None)
    train_idx = meta.get("train_idx", None)
    snp_indices = meta["snp_indices"].numpy().astype(np.int64)
    patch_offsets = meta["patch_offsets"].numpy().astype(np.int64)

    # --- allowlisted fields only ---
    clean = {k: meta[k] for k in EXPORT_KEYS if k in meta}

    # --- add grid variant identities ---
    pvar_path = args.pvar.strip() or (str(meta.get("pfile_prefix", "")) + ".pvar")
    grid_variants = None
    if pvar_path and os.path.exists(pvar_path):
        print(f"[INFO] embedding grid variants from {pvar_path}", flush=True)
        pvar = read_pvar(pvar_path)
        grid_variants = build_grid_variants(pvar, snp_indices, patch_offsets)
        clean["grid_variants"] = {c: grid_variants[c].tolist() for c in grid_variants.columns}
        clean["grid_sha256"] = grid_fingerprint(
            grid_variants, patch_offsets)
        grid_tsv = os.path.join(out_dir, "grid_variants.tsv")
        grid_variants.to_csv(grid_tsv, sep="\t", index=False)
        print(f"[OK] wrote {grid_tsv} ({len(grid_variants)} positions)", flush=True)
    else:
        print(f"[WARN] pvar not found ({pvar_path}); grid_variants NOT embedded. "
              f"snp_indices alone are not usable without the CMUH pvar.", flush=True)

    # --- add covariate normalization (aggregate stats) ---
    if args.pheno_tsv.strip():
        if sample_ids is None or train_idx is None:
            print("[WARN] meta has no sample_ids/train_idx; cannot compute cov_fit.", flush=True)
        else:
            print(f"[INFO] computing cov_fit from training split "
                  f"(n_train={len(train_idx)})", flush=True)
            clean["cov_fit"] = compute_cov_fit(args.pheno_tsv, sample_ids, train_idx, cov_names)
            clean["cov_names"] = list(cov_names)
    else:
        print("[INFO] --pheno_tsv not given; cov_fit NOT embedded.", flush=True)

    # --- verify nothing outside the allowlist is exported ---
    allowed = set(EXPORT_KEYS) | {"grid_variants", "grid_sha256",
                                  "cov_fit", "cov_names"}
    extra = sorted(set(clean) - allowed)
    if extra:
        raise RuntimeError(f"Unexpected keys in export: {extra}")
    print(f"[VERIFY] keys in export: {sorted(clean.keys())}", flush=True)

    # --- save .pt + json ---
    out_pt = os.path.join(out_dir, "grid_metadata.pt")
    torch.save(clean, out_pt)
    print(f"[OK] wrote {out_pt}", flush=True)

    json_safe = {}
    for k, v in clean.items():
        if isinstance(v, torch.Tensor):
            json_safe[k] = {"__tensor_shape__": list(v.shape), "dtype": str(v.dtype)}
        elif k == "grid_variants":
            json_safe[k] = {"n_positions": len(snp_indices), "columns": list(v.keys())}
        else:
            try:
                json.dumps(v)
                json_safe[k] = v
            except (TypeError, ValueError):
                json_safe[k] = str(type(v))
    out_json = os.path.join(out_dir, "grid_metadata.json")
    with open(out_json, "w") as f:
        json.dump(json_safe, f, indent=2)
    print(f"[OK] wrote {out_json}", flush=True)
    if args.ckpt.strip():
        export_weights(args.ckpt, meta, out_dir,
                       clean.get("grid_sha256"))
    print(f"[DONE] export-safe artifact ready in {out_dir}", flush=True)


if __name__ == "__main__":
    run()
