"""Genotype block-grid construction and datasets for LDFormer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler
from .compat import as_model_dtype, read_plink_table, torch_load


class PgenDosageReader:
    """Thin wrapper for pgenlib dosage reads."""

    def __init__(self, pgen_path: str, n_samples: int, n_variants: int):
        import pgenlib

        self.reader = pgenlib.PgenReader(pgen_path.encode("utf-8"), n_samples, n_variants)
        self.buf = np.empty(n_samples, dtype=np.float32)

    def read_variant_dosage(self, var_idx: int) -> np.ndarray:
        self.reader.read_dosages(int(var_idx), self.buf)
        return self.buf

    def close(self):
        try:
            self.reader.close()
        except Exception:
            pass


def sha256_file(path: str, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_psam(psam_path: str) -> pd.DataFrame:
    df = read_plink_table(psam_path)
    df.columns = [c.lstrip("#") for c in df.columns]
    for col in ("FID", "IID"):
        if col not in df.columns:
            raise ValueError(f"psam missing required column: {col}")
    return df[["FID", "IID"]]


def read_pvar(pvar_path: str) -> pd.DataFrame:
    df = read_plink_table(pvar_path)
    df.columns = [c.lstrip("#") for c in df.columns]
    for col in ("CHROM", "POS", "ID", "REF", "ALT"):
        if col not in df.columns:
            raise ValueError(f"pvar missing required column: {col}")
    df = df.reset_index(drop=True).copy()
    df["pvar_idx"] = np.arange(df.shape[0], dtype=np.int64)
    return df


def nmax_from_cutoff(block_n_snps: np.ndarray, cutoff: str) -> int:
    if not cutoff.startswith("p"):
        raise ValueError("pad_cutoff must be like p90/p95/p99")
    q = float(cutoff[1:]) / 100.0
    return int(max(1, math.ceil(float(np.quantile(block_n_snps, q)))))


def make_splits(n: int, seed: int, val_frac: float) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = int(val_frac * n)
    return perm[n_val:], perm[:n_val]


def read_pheno_table(pheno_path: str) -> pd.DataFrame:
    ph = pd.read_csv(pheno_path, sep="\t", dtype=str)
    ph.columns = [c.lstrip("#").strip() for c in ph.columns]
    for c in ("FID", "IID"):
        if c not in ph.columns:
            raise ValueError(f"Phenotype table missing required column: {c}")
    ph["FID"] = ph["FID"].astype(str).str.strip()
    ph["IID"] = ph["IID"].astype(str).str.strip()
    return ph


def stratified_extreme_split(
    sample_ids: List[Tuple[str, str]],
    pheno_path: str,
    pheno_col: str,
    low_thr: float,
    high_thr: float,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
):
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must sum to 1.")
    if low_thr >= high_thr:
        raise ValueError("binary_low_threshold must be < binary_high_threshold.")

    ph = read_pheno_table(pheno_path)
    if pheno_col not in ph.columns:
        raise ValueError(f"Phenotype column '{pheno_col}' not found. Available: {ph.columns.tolist()}")

    ph = ph[["FID", "IID", pheno_col]].copy()
    ph[pheno_col] = pd.to_numeric(ph[pheno_col], errors="coerce")
    ph = ph.set_index(["FID", "IID"])

    idx_neg, idx_pos = [], []
    n_unmatched = 0
    n_missing = 0
    n_middle = 0
    for psam_idx, (fid, iid) in enumerate(sample_ids):
        key = (str(fid).strip(), str(iid).strip())
        if key not in ph.index:
            n_unmatched += 1
            continue
        v = ph.loc[key, pheno_col]
        if isinstance(v, pd.Series):
            v = pd.to_numeric(v.iloc[0], errors="coerce")
        if pd.isna(v):
            n_missing += 1
            continue
        v = float(v)
        if v < low_thr:
            idx_neg.append(psam_idx)
        elif v >= high_thr:
            idx_pos.append(psam_idx)
        else:
            n_middle += 1

    if len(idx_neg) == 0 or len(idx_pos) == 0:
        raise ValueError(
            f"Extreme-label split failed: n_neg={len(idx_neg)} n_pos={len(idx_pos)} "
            f"(low<{low_thr}, high>={high_thr})."
        )

    rng = np.random.default_rng(seed)
    idx_neg = np.array(idx_neg, dtype=np.int64)
    idx_pos = np.array(idx_pos, dtype=np.int64)
    rng.shuffle(idx_neg)
    rng.shuffle(idx_pos)

    def split_one(arr: np.ndarray):
        n = arr.shape[0]
        n_tr = int(n * train_frac)
        n_va = int(n * val_frac)
        n_te = n - n_tr - n_va
        tr = arr[:n_tr]
        va = arr[n_tr:n_tr + n_va]
        te = arr[n_tr + n_va:n_tr + n_va + n_te]
        return tr, va, te

    tr0, va0, te0 = split_one(idx_neg)
    tr1, va1, te1 = split_one(idx_pos)

    train_idx = np.concatenate([tr0, tr1], axis=0)
    val_idx = np.concatenate([va0, va1], axis=0)
    test_idx = np.concatenate([te0, te1], axis=0)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    stats = {
        "n_total_psam": len(sample_ids),
        "n_unmatched_pheno": n_unmatched,
        "n_missing_pheno": n_missing,
        "n_middle_excluded": n_middle,
        "n_neg": int(idx_neg.shape[0]),
        "n_pos": int(idx_pos.shape[0]),
        "train_neg": int(tr0.shape[0]),
        "train_pos": int(tr1.shape[0]),
        "val_neg": int(va0.shape[0]),
        "val_pos": int(va1.shape[0]),
        "test_neg": int(te0.shape[0]),
        "test_pos": int(te1.shape[0]),
    }
    return train_idx.astype(np.int64), val_idx.astype(np.int64), test_idx.astype(np.int64), stats


def map_variants_to_blocks(
    pvar: pd.DataFrame,
    variant_to_block_path: str,
    block_col: str,
    variant_id_col: str,
    var_idx_col: str,
) -> pd.DataFrame:
    v2b = pd.read_csv(variant_to_block_path, sep="\t", dtype=str)
    if block_col not in v2b.columns:
        raise ValueError(f"variant_to_block missing block column: {block_col}")

    print(f"[QC] variant_to_block rows: {v2b.shape[0]}", flush=True)
    print(f"[QC] variant_to_block cols: {list(v2b.columns)}", flush=True)

    use_var_idx = var_idx_col and (var_idx_col in v2b.columns)
    if use_var_idx:
        print(f"[QC] using '{var_idx_col}' for direct pvar index mapping", flush=True)
        tmp = v2b[[block_col, var_idx_col]].copy()
        tmp = tmp.rename(columns={block_col: "block_id", var_idx_col: "pvar_idx"})
        n_null = int(tmp["pvar_idx"].isna().sum())
        tmp["pvar_idx"] = pd.to_numeric(tmp["pvar_idx"], errors="coerce")
        n_non_numeric = int(tmp["pvar_idx"].isna().sum() - n_null)
        if n_non_numeric > 0:
            print(f"[WARN] non-numeric var_idx rows dropped: {n_non_numeric}", flush=True)
        tmp = tmp.dropna(subset=["pvar_idx"]).copy()
        tmp["pvar_idx"] = tmp["pvar_idx"].astype(np.int64)
        in_range = (tmp["pvar_idx"] >= 0) & (tmp["pvar_idx"] < pvar.shape[0])
        n_oor = int((~in_range).sum())
        if n_oor > 0:
            print(f"[WARN] out-of-range var_idx rows dropped: {n_oor}", flush=True)
        tmp = tmp[in_range].copy()
        n_dup_idx = int(tmp.duplicated(subset=["pvar_idx"]).sum())
        if n_dup_idx > 0:
            print(f"[WARN] duplicate pvar_idx rows dropped (keeping first): {n_dup_idx}", flush=True)
        tmp = tmp.drop_duplicates(subset=["pvar_idx"], keep="first")
        mapped = tmp.merge(
            pvar[["pvar_idx", "CHROM", "POS", "ID", "REF", "ALT"]],
            on="pvar_idx",
            how="left",
        )
    else:
        print(f"[QC] using '{variant_id_col}' for ID-based mapping", flush=True)
        if variant_id_col not in v2b.columns:
            raise ValueError(
                f"variant_to_block missing {variant_id_col}; "
                f"or provide --var_idx_col present in file"
            )
        tmp = v2b[[block_col, variant_id_col]].copy()
        tmp = tmp.rename(columns={block_col: "block_id", variant_id_col: "variant_id"})
        tmp = tmp.dropna(subset=["variant_id"]).copy()
        tmp["variant_id"] = tmp["variant_id"].astype(str)
        psub = pvar[["pvar_idx", "CHROM", "POS", "ID", "REF", "ALT"]].copy()
        psub = psub.rename(columns={"ID": "variant_id"})
        mapped = tmp.merge(psub, on="variant_id", how="inner")
        n_dup_idx = int(mapped.duplicated(subset=["pvar_idx"]).sum())
        if n_dup_idx > 0:
            print(f"[WARN] duplicate mapped pvar_idx rows dropped (keeping first): {n_dup_idx}", flush=True)
        mapped = mapped.drop_duplicates(subset=["pvar_idx"], keep="first")

    if mapped.empty:
        raise ValueError("No variants mapped to pvar from variant_to_block input.")

    mapped["POS"] = pd.to_numeric(mapped["POS"], errors="coerce")
    mapped = mapped.dropna(subset=["POS"]).copy()
    mapped["POS"] = mapped["POS"].astype(np.int64)
    mapped["CHROM"] = mapped["CHROM"].astype(str).str.replace("^chr", "", regex=True)
    print(f"[QC] mapped rows kept: {mapped.shape[0]}", flush=True)
    return mapped


def build_block_arrays(mapped: pd.DataFrame, blocks_tsv: str) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    if blocks_tsv and os.path.exists(blocks_tsv):
        b = pd.read_csv(blocks_tsv, sep="\t", dtype=str)
        if "block_id" not in b.columns:
            raise ValueError("blocks_tsv provided but missing block_id column.")
        order = b[["block_id"]].drop_duplicates().copy()
        order["block_order"] = np.arange(order.shape[0], dtype=np.int64)
        mapped = mapped.merge(order, on="block_id", how="left")
    else:
        mins = mapped.groupby("block_id", as_index=False)["pvar_idx"].min()
        mins = mins.rename(columns={"pvar_idx": "block_order"})
        mapped = mapped.merge(mins, on="block_id", how="left")

    mapped["block_order"] = pd.to_numeric(mapped["block_order"], errors="coerce").fillna(10**15).astype(np.int64)
    mapped = mapped.sort_values(["block_order", "CHROM", "POS", "pvar_idx"]).reset_index(drop=True)

    block_records = []
    snp_indices_parts = []
    block_offsets = [0]

    for bid, sub in mapped.groupby("block_id", sort=False):
        idxs = sub["pvar_idx"].to_numpy(dtype=np.int64)
        snp_indices_parts.append(idxs)
        block_offsets.append(block_offsets[-1] + idxs.size)
        block_records.append(
            {
                "block_id": bid,
                "n_snps": int(idxs.size),
                "chrom_min": str(sub["CHROM"].iloc[0]),
                "pos_min": int(sub["POS"].min()),
                "pos_max": int(sub["POS"].max()),
            }
        )

    snp_indices = np.concatenate(snp_indices_parts, axis=0) if snp_indices_parts else np.array([], dtype=np.int64)
    block_offsets = np.array(block_offsets, dtype=np.int64)
    blocks_df = pd.DataFrame(block_records)
    blocks_df.insert(0, "patch_id", np.arange(blocks_df.shape[0], dtype=np.int64))
    return block_offsets, snp_indices, blocks_df


def infer_lead_indices(lead_df: pd.DataFrame, pvar_df: pd.DataFrame) -> np.ndarray:
    """
    Robustly infer lead pvar_idx from lead table with possible schemas.
    Priority:
      1) var_idx column
      2) variant_id / ID / rsid exact match to pvar ID
      3) CHR+POS style columns
    """
    # 1) var_idx direct
    for c in ("var_idx", "pvar_idx"):
        if c in lead_df.columns:
            s = pd.to_numeric(lead_df[c], errors="coerce").dropna().astype(np.int64)
            if len(s) > 0:
                return s.to_numpy()

    # 2) variant ID-like direct match to pvar ID
    id_col = None
    for c in ("variant_id", "ID", "id", "lead_rsid", "rsid", "SNP"):
        if c in lead_df.columns:
            id_col = c
            break
    if id_col is not None:
        ids = set(lead_df[id_col].astype(str).dropna().tolist())
        m = pvar_df[pvar_df["ID"].astype(str).isin(ids)]["pvar_idx"].to_numpy(dtype=np.int64)
        if m.size > 0:
            return m

    # 3) chr+pos mapping
    chrom_col = None
    pos_col = None
    for c in ("chrom", "chr", "CHROM", "CHR"):
        if c in lead_df.columns:
            chrom_col = c
            break
    for c in ("pos", "POS", "bp", "BP"):
        if c in lead_df.columns:
            pos_col = c
            break
    if chrom_col is not None and pos_col is not None:
        lk = lead_df[[chrom_col, pos_col]].copy()
        lk["CHROM"] = lk[chrom_col].astype(str).str.replace("^chr", "", regex=True)
        lk["POS"] = pd.to_numeric(lk[pos_col], errors="coerce")
        lk = lk.dropna(subset=["POS"]).copy()
        lk["POS"] = lk["POS"].astype(np.int64)
        psub = pvar_df[["pvar_idx", "CHROM", "POS"]].copy()
        psub["CHROM"] = psub["CHROM"].astype(str).str.replace("^chr", "", regex=True)
        psub["POS"] = pd.to_numeric(psub["POS"], errors="coerce").astype(np.int64)
        m = lk.merge(psub, on=["CHROM", "POS"], how="inner")
        if m.shape[0] > 0:
            return m["pvar_idx"].drop_duplicates().to_numpy(dtype=np.int64)

    return np.array([], dtype=np.int64)


def filter_mapped_to_lead_blocks(mapped: pd.DataFrame, pvar_df: pd.DataFrame, lead_snps_tsv: str) -> pd.DataFrame:
    lead_df = pd.read_csv(lead_snps_tsv, sep="\t", dtype=str)
    print(f"[QC] lead_snps rows: {lead_df.shape[0]} cols: {list(lead_df.columns)}", flush=True)
    lead_idx = infer_lead_indices(lead_df, pvar_df)
    lead_idx = lead_idx[(lead_idx >= 0) & (lead_idx < pvar_df.shape[0])]
    lead_idx = np.unique(lead_idx)
    if lead_idx.size == 0:
        raise ValueError(
            "Could not infer any lead variant indices from lead_snps_tsv. "
            "Need one of: var_idx/pvar_idx, or variant_id/rsid matching pvar ID, or CHR+POS."
        )
    print(f"[QC] lead variants mapped to pvar_idx: {lead_idx.size}", flush=True)

    lead_block_ids = mapped[mapped["pvar_idx"].isin(lead_idx)]["block_id"].drop_duplicates()
    print(f"[QC] lead-containing blocks: {lead_block_ids.shape[0]}", flush=True)
    if lead_block_ids.shape[0] == 0:
        raise ValueError("No block contains mapped lead variants; check lead_snps_tsv and variant mapping.")

    out = mapped[mapped["block_id"].isin(set(lead_block_ids.tolist()))].copy()
    print(
        f"[QC] after lead-block filter: blocks={out['block_id'].nunique()} variants={out.shape[0]}",
        flush=True,
    )
    return out


def print_block_qc(blocks_df: pd.DataFrame, block_n_snps: np.ndarray) -> None:
    print("[QC] ===== LD block patch summary =====", flush=True)
    print(f"[QC] n_blocks: {blocks_df.shape[0]}", flush=True)
    if block_n_snps.size == 0:
        print("[QC] no block sizes available", flush=True)
        return
    arr = block_n_snps.astype(np.float64)
    print(
        "[QC] n_snps_per_block mean={:.2f} median={:.2f} p90={:.2f} p95={:.2f} max={:.0f}".format(
            float(np.mean(arr)),
            float(np.median(arr)),
            float(np.quantile(arr, 0.90)),
            float(np.quantile(arr, 0.95)),
            float(np.max(arr)),
        ),
        flush=True,
    )
    print(f"[QC] singleton blocks: {int(np.sum(block_n_snps == 1))}", flush=True)
    top = blocks_df.sort_values("n_snps", ascending=False).head(5)
    print("[QC] top 5 largest blocks:", flush=True)
    for _, r in top.iterrows():
        print(
            f"      {r['block_id']} n_snps={int(r['n_snps'])} {r['chrom_min']}:{int(r['pos_min'])}-{int(r['pos_max'])}",
            flush=True,
        )


def export_split(
    split_name: str,
    sample_indices: np.ndarray,
    sample_ids: List[Tuple[str, str]],
    reader: PgenDosageReader,
    snp_indices: np.ndarray,
    block_offsets: np.ndarray,
    n_max: int,
    shard_size: int,
    out_dir: str,
    save_float16: bool,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    n = int(sample_indices.shape[0])
    n_shards = int(math.ceil(n / shard_size))
    p = int(block_offsets.shape[0] - 1)

    print(f"[INFO] exporting {split_name}: n={n} p={p} shards={n_shards}", flush=True)

    for shard_id in range(n_shards):
        a = shard_id * shard_size
        b = min((shard_id + 1) * shard_size, n)
        shard_psam_idx = sample_indices[a:b].astype(np.int64)
        bs = int(shard_psam_idx.shape[0])
        ids = [sample_ids[int(i)] for i in shard_psam_idx.tolist()]

        x = np.zeros((bs, p, n_max), dtype=np.float32)
        m = np.zeros((bs, p, n_max), dtype=np.uint8)

        for pid in range(p):
            lo = int(block_offsets[pid])
            hi = int(block_offsets[pid + 1])
            var_idxs = snp_indices[lo:hi]
            take = min(int(var_idxs.shape[0]), n_max)
            for j in range(take):
                d_all = reader.read_variant_dosage(int(var_idxs[j]))
                d = d_all[shard_psam_idx]
                ok = d >= 0
                if np.any(ok):
                    x[ok, pid, j] = d[ok]
                    m[ok, pid, j] = 1

        xt = torch.from_numpy(x)
        if save_float16:
            xt = xt.half()
        mt = torch.from_numpy(m)
        out = {"x": xt, "m": mt, "ids": ids}
        out_path = os.path.join(out_dir, f"{split_name}_{shard_id:04d}.pt")
        torch.save(out, out_path)
        print(f"[OK] wrote {out_path} | x={tuple(xt.shape)} {xt.dtype}", flush=True)


def write_ids_tsv(sample_indices: np.ndarray, sample_ids: List[Tuple[str, str]], out_path: str):
    rows = [(sample_ids[int(i)][0], sample_ids[int(i)][1]) for i in sample_indices.tolist()]
    df = pd.DataFrame(rows, columns=["FID", "IID"])
    df.to_csv(out_path, sep="\t", index=False)


def zfit(col: np.ndarray):
    mu = np.nanmean(col)
    sd = np.nanstd(col) + 1e-8
    return float(mu), float(sd)


def zapply(x, mu, sd):
    return (x - mu) / sd


def _subsample_items(ds, frac: float, seed: int):
    frac = float(frac)
    if frac >= 1.0:
        return ds
    rng = np.random.default_rng(seed)
    n = len(ds.items)
    k = max(1, int(round(n * frac)))
    keep_idx = rng.choice(n, size=k, replace=False)
    keep_idx = np.sort(keep_idx)
    ds.items = [ds.items[i] for i in keep_idx.tolist()]
    return ds


def _parse_item(item):
    # Backward compatible: (shard_id, within, key) OR (split, shard_id, within, key)
    if len(item) == 4:
        split_name, shard_id, within, key = item
        return str(split_name), int(shard_id), int(within), key
    shard_id, within, key = item
    return None, int(shard_id), int(within), key


def _count_binary_items(ds):
    c0, c1 = 0, 0
    for item in ds.items:
        _, _, _, key = _parse_item(item)
        y = ds._get_label(key)
        if isinstance(y, float) and np.isnan(y):
            continue
        y = int(float(y) >= 0.5)
        if y == 1:
            c1 += 1
        else:
            c0 += 1
    return c0, c1


def _refit_cov_from_items(train_ds, val_ds):
    cov_mat = np.stack([train_ds._get_cov(_parse_item(item)[3]) for item in train_ds.items], axis=0)
    cov_fit = {}
    for j, name in enumerate(train_ds.cov_names):
        mu, sd = zfit(cov_mat[:, j])
        cov_fit[name] = (mu, sd)
    train_ds.cov_fit = cov_fit
    val_ds.cov_fit = cov_fit


def _balance_train_and_make_val_rest(train_ds, val_ds, seed: int):
    """
    For binary tasks:
      - train: downsample to 1:1
      - val: all remaining labeled samples (the rest)
    """
    rng = np.random.default_rng(seed)
    all_items = list(train_ds.items) + list(val_ds.items)
    pos, neg = [], []
    for item in all_items:
        _, _, _, key = _parse_item(item)
        y = train_ds._get_label(key)
        if isinstance(y, float) and np.isnan(y):
            continue
        if int(float(y) >= 0.5) == 1:
            pos.append(item)
        else:
            neg.append(item)

    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("Cannot apply 1:1 balancing: one class has 0 samples.")

    n = min(len(pos), len(neg))
    pos_idx = rng.choice(len(pos), size=n, replace=False)
    neg_idx = rng.choice(len(neg), size=n, replace=False)
    train_items = [pos[i] for i in np.sort(pos_idx).tolist()] + [neg[i] for i in np.sort(neg_idx).tolist()]
    rng.shuffle(train_items)

    train_set = set(train_items)
    val_items = [it for it in all_items if it not in train_set]

    train_ds.items = train_items
    val_ds.items = val_items
    _refit_cov_from_items(train_ds, val_ds)

    tr0, tr1 = _count_binary_items(train_ds)
    va0, va1 = _count_binary_items(val_ds)
    print(
        f"[BALANCE] train 1:1 enabled -> train_n={len(train_ds)} (y0={tr0}, y1={tr1}) | "
        f"val_rest_n={len(val_ds)} (y0={va0}, y1={va1})",
        flush=True,
    )


# -------------------------
# Shard-aware batch sampler
# -------------------------
class ShardBatchSampler(Sampler):
    """
    Ensures each batch is drawn from one shard, preventing torch.load() thrashing.
    dataset.items is list of (shard_id, within_id, key)
    """
    def __init__(self, dataset, batch_size: int, shuffle: bool, seed: int, drop_last: bool = False):
        self.ds = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

        shard_to_indices = {}
        for i, item in enumerate(self.ds.items):
            split_name, sid, _, _ = _parse_item(item)
            key = (split_name if split_name is not None else self.ds.split, int(sid))
            shard_to_indices.setdefault(key, []).append(i)
        self.shard_to_indices = shard_to_indices
        self.shards = sorted(shard_to_indices.keys())

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        # Batches are formed within each shard, so count per shard.
        bs = self.batch_size
        sizes = [len(v) for v in self.shard_to_indices.values()]
        if self.drop_last:
            return sum(n // bs for n in sizes)
        return sum((n + bs - 1) // bs for n in sizes)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)

        shards = self.shards.copy()
        if self.shuffle:
            rng.shuffle(shards)

        for sid in shards:
            idxs = self.shard_to_indices[sid]
            if self.shuffle:
                idxs = idxs.copy()
                rng.shuffle(idxs)

            for a in range(0, len(idxs), self.batch_size):
                b = a + self.batch_size
                if b > len(idxs) and self.drop_last:
                    continue
                batch = idxs[a:b]
                if len(batch) == 0:
                    continue
                yield batch


# -------------------------
# Ultra-fast dataset (meta.pt indexing)
# -------------------------
class FastGenoPheno(Dataset):
    """
    Uses meta.pt (from 08 exporter) to map split order -> shard_id/within_id, WITHOUT scanning shards.
    Loads only one shard at a time (per worker).
    """
    def __init__(
        self,
        data_dir: str,
        split: str,  # "train" or "val"
        meta_pt: str,
        pheno_tsv: str,
        task: str = "bin130",
        covariates=("Age","Sex"),
        cov_fit=None,  # dict[name]=(mu,sd); fit on train, reuse for val
    ):
        self.data_dir = data_dir
        self.split = split
        self.task = task
        self.cov_names = list(covariates)

        meta = torch_load(meta_pt)
        self.shard_size = int(meta["shard_size"])
        self.P = int(meta["P"])
        self.n_max = int(meta["n_max"])
        sample_ids = meta["sample_ids"]  # psam order list[(FID,IID)]

        split_idx = meta["train_idx"] if split == "train" else meta["val_idx"]
        split_idx = list(map(int, split_idx))  # psam indices IN EXPORT ORDER

        # phenotype table
        ph = pd.read_csv(pheno_tsv, sep="\t", dtype=str)
        ph.columns = [c.lstrip("#").strip() for c in ph.columns]
        for c in ["FID", "IID"]:
            if c not in ph.columns:
                raise ValueError(f"Phenotype file missing {c}. Columns={ph.columns.tolist()}")
        ph["FID"] = ph["FID"].astype(str).str.strip()
        ph["IID"] = ph["IID"].astype(str).str.strip()
        ph = ph.set_index(["FID","IID"])
        self.ph = ph

        # items: list of (shard_id, within_id, key), initial join by FID/IID only
        items = []
        for pos, psam_i in enumerate(split_idx):
            fid, iid = sample_ids[psam_i]
            key = (str(fid).strip(), str(iid).strip())
            if key in ph.index:
                shard_id = pos // self.shard_size
                within = pos % self.shard_size
                items.append((self.split, shard_id, within, key))

        if len(items) == 0:
            raise ValueError(f"0 samples remain after joining phenotypes for split={split}. Check FID/IID alignment.")

        # ---- filter out missing/invalid labels (needed for tasks like normal100vshigh190/160) ----
        filtered = []
        dropped = 0
        for item in items:
            split_name, shard_id, within, key = _parse_item(item)
            y = self._get_label(key)
            if isinstance(y, float) and np.isnan(y):
                dropped += 1
                continue
            if split_name is None:
                split_name = self.split
            filtered.append((str(split_name), int(shard_id), int(within), key))
        items = filtered
        print(f"[DATA] split={split} task={self.task} dropped_no_label={dropped} kept={len(items)}", flush=True)

        if len(items) == 0:
            raise ValueError(f"0 samples remain after label filtering for split={split}, task={task}. Check LDL column / thresholds.")

        self.items = items

        # fit cov on train, reuse on val
        if cov_fit is None:
            cov_mat = np.stack([self._get_cov(_parse_item(item)[3]) for item in self.items], axis=0)
            self.cov_fit = {}
            for j, name in enumerate(self.cov_names):
                mu, sd = zfit(cov_mat[:, j])
                self.cov_fit[name] = (mu, sd)
        else:
            self.cov_fit = cov_fit

        # single-shard cache
        self._cached_sid = None
        self._cached_shard = None

    def __len__(self):
        return len(self.items)

    def _shard_path(self, split_name: str, shard_id: int) -> str:
        return os.path.join(self.data_dir, split_name, f"{split_name}_{shard_id:04d}.pt")

    def _get_shard(self, split_name: str, shard_id: int):
        cache_key = (split_name, shard_id)
        if self._cached_sid != cache_key or self._cached_shard is None:
            fp = self._shard_path(split_name, shard_id)
            self._cached_shard = torch_load(fp)
            self._cached_sid = cache_key
        return self._cached_shard

    def _get_label(self, key):
        row = self.ph.loc[key]

        if self.task == "bin130":
            return pd.to_numeric(row.get("LDL_ge_130", np.nan), errors="coerce")
        if self.task == "bin160":
            return pd.to_numeric(row.get("LDL_ge_160", np.nan), errors="coerce")
        if self.task == "bin190":
            return pd.to_numeric(row.get("LDL_ge_190", np.nan), errors="coerce")
        if self.task == "cat5":
            cat = row.get("LDL_category", np.nan)
            if pd.isna(cat):
                return np.nan
            return CAT_TO_ID.get(str(cat), np.nan)

        # ---- Custom binary task: LDL<100 vs LDL>=190 ----
        if self.task == "normal100vshigh190":
            ldl = pd.to_numeric(row.get("LDL", np.nan), errors="coerce")
            if np.isnan(ldl):
                return np.nan
            if ldl < 100:
                return 0.0
            elif ldl >= 190:
                return 1.0
            else:
                return np.nan  # drop middle

        # ---- Custom binary task: LDL<100 vs LDL>=160 ----
        if self.task == "normal100vshigh160":
            ldl = pd.to_numeric(row.get("LDL", np.nan), errors="coerce")
            if np.isnan(ldl):
                return np.nan
            if ldl < 100:
                return 0.0
            elif ldl >= 160:
                return 1.0
            else:
                return np.nan  # drop middle

        raise ValueError("task must be one of: bin130, bin160, bin190, cat5, normal100vshigh190, normal100vshigh160")

    def _get_cov(self, key):
        row = self.ph.loc[key]
        vals = []
        for c in self.cov_names:
            v = pd.to_numeric(row.get(c, np.nan), errors="coerce")
            vals.append(v)
        return np.array(vals, dtype=np.float32)

    def __getitem__(self, idx):
        split_name, shard_id, within, key = _parse_item(self.items[idx])
        if split_name is None:
            split_name = self.split
        shard = self._get_shard(str(split_name), int(shard_id))

        x = as_model_dtype(shard["x"][int(within)])
        m = shard["m"][int(within)]

        y = self._get_label(key)
        if isinstance(y, float) and np.isnan(y):
            # should not happen due to filtering
            y = 0.0

        cov = self._get_cov(key)

        cov_out = []
        for j, name in enumerate(self.cov_names):
            v = cov[j]
            miss = float(np.isnan(v))
            mu, sd = self.cov_fit[name]
            v = 0.0 if np.isnan(v) else float(zapply(v, mu, sd))
            cov_out.append(v)
            cov_out.append(miss)
        cov_out = torch.tensor(cov_out, dtype=torch.float32)

        if isinstance(m, torch.Tensor) and m.dtype != torch.uint8:
            m = m.to(torch.uint8)

        # label dtype
        if self.task == "cat5":
            y_t = torch.tensor(int(y), dtype=torch.long)
        else:
            # all non-cat5 tasks are binary here
            y_t = torch.tensor(float(y), dtype=torch.float32)

        return x, m, cov_out, y_t


def run():
    ap = argparse.ArgumentParser(description="Export LD-block genotype shards for LDFormer training.")
    ap.add_argument("--pfile_prefix", required=True)
    ap.add_argument("--variant_to_block_tsv", required=True)
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--blocks_tsv", default="", help="Optional blocks.tsv for deterministic block ordering.")
    ap.add_argument("--block_col", default="block_id")
    ap.add_argument("--variant_id_col", default="variant_id")
    ap.add_argument("--var_idx_col", default="var_idx", help="If present in mapping file, use this directly.")

    ap.add_argument("--pad_cutoff", default="p95")
    ap.add_argument("--shard_size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--save_float16", action="store_true")
    ap.add_argument("--write_variant_tsv", action="store_true")
    ap.add_argument("--ld_r2_tag", type=float, default=0.1, help="Metadata tag only.")
    ap.add_argument(
        "--lead_snps_tsv",
        default="",
        help="Optional lead_snps_in_cohort.tsv; if provided, keep only blocks containing lead variants.",
    )
    ap.add_argument("--phenotype_tsv", default="", help="Optional phenotype TSV for stratified extreme-label split.")
    ap.add_argument("--pheno_col", default="LDL", help="Phenotype column name used for extreme-label split.")
    ap.add_argument("--binary_low_threshold", type=float, default=100.0, help="Values < low => class 0.")
    ap.add_argument("--binary_high_threshold", type=float, default=190.0, help="Values >= high => class 1.")
    ap.add_argument("--train_frac", type=float, default=0.7)
    ap.add_argument("--val_frac_split", type=float, default=0.15)
    ap.add_argument("--test_frac", type=float, default=0.15)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    train_dir = os.path.join(args.out_dir, "train")
    val_dir = os.path.join(args.out_dir, "val")
    test_dir = os.path.join(args.out_dir, "test")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    pgen = args.pfile_prefix + ".pgen"
    pvar = args.pfile_prefix + ".pvar"
    psam = args.pfile_prefix + ".psam"
    for fp in (pgen, pvar, psam):
        if not os.path.exists(fp):
            raise FileNotFoundError(f"missing file: {fp}")

    print("[INFO] reading psam/pvar", flush=True)
    psam_df = read_psam(psam)
    pvar_df = read_pvar(pvar)
    sample_ids = list(zip(psam_df["FID"].astype(str).tolist(), psam_df["IID"].astype(str).tolist()))

    print("[INFO] mapping variants to LD blocks", flush=True)
    mapped = map_variants_to_blocks(
        pvar_df,
        args.variant_to_block_tsv,
        args.block_col,
        args.variant_id_col,
        args.var_idx_col,
    )
    if args.lead_snps_tsv:
        if not os.path.exists(args.lead_snps_tsv):
            raise FileNotFoundError(f"lead_snps_tsv not found: {args.lead_snps_tsv}")
        mapped = filter_mapped_to_lead_blocks(mapped, pvar_df, args.lead_snps_tsv)
    block_offsets, snp_indices, blocks_df = build_block_arrays(mapped, args.blocks_tsv)

    p = int(block_offsets.shape[0] - 1)
    block_n_snps = np.diff(block_offsets).astype(np.int64)
    n_max = nmax_from_cutoff(block_n_snps, args.pad_cutoff)
    print_block_qc(blocks_df, block_n_snps)
    print(
        f"[INFO] blocks={p} mapped_variants={int(snp_indices.shape[0])} "
        f"n_max({args.pad_cutoff})={n_max}",
        flush=True,
    )

    if args.phenotype_tsv:
        if not os.path.exists(args.phenotype_tsv):
            raise FileNotFoundError(f"phenotype_tsv not found: {args.phenotype_tsv}")
        train_idx, val_idx, test_idx, split_stats = stratified_extreme_split(
            sample_ids=sample_ids,
            pheno_path=args.phenotype_tsv,
            pheno_col=args.pheno_col,
            low_thr=float(args.binary_low_threshold),
            high_thr=float(args.binary_high_threshold),
            train_frac=float(args.train_frac),
            val_frac=float(args.val_frac_split),
            test_frac=float(args.test_frac),
            seed=int(args.seed),
        )
        print(
            f"[SPLIT] stratified extremes by {args.pheno_col}: "
            f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}",
            flush=True,
        )
        print(
            f"[SPLIT] class counts "
            f"train(y0={split_stats['train_neg']},y1={split_stats['train_pos']}) "
            f"val(y0={split_stats['val_neg']},y1={split_stats['val_pos']}) "
            f"test(y0={split_stats['test_neg']},y1={split_stats['test_pos']})",
            flush=True,
        )
        print(
            f"[SPLIT] excluded unmatched={split_stats['n_unmatched_pheno']} "
            f"missing={split_stats['n_missing_pheno']} middle={split_stats['n_middle_excluded']}",
            flush=True,
        )
    else:
        train_idx, val_idx = make_splits(len(sample_ids), args.seed, args.val_frac)
        test_idx = np.array([], dtype=np.int64)
        split_stats = {}
        print(f"[INFO] split train={len(train_idx)} val={len(val_idx)}", flush=True)

    reader = PgenDosageReader(pgen, len(sample_ids), pvar_df.shape[0])
    try:
        export_split(
            "train",
            train_idx,
            sample_ids,
            reader,
            snp_indices,
            block_offsets,
            n_max,
            args.shard_size,
            train_dir,
            args.save_float16,
        )
        export_split(
            "val",
            val_idx,
            sample_ids,
            reader,
            snp_indices,
            block_offsets,
            n_max,
            args.shard_size,
            val_dir,
            args.save_float16,
        )
        if len(test_idx):
            export_split(
                "test",
                test_idx,
                sample_ids,
                reader,
                snp_indices,
                block_offsets,
                n_max,
                args.shard_size,
                test_dir,
                args.save_float16,
            )
    finally:
        reader.close()

    blocks_out = os.path.join(args.out_dir, "ldblock_patches.tsv")
    blocks_df.to_csv(blocks_out, sep="\t", index=False)
    print(f"[OK] wrote {blocks_out}", flush=True)

    if args.write_variant_tsv:
        vdf = pvar_df.loc[snp_indices, ["CHROM", "POS", "ID", "REF", "ALT", "pvar_idx"]].copy()
        vdf.to_csv(os.path.join(args.out_dir, "variants_in_ldblocks.tsv.gz"), sep="\t", index=False, compression="gzip")
        print("[OK] wrote variants_in_ldblocks.tsv.gz", flush=True)

    write_ids_tsv(train_idx, sample_ids, os.path.join(args.out_dir, "train_ids.tsv"))
    write_ids_tsv(val_idx, sample_ids, os.path.join(args.out_dir, "val_ids.tsv"))
    if len(test_idx):
        write_ids_tsv(test_idx, sample_ids, os.path.join(args.out_dir, "test_ids.tsv"))

    meta = {
        "schema_version": "ldblock_geno_shards_v1",
        "pfile_prefix": args.pfile_prefix,
        "variant_to_block_tsv": args.variant_to_block_tsv,
        "blocks_tsv": args.blocks_tsv,
        "lead_snps_tsv": args.lead_snps_tsv,
        "ld_r2_tag": float(args.ld_r2_tag),
        "pad_cutoff": args.pad_cutoff,
        "P": int(p),
        "n_max": int(n_max),
        "n_samples": int(len(sample_ids)),
        "n_variants_total": int(pvar_df.shape[0]),
        "n_variants_mapped": int(snp_indices.shape[0]),
        "shard_size": int(args.shard_size),
        "seed": int(args.seed),
        "val_frac": float(args.val_frac),
        "split_mode": "stratified_extremes" if args.phenotype_tsv else "random_train_val",
        "phenotype_tsv": args.phenotype_tsv,
        "pheno_col": args.pheno_col,
        "binary_low_threshold": float(args.binary_low_threshold),
        "binary_high_threshold": float(args.binary_high_threshold),
        "train_frac": float(args.train_frac),
        "val_frac_split": float(args.val_frac_split),
        "test_frac": float(args.test_frac),
        "sample_ids": sample_ids,
        "train_idx": train_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(),
        "split_stats": split_stats,
        "patch_offsets": torch.from_numpy(block_offsets),
        "snp_indices": torch.from_numpy(snp_indices),
        "patch_n_snps": torch.from_numpy(block_n_snps),
        "sha256": {
            "pgen": sha256_file(pgen),
            "pvar": sha256_file(pvar),
            "psam": sha256_file(psam),
            "variant_to_block_tsv": sha256_file(args.variant_to_block_tsv),
        },
    }

    meta_pt = os.path.join(args.out_dir, "meta.pt")
    meta_json = os.path.join(args.out_dir, "meta.json")
    torch.save(meta, meta_pt)
    with open(meta_json, "w") as f:
        json.dump(
            {k: v for k, v in meta.items() if k not in {"patch_offsets", "snp_indices", "patch_n_snps", "sample_ids"}},
            f,
            indent=2,
        )
    print(f"[DONE] wrote {meta_pt} and {meta_json}", flush=True)


if __name__ == "__main__":
    run()
