r"""Gradient x dosage attribution.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Sampler
from ..compat import as_model_dtype, read_plink_table, torch_load
from ..model import LDFormer


# =========================================================
# Dataset + sampler
# =========================================================
CAT_ORDER = ["Optimal", "Borderline", "Borderline High", "High", "Very High"]


CAT_TO_ID = {c: i for i, c in enumerate(CAT_ORDER)}


def zfit(col: np.ndarray):
    mu = np.nanmean(col)
    sd = np.nanstd(col) + 1e-8
    return float(mu), float(sd)


def zapply(x, mu, sd):
    return (x - mu) / sd


class ShardBatchSampler(Sampler):
    def __init__(self, dataset, batch_size: int, shuffle: bool, seed: int, drop_last: bool = False):
        self.ds = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

        shard_to_indices = {}
        for i, (sid, _, _) in enumerate(self.ds.items):
            shard_to_indices.setdefault(int(sid), []).append(i)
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


class FastGenoPheno(Dataset):
    def __init__(
        self,
        data_dir: str,
        split: str,
        meta_pt: str,
        pheno_tsv: str,
        task: str,
        covariates=("Age","Sex"),
        cov_fit=None,
    ):
        self.data_dir = data_dir
        self.split = split
        self.task = task
        self.cov_names = list(covariates)

        meta = torch_load(meta_pt)
        self.shard_size = int(meta["shard_size"])
        self.P = int(meta["P"])
        self.n_max = int(meta["n_max"])
        sample_ids = meta["sample_ids"]

        split_key_map = {"train": "train_idx", "val": "val_idx", "test": "test_idx"}
        if split not in split_key_map:
            raise ValueError(f"split must be one of: train, val, test. Got: {split}")
        split_key = split_key_map[split]
        if split_key not in meta:
            raise ValueError(f"meta.pt missing '{split_key}'. Keys: {list(meta.keys())}")
        split_idx = list(map(int, meta[split_key]))

        ph = pd.read_csv(pheno_tsv, sep="\t", dtype=str)
        ph.columns = [c.lstrip("#").strip() for c in ph.columns]
        for c in ["FID", "IID"]:
            if c not in ph.columns:
                raise ValueError(f"Phenotype file missing {c}. Columns={ph.columns.tolist()}")
        ph["FID"] = ph["FID"].astype(str).str.strip()
        ph["IID"] = ph["IID"].astype(str).str.strip()
        ph = ph.set_index(["FID", "IID"])
        self.ph = ph

        items = []
        for pos, psam_i in enumerate(split_idx):
            fid, iid = sample_ids[psam_i]
            key = (str(fid).strip(), str(iid).strip())
            if key in ph.index:
                shard_id = pos // self.shard_size
                within = pos % self.shard_size
                items.append((shard_id, within, key))

        if len(items) == 0:
            raise ValueError(f"0 samples after FID/IID join for split={split}.")

        filtered = []
        dropped = 0
        for shard_id, within, key in items:
            y = self._get_label(key)
            if isinstance(y, float) and np.isnan(y):
                dropped += 1
                continue
            filtered.append((shard_id, within, key))
        self.items = filtered
        print(f"[DATA] split={split} task={task} dropped_no_label={dropped} kept={len(self.items)}", flush=True)

        if len(self.items) == 0:
            raise ValueError(f"0 samples after label filtering for split={split}, task={task}.")

        if cov_fit is None:
            cov_mat = np.stack([self._get_cov(key) for _, _, key in self.items], axis=0)
            self.cov_fit = {}
            for j, name in enumerate(self.cov_names):
                mu, sd = zfit(cov_mat[:, j])
                self.cov_fit[name] = (mu, sd)
        else:
            self.cov_fit = cov_fit

        self._cached_sid = None
        self._cached_shard = None

    def __len__(self):
        return len(self.items)

    def _shard_path(self, shard_id: int) -> str:
        return os.path.join(self.data_dir, self.split, f"{self.split}_{shard_id:04d}.pt")

    def _get_shard(self, shard_id: int):
        if self._cached_sid != shard_id or self._cached_shard is None:
            self._cached_shard = torch.load(self._shard_path(shard_id), map_location="cpu")
            self._cached_sid = shard_id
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
        if self.task == "normal100vshigh190":
            ldl = pd.to_numeric(row.get("LDL", np.nan), errors="coerce")
            if np.isnan(ldl):
                return np.nan
            if ldl < 100:
                return 0.0
            if ldl >= 190:
                return 1.0
            return np.nan
        if self.task == "normal100vshigh160":
            ldl = pd.to_numeric(row.get("LDL", np.nan), errors="coerce")
            if np.isnan(ldl):
                return np.nan
            if ldl < 100:
                return 0.0
            if ldl >= 160:
                return 1.0
            return np.nan
        raise ValueError("task must be one of: bin130, bin160, bin190, cat5, normal100vshigh190, normal100vshigh160")

    def _get_cov(self, key):
        row = self.ph.loc[key]
        vals = []
        for c in self.cov_names:
            v = pd.to_numeric(row.get(c, np.nan), errors="coerce")
            vals.append(v)
        return np.array(vals, dtype=np.float32)

    def __getitem__(self, idx):
        shard_id, within, key = self.items[idx]
        shard = self._get_shard(int(shard_id))

        x = as_model_dtype(shard["x"][int(within)])
        m = shard["m"][int(within)]

        y = self._get_label(key)
        if isinstance(y, float) and np.isnan(y):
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

        if self.task == "cat5":
            y_t = torch.tensor(int(y), dtype=torch.long)
        else:
            y_t = torch.tensor(float(y), dtype=torch.float32)

        return x, m, cov_out, y_t


# =========================================================
# pvar / annotation helpers
# =========================================================
def read_pvar(pvar_path: str) -> pd.DataFrame:
    df = read_plink_table(pvar_path)
    df.columns = [c.lstrip("#") for c in df.columns]
    for col in ("CHROM", "POS", "ID", "REF", "ALT"):
        if col not in df.columns:
            raise ValueError(f"pvar missing required column: {col}")
    df = df.reset_index(drop=True).copy()
    df["pvar_idx"] = np.arange(df.shape[0], dtype=np.int64)
    out = df[["pvar_idx", "CHROM", "POS", "ID", "REF", "ALT"]].copy()
    out = out.rename(columns={"CHROM": "chrom", "POS": "pos", "ID": "variant_id",
                              "REF": "ref", "ALT": "alt"})
    out["chrom"] = out["chrom"].astype(str).str.replace("^chr", "", regex=True)
    out["pos"] = pd.to_numeric(out["pos"], errors="coerce").astype("Int64")
    return out


# Ensembl VEP consequence severity (most severe first).
# https://www.ensembl.org/info/genome/variation/prediction/predicted_data.html
VEP_SEVERITY = [
    "transcript_ablation",
    "splice_acceptor_variant",
    "splice_donor_variant",
    "stop_gained",
    "frameshift_variant",
    "stop_lost",
    "start_lost",
    "transcript_amplification",
    "feature_elongation",
    "inframe_insertion",
    "inframe_deletion",
    "missense_variant",
    "protein_altering_variant",
    "splice_donor_5th_base_variant",
    "splice_donor_region_variant",
    "splice_polypyrimidine_tract_variant",
    "incomplete_terminal_codon_variant",
    "start_retained_variant",
    "stop_retained_variant",
    "synonymous_variant",
    "coding_sequence_variant",
    "mature_miRNA_variant",
    "5_prime_UTR_variant",
    "3_prime_UTR_variant",
    "non_coding_transcript_exon_variant",
    "intron_variant",
    "NMD_transcript_variant",
    "non_coding_transcript_variant",
    "coding_transcript_variant",
    "upstream_gene_variant",
    "downstream_gene_variant",
    "TFBS_ablation",
    "TFBS_amplification",
    "TF_binding_site_variant",
    "regulatory_region_ablation",
    "regulatory_region_amplification",
    "feature_truncation",
    "regulatory_region_variant",
    "intergenic_variant",
]


_VEP_RANK = {c: i for i, c in enumerate(VEP_SEVERITY)}


_VEP_WORST = len(VEP_SEVERITY)


def pick_most_severe_consequence(raw: str) -> str:
    if pd.isna(raw) or not str(raw).strip():
        return ""
    terms = [t.strip() for t in str(raw).replace("|", ",").replace("&", ",").replace(";", ",").split(",") if t.strip()]
    if not terms:
        return ""
    best_rank = _VEP_WORST
    best_term = terms[0]
    for t in terms:
        r = _VEP_RANK.get(t, _VEP_WORST)
        if r < best_rank:
            best_rank = r
            best_term = t
    return best_term


def load_variant_annotation(annot_path: str) -> pd.DataFrame:
    ann = pd.read_csv(annot_path, sep="\t", dtype=str)
    ann.columns = [c.strip() for c in ann.columns]
    # Normalise column names to lowercase for robust matching.
    rename_map = {
        "Consequence": "consequence",
        "IMPACT": "impact",
        "gene_symbols_vep": "gene_symbol",
        "nearest_gene_vep": "nearest_gene",
        "nearest_gene_distance_bp_vep": "distance_to_gene",
        "gene_symbol": "gene_symbol",
        "nearest_gene": "nearest_gene",
        "distance_to_gene": "distance_to_gene",
    }
    for old_name, new_name in rename_map.items():
        if old_name in ann.columns and old_name != new_name:
            ann = ann.rename(columns={old_name: new_name})

    keep_pref = [
        "var_idx", "pvar_idx", "variant_id", "plink_id", "ID", "rsid",
        "chrom", "pos",
        "gene_symbol", "nearest_gene", "distance_to_gene",
        "consequence", "impact",
    ]
    keep_cols = [c for c in keep_pref if c in ann.columns]
    if not keep_cols:
        raise ValueError(f"Annotation file has none of expected columns: {annot_path}")
    ann = ann[keep_cols].copy()
    if "pvar_idx" in ann.columns:
        ann["pvar_idx"] = pd.to_numeric(ann["pvar_idx"], errors="coerce")
    elif "var_idx" in ann.columns:
        ann["pvar_idx"] = pd.to_numeric(ann["var_idx"], errors="coerce")
        ann = ann.drop(columns=["var_idx"])
    if "pvar_idx" in ann.columns:
        ann = ann.dropna(subset=["pvar_idx"]).copy()
        ann["pvar_idx"] = ann["pvar_idx"].astype(int)
    if "consequence" in ann.columns:
        ann["most_severe_consequence"] = ann["consequence"].apply(pick_most_severe_consequence)
        ann = ann.drop(columns=["consequence"])
    return ann


def merge_annotation(snp_df: pd.DataFrame, ann: pd.DataFrame) -> pd.DataFrame:
    out = snp_df.copy()
    if "pvar_idx" in ann.columns:
        a = ann.drop_duplicates(subset=["pvar_idx"])
        return out.merge(a, on="pvar_idx", how="left", suffixes=("", "_ann"))
    for key_in_ann, key_in_out in [("variant_id", "variant_id"),
                                   ("plink_id", "variant_id"),
                                   ("ID", "variant_id"),
                                   ("rsid", "variant_id")]:
        if key_in_ann in ann.columns:
            a = ann.drop_duplicates(subset=[key_in_ann]).rename(columns={key_in_ann: key_in_out})
            return out.merge(a, on=key_in_out, how="left", suffixes=("", "_ann"))
    return out


# =========================================================
# Concentration stats
# =========================================================
def concentration_stats(norm_importance: np.ndarray) -> Dict[str, float]:
    p = norm_importance[norm_importance > 0]
    if p.size == 0:
        return {
            "top1_share": float("nan"),
            "top5_share": float("nan"),
            "top10_share": float("nan"),
            "effective_snp_count": float("nan"),
            "entropy_norm": float("nan"),
        }
    ps = np.sort(p)[::-1]
    ent = -float(np.sum(p * np.log(p + 1e-15)))
    ent_norm = ent / math.log(len(p)) if len(p) > 1 else 0.0
    return {
        "top1_share": float(ps[:1].sum()),
        "top5_share": float(ps[:5].sum()),
        "top10_share": float(ps[:10].sum()),
        "effective_snp_count": float(1.0 / np.sum(p * p)),
        "entropy_norm": float(ent_norm),
    }


# =========================================================
# Attribution loop
# =========================================================
def run_attribution(
    model: nn.Module,
    dl: DataLoader,
    device: str,
    task: str,
    class_filter: str,
    max_batches: Optional[int],
    log_every: int,
) -> Dict[str, np.ndarray]:
    """
    Computes gradient*input attribution on the (B, P, n_max) dosage grid.

    Accumulators are (P, n_max) float64 tensors. Returns numpy arrays.
    """
    if task == "cat5":
        raise ValueError("cat5 not supported for gradient attribution.")

    model.eval()  # eval mode (no dropout) but we still need grads w.r.t. input
    # Disable autograd on params to save memory and speed up.
    for p in model.parameters():
        p.requires_grad_(False)

    accum_abs_gxi = None        # sum_i |grad_i * x_i| * mask_i
    accum_abs_grad = None       # sum_i |grad_i| * mask_i
    accum_signed_grad = None    # sum_i grad_i * mask_i  (direction)
    accum_x = None              # sum_i x_i * mask_i     (observed dosage)
    accum_obs_count = None      # sum_i mask_i (count of observations)
    n_kept = 0
    n_pos = 0
    n_neg = 0

    logits_all: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []

    for it, (x, m, cov, y) in enumerate(dl):
        if max_batches is not None and it >= int(max_batches):
            break

        x = x.to(device, non_blocking=True).float()
        m = m.to(device, non_blocking=True)
        cov = cov.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        x.requires_grad_(True)

        logit = model(x, m, cov)  # binary: (B,)
        # Per-sample d(logit_i)/d(x_i) — using sum() gives independent grads
        # because each output depends only on its own row in the batch.
        grad = torch.autograd.grad(logit.sum(), x, retain_graph=False, create_graph=False)[0]

        with torch.no_grad():
            obs = (m > 0).to(dtype=x.dtype)  # (B, P, N)

            # which samples to keep for accumulation
            if class_filter == "pos":
                keep = (y >= 0.5)
            elif class_filter == "neg":
                keep = (y < 0.5)
            else:
                keep = torch.ones_like(y, dtype=torch.bool)
            if not keep.any():
                continue

            ksel = keep.view(-1, 1, 1).to(dtype=x.dtype)

            abs_grad = grad.abs() * obs
            abs_gxi = (grad * x).abs() * obs
            obs_count = obs

            if accum_abs_gxi is None:
                P_dim = x.shape[1]
                N_dim = x.shape[2]
                accum_abs_gxi = torch.zeros((P_dim, N_dim), dtype=torch.float64, device=device)
                accum_abs_grad = torch.zeros((P_dim, N_dim), dtype=torch.float64, device=device)
                accum_signed_grad = torch.zeros((P_dim, N_dim), dtype=torch.float64, device=device)
                accum_x = torch.zeros((P_dim, N_dim), dtype=torch.float64, device=device)
                accum_obs_count = torch.zeros((P_dim, N_dim), dtype=torch.float64, device=device)

            accum_abs_gxi += (abs_gxi * ksel).sum(dim=0).double()
            accum_abs_grad += (abs_grad * ksel).sum(dim=0).double()
            accum_signed_grad += (grad * obs * ksel).sum(dim=0).double()
            accum_x += (x * obs * ksel).sum(dim=0).double()
            accum_obs_count += (obs_count * ksel).sum(dim=0).double()

            n_kept_batch = int(keep.sum().item())
            n_kept += n_kept_batch
            n_pos += int(((y >= 0.5) & keep).sum().item())
            n_neg += int(((y < 0.5) & keep).sum().item())

            logits_all.append(logit.detach().float().cpu().numpy())
            labels_all.append(y.detach().float().cpu().numpy())

        if (it + 1) % max(1, log_every) == 0:
            print(f"[ATTR] batch {it+1} kept_so_far={n_kept} (pos={n_pos} neg={n_neg})", flush=True)

    if accum_abs_gxi is None:
        raise RuntimeError("No batches were processed for attribution.")

    return {
        "abs_gxi": accum_abs_gxi.cpu().numpy(),
        "abs_grad": accum_abs_grad.cpu().numpy(),
        "signed_grad": accum_signed_grad.cpu().numpy(),
        "x_sum": accum_x.cpu().numpy(),
        "obs_count": accum_obs_count.cpu().numpy(),
        "n_kept": int(n_kept),
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
        "logits": np.concatenate(logits_all, axis=0) if logits_all else np.array([]),
        "labels": np.concatenate(labels_all, axis=0) if labels_all else np.array([]),
    }


# =========================================================
# Main
# =========================================================
def run() -> None:
    ap = argparse.ArgumentParser(description="Gradient-based SNP attribution for LDFormer.")
    ap.add_argument("--data_dir", required=True,
                    help="Directory containing meta.pt, train/, val/, test/ shards.")
    ap.add_argument("--pheno_tsv", required=True,
                    help="Phenotype TSV used for training/eval (e.g. LDL_per_individual_with_covariates.tsv).")
    ap.add_argument("--ckpt", required=True, help="Trained checkpoint (best.pt from run G).")
    ap.add_argument("--pfile_prefix", required=True,
                    help="PLINK2 pfile prefix used during export (for pvar -> chrom/pos/ref/alt).")
    ap.add_argument("--task", default="normal100vshigh190",
                    choices=["bin130", "bin160", "bin190",
                             "normal100vshigh190", "normal100vshigh160"])
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--batch_size", type=int, default=32,
                    help="Smaller than eval; attribution needs autograd memory.")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_batches", type=int, default=0,
                    help="If > 0, cap attribution loop to N batches (for fast iteration).")
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--class_filter", default="all", choices=["all", "pos", "neg"],
                    help="Restrict attribution to one class (e.g. 'pos' to find drivers of high LDL).")
    ap.add_argument("--top_k", type=int, default=200,
                    help="Number of SNPs to include in summary top-K table.")
    ap.add_argument("--variant_annotation_tsv", default="",
                    help="Optional VEP-like annotation table (e.g. variants_annotated.tsv).")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--run_name", default="",
                    help="Optional label written into outputs.")
    ap.add_argument("--save_grid_npz", action="store_true",
                    help="Also save raw (P, n_max) accumulators as a .npz for downstream re-aggregation.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ---- load meta + ckpt config ----
    meta_pt = os.path.join(args.data_dir, "meta.pt")
    if not os.path.exists(meta_pt):
        raise FileNotFoundError(f"Expected {meta_pt} in data_dir.")
    meta = torch_load(meta_pt)
    patch_offsets = np.asarray(meta["patch_offsets"], dtype=np.int64)
    snp_indices = np.asarray(meta["snp_indices"], dtype=np.int64)
    patch_n_snps = np.asarray(meta["patch_n_snps"], dtype=np.int64)
    P_meta = int(meta["P"])
    n_max_meta = int(meta["n_max"])
    print(f"[META] P={P_meta} n_max={n_max_meta} mapped_variants={int(snp_indices.shape[0])}", flush=True)

    print(f"[CKPT] loading {args.ckpt}", flush=True)
    ck = torch_load(args.ckpt)
    ck_args = ck.get("args", {}) if isinstance(ck.get("args", {}), dict) else {}

    # ---- datasets ----
    cov_names = ("Age","Sex")
    cov_dim = 2 * len(cov_names)
    num_outputs = 1  # binary

    train_ds = FastGenoPheno(args.data_dir, "train", meta_pt, args.pheno_tsv,
                             task=args.task, covariates=cov_names, cov_fit=None)
    eval_ds = FastGenoPheno(args.data_dir, args.split, meta_pt, args.pheno_tsv,
                            task=args.task, covariates=cov_names, cov_fit=train_ds.cov_fit)
    print(f"[INFO] eval split={args.split} n={len(eval_ds)} task={args.task}", flush=True)

    if eval_ds.P != P_meta or eval_ds.n_max != n_max_meta:
        raise ValueError(
            f"dataset P/n_max mismatch with meta: ds=({eval_ds.P},{eval_ds.n_max}) "
            f"meta=({P_meta},{n_max_meta})"
        )

    # ---- build model from ckpt args (fall back to defaults if missing) ----
    d_model = int(ck_args.get("d_model", 256))
    n_heads = int(ck_args.get("n_heads", 8))
    n_layers = int(ck_args.get("n_layers", 6))
    n_registers = int(ck_args.get("n_registers", 4))
    mlp_hidden = int(ck_args.get("mlp_hidden", 1024))
    proj_dropout = float(ck_args.get("proj_dropout", 0.1))
    tr_dropout = float(ck_args.get("tr_dropout", 0.1))
    tokenizer_mode = str(ck_args.get("tokenizer_mode", "linear"))
    token_dim = int(ck_args.get("token_dim", 64))

    model = LDFormer(
        n_patches=eval_ds.P,
        n_max=eval_ds.n_max,
        num_outputs=num_outputs,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        n_registers=n_registers,
        proj_dropout=proj_dropout,
        tr_dropout=tr_dropout,
        mlp_hidden=mlp_hidden,
        tokenizer_mode=tokenizer_mode,
        token_dim=token_dim,
        cov_dim=cov_dim,
    ).to(args.device)
    model.load_state_dict(ck["model"], strict=True)
    print(f"[MODEL] d_model={d_model} layers={n_layers} heads={n_heads} mlp={mlp_hidden} "
          f"tokenizer={tokenizer_mode} token_dim={token_dim}", flush=True)

    # ---- dataloader ----
    sampler = ShardBatchSampler(eval_ds, batch_size=args.batch_size, shuffle=False, seed=args.seed)
    dl_kwargs = dict(num_workers=args.num_workers, pin_memory=False,
                     persistent_workers=(args.num_workers > 0))
    if args.num_workers > 0:
        dl_kwargs["prefetch_factor"] = 1
    dl = DataLoader(eval_ds, batch_sampler=sampler, **dl_kwargs)

    # ---- run attribution ----
    max_batches = int(args.max_batches) if int(args.max_batches) > 0 else None
    print(f"[ATTR] class_filter={args.class_filter} max_batches={max_batches}", flush=True)
    res = run_attribution(
        model=model,
        dl=dl,
        device=args.device,
        task=args.task,
        class_filter=args.class_filter,
        max_batches=max_batches,
        log_every=int(args.log_every),
    )

    # ---- AUROC on the same forward pass (sanity check that ckpt loaded right) ----
    auroc = float("nan")
    try:
        from sklearn.metrics import roc_auc_score
        if res["labels"].size > 0 and len(np.unique(res["labels"])) >= 2:
            prob = 1.0 / (1.0 + np.exp(-res["logits"].astype(np.float64)))
            auroc = float(roc_auc_score(res["labels"].astype(int), prob))
    except Exception as e:
        print(f"[WARN] AUROC computation failed: {e}", flush=True)

    abs_gxi = res["abs_gxi"]            # (P, n_max)
    abs_grad = res["abs_grad"]
    signed_grad = res["signed_grad"]
    x_sum = res["x_sum"]
    obs_count = res["obs_count"]

    P_dim, N_dim = abs_gxi.shape
    n_kept = max(1, int(res["n_kept"]))

    # Mean-per-observation quantities (only where SNP was observed across kept samples).
    safe_obs = np.where(obs_count > 0, obs_count, 1.0)
    mean_abs_gxi = abs_gxi / safe_obs
    mean_abs_grad = abs_grad / safe_obs
    mean_signed_grad = signed_grad / safe_obs
    mean_x = x_sum / safe_obs

    # ---- map (pid, j) -> pvar_idx via meta ----
    pvar_path = args.pfile_prefix + ".pvar"
    if not os.path.exists(pvar_path):
        raise FileNotFoundError(pvar_path)
    pvar = read_pvar(pvar_path)

    rows = []
    for pid in range(P_dim):
        lo = int(patch_offsets[pid])
        hi = int(patch_offsets[pid + 1])
        n_in_block = int(min(hi - lo, N_dim))
        for j in range(n_in_block):
            pvi = int(snp_indices[lo + j])
            rows.append((pid, j, pvi))
    grid = pd.DataFrame(rows, columns=["patch_id", "within_block_idx", "pvar_idx"])
    print(f"[MAP] mapped grid cells with assigned pvar_idx: {len(grid)} "
          f"(of {P_dim * N_dim} grid slots; padding excluded)", flush=True)

    # Pull the matching values from the (P, n_max) accumulators.
    pid_arr = grid["patch_id"].to_numpy()
    j_arr = grid["within_block_idx"].to_numpy()

    snp_df = grid.copy()
    snp_df["importance_raw"] = abs_gxi[pid_arr, j_arr]      # sum |grad * x| over kept samples
    snp_df["importance_sum_abs_grad"] = abs_grad[pid_arr, j_arr]
    snp_df["mean_abs_gxi"] = mean_abs_gxi[pid_arr, j_arr]
    snp_df["mean_abs_grad"] = mean_abs_grad[pid_arr, j_arr]
    snp_df["mean_signed_grad"] = mean_signed_grad[pid_arr, j_arr]
    snp_df["mean_dosage"] = mean_x[pid_arr, j_arr]
    snp_df["n_observed"] = obs_count[pid_arr, j_arr].astype(np.int64)
    snp_df["direction"] = np.sign(snp_df["mean_signed_grad"].to_numpy())

    s = float(snp_df["importance_raw"].sum())
    snp_df["importance_norm"] = (snp_df["importance_raw"] / s) if s > 0 else 0.0
    snp_df = snp_df.sort_values("importance_raw", ascending=False).reset_index(drop=True)
    snp_df["rank"] = np.arange(1, len(snp_df) + 1, dtype=np.int64)

    # join pvar metadata
    snp_df = snp_df.merge(pvar, on="pvar_idx", how="left")

    # optional annotation
    if args.variant_annotation_tsv:
        if not os.path.exists(args.variant_annotation_tsv):
            raise FileNotFoundError(args.variant_annotation_tsv)
        print(f"[INFO] loading annotation table: {args.variant_annotation_tsv}", flush=True)
        ann = load_variant_annotation(args.variant_annotation_tsv)
        snp_df = merge_annotation(snp_df, ann)

    # ---- block-level aggregation ----
    block_rows = []
    for pid in range(P_dim):
        lo = int(patch_offsets[pid])
        hi = int(patch_offsets[pid + 1])
        n_in_block = int(min(hi - lo, N_dim))
        if n_in_block == 0:
            continue
        sub_abs_gxi = abs_gxi[pid, :n_in_block]
        sub_obs = obs_count[pid, :n_in_block]
        sub_signed = signed_grad[pid, :n_in_block]
        sub_x = x_sum[pid, :n_in_block]
        block_rows.append({
            "patch_id": int(pid),
            "n_snps_in_block": int(n_in_block),
            "block_importance_raw": float(sub_abs_gxi.sum()),
            "block_mean_abs_gxi_per_snp": float(sub_abs_gxi.sum() / max(1, n_in_block)),
            "block_total_obs": float(sub_obs.sum()),
            "block_mean_signed_grad": float(
                (sub_signed.sum() / max(1.0, sub_obs.sum()))
                if sub_obs.sum() > 0 else 0.0
            ),
            "block_mean_dosage": float(
                (sub_x.sum() / max(1.0, sub_obs.sum()))
                if sub_obs.sum() > 0 else 0.0
            ),
        })
    block_df = pd.DataFrame(block_rows)
    bs = float(block_df["block_importance_raw"].sum())
    block_df["block_importance_norm"] = (block_df["block_importance_raw"] / bs) if bs > 0 else 0.0
    block_df = block_df.sort_values("block_importance_raw", ascending=False).reset_index(drop=True)
    block_df["block_rank"] = np.arange(1, len(block_df) + 1, dtype=np.int64)

    # Attach a representative chr / pos range for each block (from ldblock_patches.tsv if present).
    patches_tsv = os.path.join(args.data_dir, "ldblock_patches.tsv")
    if os.path.exists(patches_tsv):
        patches = pd.read_csv(patches_tsv, sep="\t")
        if "patch_id" in patches.columns:
            keep = [c for c in ["patch_id", "block_id", "chrom_min", "pos_min", "pos_max", "n_snps"]
                    if c in patches.columns]
            block_df = block_df.merge(patches[keep], on="patch_id", how="left")

    # ---- concentration stats ----
    conc = concentration_stats(snp_df["importance_norm"].to_numpy(dtype=np.float64))
    conc_row = {
        "run_name": args.run_name or os.path.basename(os.path.dirname(args.ckpt)),
        "split": args.split,
        "task": args.task,
        "class_filter": args.class_filter,
        "n_samples_used": int(res["n_kept"]),
        "n_pos_used": int(res["n_pos"]),
        "n_neg_used": int(res["n_neg"]),
        "auroc_attrib_subset": auroc,
        "top1_share": conc["top1_share"],
        "top5_share": conc["top5_share"],
        "top10_share": conc["top10_share"],
        "effective_snp_count": conc["effective_snp_count"],
        "entropy_norm": conc["entropy_norm"],
        "n_snps_mapped": int(len(snp_df)),
        "n_blocks_mapped": int(len(block_df)),
    }

    # ---- write outputs ----
    snp_out = os.path.join(args.out_dir, "snp_importance.tsv")
    snp_df.to_csv(snp_out, sep="\t", index=False)
    print(f"[OK] wrote {snp_out}  rows={len(snp_df)}", flush=True)

    top_out = os.path.join(args.out_dir, f"snp_importance.top{int(args.top_k)}.tsv")
    snp_df.head(int(args.top_k)).to_csv(top_out, sep="\t", index=False)
    print(f"[OK] wrote {top_out}", flush=True)

    block_out = os.path.join(args.out_dir, "block_importance.tsv")
    block_df.to_csv(block_out, sep="\t", index=False)
    print(f"[OK] wrote {block_out}  rows={len(block_df)}", flush=True)

    conc_out = os.path.join(args.out_dir, "run_signal_concentration.tsv")
    pd.DataFrame([conc_row]).to_csv(conc_out, sep="\t", index=False)
    print(f"[OK] wrote {conc_out}", flush=True)

    meta_out = os.path.join(args.out_dir, "attribution_meta.json")
    with open(meta_out, "w") as f:
        json.dump(
            {
                "run_name": conc_row["run_name"],
                "ckpt": os.path.abspath(args.ckpt),
                "data_dir": os.path.abspath(args.data_dir),
                "pfile_prefix": args.pfile_prefix,
                "pheno_tsv": os.path.abspath(args.pheno_tsv),
                "variant_annotation_tsv": (
                    os.path.abspath(args.variant_annotation_tsv) if args.variant_annotation_tsv else ""
                ),
                "task": args.task,
                "split": args.split,
                "class_filter": args.class_filter,
                "batch_size": int(args.batch_size),
                "max_batches": int(args.max_batches),
                "n_samples_used": int(res["n_kept"]),
                "n_pos_used": int(res["n_pos"]),
                "n_neg_used": int(res["n_neg"]),
                "auroc_attrib_subset": auroc,
                "model": {
                    "d_model": d_model,
                    "n_heads": n_heads,
                    "n_layers": n_layers,
                    "n_registers": n_registers,
                    "mlp_hidden": mlp_hidden,
                    "tokenizer_mode": tokenizer_mode,
                    "token_dim": token_dim,
                    "P": int(eval_ds.P),
                    "n_max": int(eval_ds.n_max),
                },
                "concentration": conc,
            },
            f,
            indent=2,
        )
    print(f"[OK] wrote {meta_out}", flush=True)

    if args.save_grid_npz:
        npz_out = os.path.join(args.out_dir, "attribution_grid.npz")
        np.savez_compressed(
            npz_out,
            abs_gxi=abs_gxi.astype(np.float32),
            abs_grad=abs_grad.astype(np.float32),
            signed_grad=signed_grad.astype(np.float32),
            x_sum=x_sum.astype(np.float32),
            obs_count=obs_count.astype(np.float32),
            patch_offsets=patch_offsets,
            snp_indices=snp_indices,
        )
        print(f"[OK] wrote {npz_out}", flush=True)

    print("[DONE] attribution complete.", flush=True)
    print(f"  AUROC (attrib subset): {auroc:.4f}" if not math.isnan(auroc) else "  AUROC: nan")
    print(f"  top1_share={conc['top1_share']:.4f}  top10_share={conc['top10_share']:.4f}  "
          f"effective_snp_count={conc['effective_snp_count']:.1f}")


if __name__ == "__main__":
    run()
