r"""Apply the trained model to another cohort.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Sampler
from ..compat import as_model_dtype, read_plink_table, torch_load
from ..model import LDFormer


# =========================================
# Pgen reader
# =========================================
class PgenDosageReader:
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


# =========================================
# File readers
# =========================================
def read_pvar(pvar_path: str) -> pd.DataFrame:
    df = read_plink_table(pvar_path)
    df.columns = [c.lstrip("#") for c in df.columns]
    for col in ("CHROM", "POS", "ID", "REF", "ALT"):
        if col not in df.columns:
            raise ValueError(f"pvar missing column: {col}")
    df = df.reset_index(drop=True).copy()
    df["pvar_idx"] = np.arange(df.shape[0], dtype=np.int64)
    return df


def read_psam(psam_path: str) -> pd.DataFrame:
    df = read_plink_table(psam_path)
    df.columns = [c.lstrip("#") for c in df.columns]
    for col in ("FID", "IID"):
        if col not in df.columns:
            raise ValueError(f"psam missing column: {col}")
    return df


# =========================================
# Variant mapping (grid_variants → external)
# =========================================
def map_grid_to_external(grid_variants, ext_pvar):
    """
    Map training grid variants (embedded in grid_metadata.pt) to the external
    cohort pvar by CHROM:POS:REF:ALT. Detects allele flips (REF/ALT swapped);
    for those, dosage = 2 - dosage at export time.

    grid position order == training snp_indices order, so ext_snp_indices[i]
    lines up with the model's grid position i.

    Returns ext_snp_indices, flip_mask, stats dict.
    """
    chrom = [str(c).replace("chr", "") for c in grid_variants["CHROM"]]
    pos = [int(float(p)) for p in grid_variants["POS"]]
    ref = [str(r) for r in grid_variants["REF"]]
    alt = [str(a) for a in grid_variants["ALT"]]
    n = len(chrom)

    ext_c = ext_pvar[["CHROM", "POS", "REF", "ALT", "pvar_idx"]].copy()
    ext_c["CHROM"] = ext_c["CHROM"].astype(str).str.replace("^chr", "", regex=True)
    ext_c["POS"] = pd.to_numeric(ext_c["POS"], errors="coerce").astype("Int64")
    ext_key = (
        ext_c["CHROM"]
        + ":"
        + ext_c["POS"].astype(str)
        + ":"
        + ext_c["REF"].astype(str)
        + ":"
        + ext_c["ALT"].astype(str)
    )
    ext_lookup = dict(zip(ext_key.values, ext_c["pvar_idx"].values.astype(np.int64)))

    ext_snp_indices = np.full(n, -1, dtype=np.int64)
    flip_mask = np.zeros(n, dtype=bool)

    for i in range(n):
        key = f"{chrom[i]}:{pos[i]}:{ref[i]}:{alt[i]}"
        key_flip = f"{chrom[i]}:{pos[i]}:{alt[i]}:{ref[i]}"
        if key in ext_lookup:
            ext_snp_indices[i] = ext_lookup[key]
        elif key_flip in ext_lookup:
            ext_snp_indices[i] = ext_lookup[key_flip]
            flip_mask[i] = True

    matched = ext_snp_indices >= 0
    stats = {
        "n_total": int(n),
        "n_matched_exact": int((matched & ~flip_mask).sum()),
        "n_matched_flipped": int((matched & flip_mask).sum()),
        "n_missing": int((~matched).sum()),
        "match_rate": float(matched.sum() / max(1, n)),
    }
    return ext_snp_indices, flip_mask, stats


# =========================================
# Extreme-LDL sample selection
# =========================================
def identify_extreme_samples(pheno_tsv, psam_df, low_thr, high_thr,
                             neg_per_pos=0.0, balance_seed=42):
    """Return list of (psam_idx, fid, iid, label) for extreme-LDL samples.

    If neg_per_pos > 0, keep ALL positives (LDL>=high) and randomly sample
    negatives (LDL<low) down to round(neg_per_pos * n_pos), with balance_seed
    for reproducibility. neg_per_pos=0 keeps every negative (no downsampling).
    """
    ph = pd.read_csv(pheno_tsv, sep="\t", dtype=str)
    ph.columns = [c.strip() for c in ph.columns]
    ph["FID"] = ph["FID"].astype(str).str.strip()
    ph["IID"] = ph["IID"].astype(str).str.strip()
    ph["LDL"] = pd.to_numeric(ph["LDL"], errors="coerce")

    psam_lookup = {}
    for idx in range(len(psam_df)):
        fid = str(psam_df.iloc[idx]["FID"]).strip()
        iid = str(psam_df.iloc[idx]["IID"]).strip()
        psam_lookup[(fid, iid)] = idx

    samples = []
    n_low, n_high, n_mid, n_miss, n_nomatch = 0, 0, 0, 0, 0
    for _, row in ph.iterrows():
        fid = str(row["FID"]).strip()
        iid = str(row["IID"]).strip()
        ldl = row["LDL"]
        if pd.isna(ldl):
            n_miss += 1
            continue
        key = (fid, iid)
        if key not in psam_lookup:
            n_nomatch += 1
            continue
        psam_idx = psam_lookup[key]
        if ldl < low_thr:
            samples.append((psam_idx, fid, iid, 0.0))
            n_low += 1
        elif ldl >= high_thr:
            samples.append((psam_idx, fid, iid, 1.0))
            n_high += 1
        else:
            n_mid += 1

    print(
        f"[FILTER] low(<{low_thr})={n_low}  high(>={high_thr})={n_high}  "
        f"middle={n_mid}  missing={n_miss}  no_psam_match={n_nomatch}",
        flush=True,
    )

    if neg_per_pos and neg_per_pos > 0:
        pos = [s for s in samples if s[3] == 1.0]
        neg = [s for s in samples if s[3] == 0.0]
        target_neg = int(round(neg_per_pos * len(pos)))
        if len(pos) == 0:
            raise ValueError("Cannot balance: 0 positive samples.")
        if target_neg < len(neg):
            rng = np.random.default_rng(balance_seed)
            keep = sorted(rng.choice(len(neg), size=target_neg, replace=False).tolist())
            neg = [neg[i] for i in keep]
            print(f"[BALANCE] kept all {len(pos)} pos; downsampled neg "
                  f"{n_low} -> {len(neg)} (neg_per_pos={neg_per_pos}, seed={balance_seed})",
                  flush=True)
        else:
            print(f"[BALANCE] requested {target_neg} neg >= available {len(neg)}; "
                  f"keeping all negatives", flush=True)
        samples = pos + neg
        rng2 = np.random.default_rng(balance_seed + 1)
        samples = [samples[i] for i in rng2.permutation(len(samples)).tolist()]

    return samples


# =========================================
# Shard export (external cohort)
# =========================================
def export_external_shards(
    reader, samples, ext_snp_indices, flip_mask, patch_offsets, n_max, shard_size, out_dir,
    save_float16=True, read_chunk=2048,
):
    """
    Export shards matching the training block grid.

    Speed: each mapped variant is read from the pgen ONCE per sample-chunk
    (read_chunk samples), not once per 256-sample shard. read_chunk is rounded
    to a multiple of shard_size so shard files stay aligned with the dataset's
    shard_id = i // shard_size indexing. Larger read_chunk = fewer pgen reads
    (faster) but more RAM; lower it if memory is tight.
    """
    os.makedirs(out_dir, exist_ok=True)
    n = len(samples)
    P = int(patch_offsets.shape[0] - 1)
    n_shards = math.ceil(n / shard_size)

    # round read_chunk up to a multiple of shard_size (keeps global shard ids aligned)
    read_chunk = max(shard_size, (read_chunk // shard_size) * shard_size)

    psam_all = np.array([s[0] for s in samples], dtype=np.int64)
    ids_all = [(str(s[1]), str(s[2])) for s in samples]

    # Precompute grid slots to fill: (pid, j, variant_idx, flip). One entry per
    # mapped grid position, so each variant is touched exactly once per chunk.
    slots = []
    for pid in range(P):
        lo = int(patch_offsets[pid])
        hi = int(patch_offsets[pid + 1])
        take = min(hi - lo, n_max)
        for j in range(take):
            vi = int(ext_snp_indices[lo + j])
            if vi < 0:
                continue
            slots.append((pid, j, vi, bool(flip_mask[lo + j])))

    n_mapped = int((ext_snp_indices >= 0).sum())
    n_chunks = math.ceil(n / read_chunk)
    print(
        f"[EXPORT] n={n} P={P} n_max={n_max} shards={n_shards} "
        f"mapped_variants={n_mapped}/{len(ext_snp_indices)} "
        f"read_chunk={read_chunk} chunks={n_chunks} "
        f"(pgen reads = {n_mapped} x {n_chunks} = {n_mapped * n_chunks})",
        flush=True,
    )

    shard_id = 0
    for c0 in range(0, n, read_chunk):
        c1 = min(c0 + read_chunk, n)
        cs = c1 - c0
        psam_chunk = psam_all[c0:c1]

        x = np.zeros((cs, P, n_max), dtype=np.float32)
        m = np.zeros((cs, P, n_max), dtype=np.uint8)

        for pid, j, vi, flip in slots:
            d = reader.read_variant_dosage(vi)[psam_chunk]
            ok = d >= 0
            if flip and np.any(ok):
                d = d.copy()
                d[ok] = 2.0 - d[ok]
            if np.any(ok):
                x[ok, pid, j] = d[ok]
                m[ok, pid, j] = 1

        # write shard_size sub-shards from this chunk (aligned to global shard ids)
        for a in range(0, cs, shard_size):
            b = min(a + shard_size, cs)
            xt = torch.from_numpy(x[a:b].copy())
            if save_float16:
                xt = xt.half()
            mt = torch.from_numpy(m[a:b].copy())
            ids = ids_all[c0 + a : c0 + b]
            torch.save(
                {"x": xt, "m": mt, "ids": ids},
                os.path.join(out_dir, f"ext_{shard_id:04d}.pt"),
            )
            shard_id += 1

        print(
            f"[OK] chunk {c0 // read_chunk + 1}/{n_chunks} "
            f"samples {c0}:{c1} -> shards written {shard_id}/{n_shards}",
            flush=True,
        )


# =========================================
# Dataset + Sampler
# =========================================
class ExternalEvalDataset(Dataset):
    def __init__(self, shard_dir, sample_list, pheno_df, cov_names, cov_fit, shard_size):
        """
        sample_list: list of (psam_idx, fid, iid, label)
        pheno_df: DataFrame with FID, IID, and covariate columns (already numeric).
        """
        self.shard_dir = shard_dir
        self.cov_names = list(cov_names)
        self.cov_fit = cov_fit
        self.ph = pheno_df.set_index(["FID", "IID"])

        self.items = []
        for i, (_, fid, iid, label) in enumerate(sample_list):
            shard_id = i // shard_size
            within = i % shard_size
            self.items.append((shard_id, within, str(fid).strip(), str(iid).strip(), float(label)))

        self._cached_sid = None
        self._cached_shard = None

    def __len__(self):
        return len(self.items)

    def _get_shard(self, shard_id):
        if self._cached_sid != shard_id:
            path = os.path.join(self.shard_dir, f"ext_{shard_id:04d}.pt")
            self._cached_shard = torch_load(path)
            self._cached_sid = shard_id
        return self._cached_shard

    def _get_cov(self, fid, iid):
        key = (fid, iid)
        vals = []
        if key in self.ph.index:
            row = self.ph.loc[key]
            for c in self.cov_names:
                v = row.get(c, np.nan)
                if isinstance(v, pd.Series):
                    v = v.iloc[0]
                v = pd.to_numeric(v, errors="coerce")
                vals.append(float(v) if not pd.isna(v) else np.nan)
        else:
            vals = [np.nan] * len(self.cov_names)
        return np.array(vals, dtype=np.float32)

    def __getitem__(self, idx):
        shard_id, within, fid, iid, label = self.items[idx]
        shard = self._get_shard(shard_id)

        x = as_model_dtype(shard["x"][within])
        m = shard["m"][within]
        # Shards are stored as float16 to save space. Under CUDA autocast the
        # Half->Float mismatch is absorbed silently, but on CPU (or with
        # --amp off) nn.Linear raises "mat1 and mat2 must have the same
        # dtype". Cast here so the model runs on any device.
        if isinstance(x, torch.Tensor) and x.dtype != torch.float32:
            x = x.float()
        if isinstance(m, torch.Tensor) and m.dtype != torch.uint8:
            m = m.to(torch.uint8)

        cov_raw = self._get_cov(fid, iid)
        cov_out = []
        for j, name in enumerate(self.cov_names):
            v = cov_raw[j]
            miss = float(np.isnan(v))
            mu, sd = self.cov_fit[name]
            v = 0.0 if np.isnan(v) else float((v - mu) / sd)
            cov_out.append(v)
            cov_out.append(miss)
        cov_t = torch.tensor(cov_out, dtype=torch.float32)

        y_t = torch.tensor(label, dtype=torch.float32)
        return x, m, cov_t, y_t


class ShardBatchSampler(Sampler):
    def __init__(self, dataset, batch_size):
        shard_map = {}
        for i, item in enumerate(dataset.items):
            shard_map.setdefault(int(item[0]), []).append(i)
        self.shard_map = shard_map
        self.shards = sorted(shard_map.keys())
        self.batch_size = batch_size

    def __len__(self):
        return sum(
            math.ceil(len(idxs) / self.batch_size) for idxs in self.shard_map.values()
        )

    def __iter__(self):
        for sid in self.shards:
            idxs = self.shard_map[sid]
            for a in range(0, len(idxs), self.batch_size):
                batch = idxs[a : a + self.batch_size]
                if batch:
                    yield batch


# =========================================
# Evaluation
# =========================================
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def compute_confusion(y_true, y_prob, thr):
    pred = (y_prob >= thr).astype(np.int32)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    return tn, fp, fn, tp


def precision_recall_f1(tn, fp, fn, tp):
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    return prec, rec, f1, acc


@torch.no_grad()
def run_binary_eval(model, dl, device, use_amp):
    model.eval()
    ys, logits_list, losses = [], [], []
    bce = nn.BCEWithLogitsLoss()

    for x, m, cov, y in dl:
        x = x.to(device, non_blocking=True)
        m = m.to(device, non_blocking=True)
        cov = cov.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            logit = model(x, m, cov)
            loss = bce(logit, y)

        ys.append(y.cpu().numpy())
        logits_list.append(logit.cpu().numpy())
        losses.append(float(loss.item()))

    y = np.concatenate(ys).astype(np.int32)
    logit = np.concatenate(logits_list).astype(np.float64)
    prob = sigmoid(logit)

    try:
        from sklearn.metrics import roc_auc_score, average_precision_score

        auc = float(roc_auc_score(y, prob))
        auprc = float(average_precision_score(y, prob))
    except Exception:
        auc = float("nan")
        auprc = float("nan")

    brier = float(np.mean((prob - y.astype(np.float64)) ** 2))
    return y, logit, prob, float(np.mean(losses)), auc, auprc, brier


def best_threshold_by_f1(y, prob, grid=101):
    thrs = np.linspace(0, 1, grid)
    best = (-1, None, None)
    for t in thrs:
        tn, fp, fn, tp = compute_confusion(y, prob, t)
        prec, rec, f1, acc = precision_recall_f1(tn, fp, fn, tp)
        if f1 > best[0]:
            best = (f1, t, (tn, fp, fn, tp, prec, rec, acc))
    return best


# =========================================
# Save plots + tables
# =========================================
def save_plots(y, prob, out_dir):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import precision_recall_curve, roc_curve
    except Exception:
        print("[WARN] matplotlib/sklearn not available; skipping plots.", flush=True)
        return

    os.makedirs(out_dir, exist_ok=True)

    fpr, tpr, _ = roc_curve(y, prob)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC — External Cohort")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, "ext_roc.png"), dpi=150, bbox_inches="tight")
    plt.close()

    prec_arr, rec_arr, _ = precision_recall_curve(y, prob)
    plt.figure()
    plt.plot(rec_arr, prec_arr)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall — External Cohort")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(out_dir, "ext_pr.png"), dpi=150, bbox_inches="tight")
    plt.close()

    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    centers, means = [], []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (prob >= lo) & (prob < hi) if i < n_bins - 1 else (prob >= lo) & (prob <= hi)
        if mask.sum() > 0:
            centers.append(float((lo + hi) / 2))
            means.append(float(y[mask].mean()))
    if centers:
        plt.figure()
        plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
        plt.bar(centers, means, width=1 / n_bins, alpha=0.7, edgecolor="black")
        plt.xlabel("Predicted probability")
        plt.ylabel("Observed frequency")
        plt.title("Calibration — External Cohort")
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(out_dir, "ext_calibration.png"), dpi=150, bbox_inches="tight")
        plt.close()


def calibration_report(y, logit, prob):
    """
    External-validation calibration, TRIPOD style.

    Reports calibration-in-the-large (mean predicted vs
    observed), the calibration slope, and an
    intercept-only recalibration fitted on THIS cohort's
    labels -- i.e. how well the model COULD be
    calibrated here, which must be reported as
    recalibrated-in-the-external-cohort.

    The naive prior-shift formula
        shift = logit(p_ext) - logit(p_train)
    is deliberately NOT used: it assumes prevalence is
    the only difference between cohorts, which fails
    here (13.8% of variants are unmapped and the
    population differs). Fitting the offset empirically
    is robust to that.
    """
    y = np.asarray(y, dtype=np.float64)
    eps = 1e-7

    def bce(p):
        p = np.clip(p, eps, 1 - eps)
        return -float(np.mean(
            y * np.log(p) + (1 - y) * np.log(1 - p)
        ))

    out = {
        "mean_predicted": float(np.mean(prob)),
        "observed": float(np.mean(y)),
        "brier_raw": float(np.mean((prob - y) ** 2)),
        "bce_raw": bce(prob),
    }
    out["calibration_in_the_large"] = (
        out["mean_predicted"] - out["observed"]
    )

    # Newton on a single offset: minimise BCE over a in
    # sigmoid(logit + a). Convex, converges in a few
    # iterations, no extra dependency.
    a = 0.0
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-(logit + a)))
        g = float(np.mean(p - y))
        h = float(np.mean(p * (1.0 - p))) + 1e-12
        step = g / h
        a -= step
        if abs(step) < 1e-10:
            break
    p_rc = 1.0 / (1.0 + np.exp(-(logit + a)))
    out["recal_offset"] = float(a)
    out["brier_recalibrated"] = float(
        np.mean((p_rc - y) ** 2)
    )
    out["bce_recalibrated"] = bce(p_rc)

    # Calibration slope: y ~ intercept + b * logit.
    # b < 1 means predictions are over-confident.
    try:
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=1e6, max_iter=5000)
        lr.fit(logit.reshape(-1, 1), y.astype(int))
        out["calibration_slope"] = float(lr.coef_[0][0])
        out["calibration_intercept"] = float(
            lr.intercept_[0]
        )
    except Exception:
        out["calibration_slope"] = float("nan")
        out["calibration_intercept"] = float("nan")
    return out


def save_eval_tables(
    out_dir, task, ckpt, samples, y, logit, prob, loss, auc, auprc, brier, thr05, best,
    variant_stats, calib=None,
):
    os.makedirs(out_dir, exist_ok=True)

    tn, fp, fn, tp, prec, rec, f1, acc = thr05
    best_f1, best_thr, (tn2, fp2, fn2, tp2, prec2, rec2, acc2) = best

    summary = {
        "split": "external",
        "task": task,
        "ckpt": ckpt,
        "n": int(y.shape[0]),
        "n_pos": int(y.sum()),
        "n_neg": int((y == 0).sum()),
        "pos_rate": float(np.mean(y)),
        "loss": float(loss),
        "auroc": float(auc),
        "auprc": float(auprc),
        "brier_score": float(brier),
        "calibration": calib,
        "variant_mapping": variant_stats,
        "threshold_0.5": {
            "threshold": 0.5,
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        },
        "threshold_best_f1_same_split": {
            "threshold": float(best_thr),
            "accuracy": float(acc2),
            "precision": float(prec2),
            "recall": float(rec2),
            "f1": float(best_f1),
            "tn": tn2, "fp": fp2, "fn": fn2, "tp": tp2,
        },
        "probability_summary": {
            "pos_mean": float(np.mean(prob[y == 1])) if np.any(y == 1) else float("nan"),
            "neg_mean": float(np.mean(prob[y == 0])) if np.any(y == 0) else float("nan"),
            "pos_median": float(np.median(prob[y == 1])) if np.any(y == 1) else float("nan"),
            "neg_median": float(np.median(prob[y == 0])) if np.any(y == 0) else float("nan"),
        },
    }

    with open(os.path.join(out_dir, "ext_metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    thresholds = pd.DataFrame(
        [
            {
                "split": "external", "task": task, "kind": "threshold_0.5",
                "threshold": 0.5, "accuracy": float(acc), "precision": float(prec),
                "recall": float(rec), "f1": float(f1),
                "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            },
            {
                "split": "external", "task": task, "kind": "threshold_best_f1_same_split",
                "threshold": float(best_thr), "accuracy": float(acc2),
                "precision": float(prec2), "recall": float(rec2), "f1": float(best_f1),
                "tn": tn2, "fp": fp2, "fn": fn2, "tp": tp2,
            },
        ]
    )
    thresholds.to_csv(
        os.path.join(out_dir, "ext_metrics_thresholds.tsv"), sep="\t", index=False
    )

    preds = pd.DataFrame(
        {
            "row_idx": np.arange(y.shape[0], dtype=np.int64),
            "FID": [str(s[1]) for s in samples],
            "IID": [str(s[2]) for s in samples],
            "y_true": y.astype(np.float32),
            "y_logit": logit.astype(np.float32),
            "y_prob": prob.astype(np.float32),
        }
    )
    preds.to_csv(os.path.join(out_dir, "ext_predictions.tsv"), sep="\t", index=False)


# =========================================
# Main
# =========================================
def run():
    ap = argparse.ArgumentParser(description="External cohort evaluation for LDFormer.")
    ap.add_argument("--meta_pt", required=True,
                    help="Export-safe grid_metadata.pt from grid_metadata "
                         "(block layout + grid_variants + cov_fit; no patient data)")
    ap.add_argument("--ext_pfile_prefix", required=True,
                    help="External cohort pfile prefix "
                         "(from prepare_cohort --convert_to_pfile)")
    ap.add_argument("--ext_pheno_tsv", required=True,
                    help="External cohort phenotype TSV (from prepare_cohort)")
    ap.add_argument("--ckpt", required=True, help="Trained model checkpoint")
    ap.add_argument("--task", default="normal100vshigh190",
                    choices=["normal100vshigh190", "normal100vshigh160"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--shard_size", type=int, default=256)
    ap.add_argument("--read_chunk", type=int, default=2048,
                    help="Samples processed per pgen read pass during shard export. "
                         "Higher = fewer reads (faster) but more RAM. Rounded to a "
                         "multiple of shard_size.")
    ap.add_argument("--neg_per_pos", type=float, default=0.0,
                    help="Downsample negatives (LDL<100) to this ratio vs positives. "
                         "e.g. 1 = balanced 1:1, 4 = 4 neg per pos. 0 = use all negatives.")
    ap.add_argument("--balance_seed", type=int, default=42,
                    help="Seed for negative downsampling (reproducible).")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--save_float16", action="store_true", default=True)
    ap.add_argument("--skip_shard_export", action="store_true",
                    help="Skip shard export (reuse existing shards in out_dir/shards)")
    ap.add_argument("--allow_cpu", action="store_true",
                    help="Permit running the forward pass on CPU. Without this "
                         "the run stops if CUDA is unavailable, since the "
                         "model is far too large for a practical CPU run.")
    args = ap.parse_args()

    # Guard: --device defaults to cpu when CUDA is missing, which turns a
    # ~minutes GPU run into many hours. Fail loudly instead of silently
    # starting one. Shard export does NOT need CUDA (it needs pgenlib), so
    # this only gates the forward pass.
    if not args.device.startswith("cuda") and not args.allow_cpu:
        print(
            "[ERROR] CUDA is not available in this environment, so the "
            "forward pass would run on CPU.\n"
            "        The trained model is large (d_model=1024, 12 layers) "
            "and a CPU run would take hours.\n"
            "        Shards do not need CUDA — export them in the env with "
            "pgenlib, then run\n"
            "        this step with --skip_shard_export in the env you "
            "trained in.\n"
            "        To proceed on CPU anyway, pass --allow_cpu.",
            flush=True,
        )
        raise SystemExit(1)

    os.makedirs(args.out_dir, exist_ok=True)
    shard_dir = os.path.join(args.out_dir, "shards")

    if args.task == "normal100vshigh190":
        low_thr, high_thr = 100.0, 190.0
    elif args.task == "normal100vshigh160":
        low_thr, high_thr = 100.0, 160.0
    else:
        raise ValueError(f"Unknown task: {args.task}")

    # ---- 1. Load export-safe meta (block layout + grid_variants + cov_fit) ----
    print(f"[INFO] loading export-safe meta: {args.meta_pt}", flush=True)
    meta = torch_load(args.meta_pt)
    # The metadata comes from one task's export; its thresholds
    # must match the task being scored.
    meta_thr = (meta.get("binary_low_threshold"),
                meta.get("binary_high_threshold"))
    if None not in meta_thr and tuple(map(float, meta_thr)) != (
            low_thr, high_thr):
        raise SystemExit(
            f"[ERROR] {args.meta_pt} is for <{meta_thr[0]:g} vs "
            f">={meta_thr[1]:g}, but --task {args.task} is "
            f"<{low_thr:g} vs >={high_thr:g}.")
    P = int(meta["P"])
    n_max = int(meta["n_max"])
    patch_offsets = meta["patch_offsets"].numpy().astype(np.int64)

    if "grid_variants" not in meta:
        raise ValueError(
            "grid_metadata.pt has no 'grid_variants'. Re-run grid_metadata with --pvar "
            "so variant identities are embedded."
        )
    grid_variants = meta["grid_variants"]

    if "cov_fit" not in meta or "cov_names" not in meta:
        raise ValueError(
            "grid_metadata.pt has no 'cov_fit'/'cov_names'. Re-run grid_metadata with "
            "--pheno_tsv so covariate normalization is embedded."
        )
    cov_fit = {k: tuple(v) for k, v in meta["cov_fit"].items()}
    cov_names = tuple(meta["cov_names"])
    cov_dim = 2 * len(cov_names)
    n_grid = len(grid_variants["CHROM"])
    print(f"[INFO] grid: P={P} n_max={n_max} grid_positions={n_grid} cov_names={cov_names}",
          flush=True)
    for c in cov_names:
        mu, sd = cov_fit[c]
        print(f"[COV_FIT] {c}: mu={mu:.6f} sd={sd:.6f}", flush=True)

    # ---- 2. Read external pvar + psam ----
    ext_pvar_path = args.ext_pfile_prefix + ".pvar"
    ext_psam_path = args.ext_pfile_prefix + ".psam"
    ext_pgen_path = args.ext_pfile_prefix + ".pgen"
    print(f"[INFO] reading external pvar: {ext_pvar_path}", flush=True)
    ext_pvar = read_pvar(ext_pvar_path)
    ext_psam = read_psam(ext_psam_path)
    n_ext_samples = len(ext_psam)
    n_ext_variants = len(ext_pvar)
    print(f"[INFO] external cohort: {n_ext_samples} samples, {n_ext_variants} variants",
          flush=True)

    # ---- 3. Map grid variants to external cohort ----
    print("[INFO] mapping grid variants to external cohort...", flush=True)
    ext_snp_indices, flip_mask, variant_stats = map_grid_to_external(grid_variants, ext_pvar)
    print(
        f"[MAP] exact={variant_stats['n_matched_exact']}  "
        f"flipped={variant_stats['n_matched_flipped']}  "
        f"missing={variant_stats['n_missing']}  "
        f"rate={variant_stats['match_rate']:.4f}",
        flush=True,
    )
    # Recovery among the positions the model reads; variants beyond
    # n_max in a block are truncated at export and never used.
    used = np.asarray(grid_variants["within_patch_idx"]) < n_max
    n_used = int(used.sum())
    n_used_ok = int((ext_snp_indices[used] >= 0).sum())
    variant_stats["n_used"] = n_used
    variant_stats["n_used_matched"] = n_used_ok
    variant_stats["used_match_rate"] = n_used_ok / max(1, n_used)
    print(f"[MAP] model input variants: {n_used_ok}/{n_used} matched "
          f"({variant_stats['used_match_rate']:.1%})", flush=True)

    # ---- 4. Filter external samples to extreme LDL ----
    print(f"[INFO] filtering samples (task={args.task}: <{low_thr} vs >={high_thr})", flush=True)
    samples = identify_extreme_samples(
        args.ext_pheno_tsv, ext_psam, low_thr, high_thr,
        neg_per_pos=args.neg_per_pos, balance_seed=args.balance_seed,
    )
    if not samples:
        raise ValueError("No extreme-LDL samples found in external cohort!")
    n_neg = sum(1 for s in samples if s[3] == 0)
    n_pos = sum(1 for s in samples if s[3] == 1)
    print(f"[INFO] extreme samples: {len(samples)} (neg={n_neg}, pos={n_pos})", flush=True)

    # ---- 5. Export shards ----
    if not args.skip_shard_export:
        print("[INFO] exporting genotype shards...", flush=True)
        reader = PgenDosageReader(ext_pgen_path, n_ext_samples, n_ext_variants)
        try:
            export_external_shards(
                reader, samples, ext_snp_indices, flip_mask,
                patch_offsets, n_max, args.shard_size, shard_dir, args.save_float16,
                read_chunk=args.read_chunk,
            )
        finally:
            reader.close()
    else:
        print("[INFO] skipping shard export (--skip_shard_export)", flush=True)

    # ---- 6. Build dataset (cov_fit already loaded from meta) ----
    pheno_df = pd.read_csv(args.ext_pheno_tsv, sep="\t", dtype=str)
    pheno_df.columns = [c.strip() for c in pheno_df.columns]
    pheno_df["FID"] = pheno_df["FID"].astype(str).str.strip()
    pheno_df["IID"] = pheno_df["IID"].astype(str).str.strip()
    for c in list(cov_names) + ["LDL"]:
        if c in pheno_df.columns:
            pheno_df[c] = pd.to_numeric(pheno_df[c], errors="coerce")

    ds = ExternalEvalDataset(shard_dir, samples, pheno_df, cov_names, cov_fit, args.shard_size)
    print(f"[INFO] dataset: {len(ds)} samples", flush=True)

    # ---- 7. Build model ----
    print(f"[INFO] loading checkpoint: {args.ckpt}", flush=True)
    ck = torch_load(args.ckpt)
    ck_args = ck.get("args", {})
    if ck.get("grid_sha256") and meta.get("grid_sha256") and (
            ck["grid_sha256"] != meta["grid_sha256"]):
        raise SystemExit(
            f"[ERROR] {args.ckpt} and {args.meta_pt} come from "
            "different variant grids; use the pair exported together.")
    ck_task = ck_args.get("task")
    if ck_task and ck_task != args.task:
        raise SystemExit(
            f"[ERROR] {args.ckpt} was trained for {ck_task}, "
            f"but --task is {args.task}.")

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
        n_patches=P,
        n_max=n_max,
        num_outputs=1,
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
    print(
        f"[INFO] model: {tokenizer_mode} d={d_model} L={n_layers} H={n_heads} mlp={mlp_hidden}",
        flush=True,
    )

    # ---- 8. Dataloader ----
    sampler = ShardBatchSampler(ds, args.batch_size)
    dl = DataLoader(ds, batch_sampler=sampler, num_workers=0, pin_memory=False)
    use_amp = args.device.startswith("cuda") and args.amp
    print(f"[INFO] device={args.device} amp={use_amp}", flush=True)

    # ---- 9. Run evaluation ----
    print("[INFO] running forward pass on external cohort...", flush=True)
    y, logit, prob, loss, auc, auprc, brier = run_binary_eval(model, dl, args.device, use_amp)

    calib = calibration_report(y, logit, prob)
    print("\n--- calibration ---", flush=True)
    print(f"  mean predicted = {calib['mean_predicted']:.4f}", flush=True)
    print(f"  observed       = {calib['observed']:.4f}", flush=True)
    print(f"  slope          = {calib['calibration_slope']:.4f}"
          "   (1.0 = ideal)", flush=True)
    print(f"  Brier raw {calib['brier_raw']:.4f}"
          f" -> recalibrated {calib['brier_recalibrated']:.4f}", flush=True)
    print(f"  BCE   raw {calib['bce_raw']:.4f}"
          f" -> recalibrated {calib['bce_recalibrated']:.4f}", flush=True)
    print(f"  offset applied = {calib['recal_offset']:+.4f}\n", flush=True)

    # ---- 10. Metrics ----
    tn, fp, fn, tp = compute_confusion(y, prob, 0.5)
    prec, rec, f1, acc = precision_recall_f1(tn, fp, fn, tp)

    print(f"\n{'=' * 50}")
    print(f"  EXTERNAL COHORT EVALUATION ({args.task})")
    print(f"{'=' * 50}")
    print(f"N:           {y.shape[0]} (pos={int(y.sum())}, neg={int((y == 0).sum())})")
    print(f"AUROC:       {auc:.4f}")
    print(f"AUPRC:       {auprc:.4f}")
    print(f"Brier:       {brier:.4f}")
    print(f"Loss:        {loss:.4f}")
    print(f"Accuracy:    {acc:.4f}")
    print(f"Precision:   {prec:.4f}")
    print(f"Recall:      {rec:.4f}")
    print(f"F1:          {f1:.4f}")
    print(f"Pos rate:    {float(y.mean()):.4f}")
    print(f"Confusion (thr=0.5):")
    print(f"  tn={tn:6d}  fp={fp:6d}")
    print(f"  fn={fn:6d}  tp={tp:6d}")

    best_f1, best_thr, extra = best_threshold_by_f1(y, prob, grid=101)
    tn2, fp2, fn2, tp2, prec2, rec2, acc2 = extra
    print(f"\nBest F1 threshold: {best_thr:.2f}")
    print(f"F1:          {best_f1:.4f}")
    print(f"Precision:   {prec2:.4f}")
    print(f"Recall:      {rec2:.4f}")
    print(f"Accuracy:    {acc2:.4f}")
    print(f"Confusion (thr={best_thr:.2f}):")
    print(f"  tn={tn2:6d}  fp={fp2:6d}")
    print(f"  fn={fn2:6d}  tp={tp2:6d}")

    pos_prob = prob[y == 1]
    neg_prob = prob[y == 0]
    print(f"\nProbability summary:")
    print(f"  Pos mean={pos_prob.mean():.3f}  Neg mean={neg_prob.mean():.3f}")
    print(f"  Pos median={np.median(pos_prob):.3f}  Neg median={np.median(neg_prob):.3f}")
    print(f"\nModel input variants matched: "
          f"{variant_stats['n_used_matched']}/{variant_stats['n_used']} "
          f"({variant_stats['used_match_rate']:.1%})")
    print(f"Variant mapping, all grid variants: {variant_stats['match_rate']:.1%} matched "
          f"({variant_stats['n_matched_exact']}+{variant_stats['n_matched_flipped']} flip "
          f"/ {variant_stats['n_missing']} missing)")
    print(f"{'=' * 50}\n")

    # ---- 11. Save outputs ----
    save_eval_tables(
        args.out_dir, args.task, args.ckpt, samples, y, logit, prob,
        loss, auc, auprc, brier,
        (tn, fp, fn, tp, prec, rec, f1, acc),
        (best_f1, best_thr, extra),
        variant_stats, calib,
    )
    save_plots(y, prob, args.out_dir)
    print(f"[DONE] results saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    run()
