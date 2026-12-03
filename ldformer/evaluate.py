"""Binary classification metrics and evaluation."""

from __future__ import annotations

import argparse
import os, math, json
from typing import Optional
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Sampler
from .compat import as_model_dtype, torch_load
from .model import LDFormer


# -------------------------
# Dataset + Sampler
# -------------------------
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

        split_key_map = {
            "train": "train_idx",
            "val": "val_idx",
            "test": "test_idx",
        }
        if split not in split_key_map:
            raise ValueError(f"split must be one of: train, val, test. Got: {split}")
        split_key = split_key_map[split]
        if split_key not in meta:
            raise ValueError(
                f"meta.pt missing '{split_key}'. Available keys: {list(meta.keys())}"
            )
        split_idx = meta[split_key]
        split_idx = list(map(int, split_idx))

        ph = pd.read_csv(pheno_tsv, sep="\t", dtype=str)
        ph.columns = [c.lstrip("#").strip() for c in ph.columns]
        for c in ["FID","IID"]:
            if c not in ph.columns:
                raise ValueError(f"Phenotype file missing {c}. Columns={ph.columns.tolist()}")
        ph["FID"] = ph["FID"].astype(str).str.strip()
        ph["IID"] = ph["IID"].astype(str).str.strip()
        ph = ph.set_index(["FID","IID"])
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

        # filter by label validity (drops middle LDL for normal100vshigh190/160)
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
            raise ValueError(f"0 samples remain after label filtering for split={split}, task={task}.")

        # cov fit (train) or reuse (val)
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


# -------------------------
# Metrics + plots
# -------------------------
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
    rec  = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, (prec + rec))
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    return prec, rec, f1, acc


@torch.no_grad()
def run_binary_eval(model, dl, device, use_amp):
    model.eval()
    ys = []
    logits = []
    losses = []
    bce = nn.BCEWithLogitsLoss()

    for x, m, cov, y in dl:
        x = x.to(device, non_blocking=True)
        m = m.to(device, non_blocking=True)
        cov = cov.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            logit = model(x, m, cov)
            loss = bce(logit, y)

        ys.append(y.detach().cpu().numpy())
        logits.append(logit.detach().cpu().numpy())
        losses.append(float(loss.item()))

    y = np.concatenate(ys, axis=0).astype(np.int32)
    logit = np.concatenate(logits, axis=0).astype(np.float64)
    prob = sigmoid(logit)

    # AUC
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y, prob))
    except Exception:
        auc = float("nan")

    return y, logit, prob, float(np.mean(losses)), auc


def make_curves(y, prob):
    # returns (fpr,tpr,thr) and (prec,rec,thr)
    try:
        from sklearn.metrics import roc_curve, precision_recall_curve
        fpr, tpr, thr_roc = roc_curve(y, prob)
        prec, rec, thr_pr = precision_recall_curve(y, prob)
        return (fpr, tpr, thr_roc), (prec, rec, thr_pr)
    except Exception:
        return None, None


def best_threshold_by_f1(y, prob, grid=101):
    thrs = np.linspace(0, 1, grid)
    best = (-1, None, None)
    for t in thrs:
        tn, fp, fn, tp = compute_confusion(y, prob, t)
        prec, rec, f1, acc = precision_recall_f1(tn, fp, fn, tp)
        if f1 > best[0]:
            best = (f1, t, (tn, fp, fn, tp, prec, rec, acc))
    return best


def save_plots(y, prob, out_dir, split):
    os.makedirs(out_dir, exist_ok=True)
    roc, pr = make_curves(y, prob)

    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("[WARN] matplotlib not available; skipping plots.", flush=True)
        return

    if roc is not None:
        fpr, tpr, _ = roc
        plt.figure()
        plt.plot(fpr, tpr)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC")
        plt.grid(True)
        plt.savefig(os.path.join(out_dir, f"{split}_roc.png"), dpi=150, bbox_inches="tight")
        plt.close()

    if pr is not None:
        prec, rec, _ = pr
        plt.figure()
        plt.plot(rec, prec)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall")
        plt.grid(True)
        plt.savefig(os.path.join(out_dir, f"{split}_pr.png"), dpi=150, bbox_inches="tight")
        plt.close()


def save_eval_tables(
    out_dir: str,
    split: str,
    task: str,
    ckpt: str,
    y: np.ndarray,
    logit: np.ndarray,
    prob: np.ndarray,
    loss: float,
    auc: float,
    thr05: tuple,
    best: tuple,
    val_best: Optional[tuple] = None,
):
    os.makedirs(out_dir, exist_ok=True)

    tn, fp, fn, tp, prec, rec, f1, acc = thr05
    best_f1, best_thr, extra = best
    tn2, fp2, fn2, tp2, prec2, rec2, acc2 = extra

    summary = {
        "split": split,
        "task": task,
        "ckpt": ckpt,
        "n": int(y.shape[0]),
        "pos_rate": float(np.mean(y)),
        "loss": float(loss),
        "auroc": float(auc),
        "threshold_0.5": {
            "threshold": 0.5,
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "threshold_best_f1_same_split": {
            "threshold": float(best_thr),
            "accuracy": float(acc2),
            "precision": float(prec2),
            "recall": float(rec2),
            "f1": float(best_f1),
            "tn": int(tn2),
            "fp": int(fp2),
            "fn": int(fn2),
            "tp": int(tp2),
        },
        "probability_summary": {
            "pos_mean": float(np.mean(prob[y == 1])) if np.any(y == 1) else float("nan"),
            "neg_mean": float(np.mean(prob[y == 0])) if np.any(y == 0) else float("nan"),
            "pos_median": float(np.median(prob[y == 1])) if np.any(y == 1) else float("nan"),
            "neg_median": float(np.median(prob[y == 0])) if np.any(y == 0) else float("nan"),
        },
    }

    if val_best is not None:
        vthr, (vtn, vfp, vfn, vtp) = val_best
        vprec, vrec, vf1, vacc = precision_recall_f1(vtn, vfp, vfn, vtp)
        summary["threshold_val_best_f1"] = {
            "threshold": float(vthr), "accuracy": float(vacc),
            "precision": float(vprec), "recall": float(vrec),
            "f1": float(vf1), "tn": int(vtn), "fp": int(vfp),
            "fn": int(vfn), "tp": int(vtp),
        }
    summary["threshold_note"] = (
        "threshold_best_f1_same_split is chosen on this split and "
        "is optimistic; threshold_val_best_f1 is chosen on the "
        "validation split and applied here.")

    with open(os.path.join(out_dir, f"{split}_metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    thresholds = pd.DataFrame([
        {
            "split": split,
            "task": task,
            "kind": "threshold_0.5",
            "threshold": 0.5,
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        {
            "split": split,
            "task": task,
            "kind": "threshold_best_f1_same_split",
            "threshold": float(best_thr),
            "accuracy": float(acc2),
            "precision": float(prec2),
            "recall": float(rec2),
            "f1": float(best_f1),
            "tn": int(tn2),
            "fp": int(fp2),
            "fn": int(fn2),
            "tp": int(tp2),
        },
    ])
    if "threshold_val_best_f1" in summary:
        row = dict(split=split, task=task, kind="threshold_val_best_f1")
        row.update(summary["threshold_val_best_f1"])
        thresholds = pd.concat([thresholds, pd.DataFrame([row])])
    thresholds.to_csv(os.path.join(out_dir, f"{split}_metrics_thresholds.tsv"), sep="\t", index=False)

    preds = pd.DataFrame({
        "row_idx": np.arange(y.shape[0], dtype=np.int64),
        "y_true": y.astype(np.float32),
        "y_logit": logit.astype(np.float32),
        "y_prob": prob.astype(np.float32),
    })
    preds.to_csv(os.path.join(out_dir, f"{split}_predictions.tsv"), sep="\t", index=False)


# -------------------------
# Main
# -------------------------
def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--pheno_tsv", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", default="bin130",
                    choices=["bin130","bin160","bin190","normal100vshigh190","normal100vshigh160"])
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--threshold_from", default="",
                    help="Predictions TSV of the validation split; "
                         "its best-F1 threshold is applied here.")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--plots_out", default="", help="If set, saves ROC/PR plots here")
    ap.add_argument(
        "--out_dir",
        default="",
        help="If set, writes eval tables (metrics JSON/TSV + predictions TSV). Defaults to plots_out when omitted.",
    )
    args = ap.parse_args()

    meta_pt = os.path.join(args.data_dir, "meta.pt")
    if not os.path.exists(meta_pt):
        raise FileNotFoundError(f"Expected {meta_pt} in data_dir.")

    print("[INFO] Loading training module config from checkpoint...", flush=True)
    ck = torch_load(args.ckpt)
    ck_args = ck.get("args", {})

    cov_names = ("Age","Sex")
    cov_dim = 2 * len(cov_names)
    num_outputs = 5 if args.task == "cat5" else 1

    # Build datasets (use TRAIN cov_fit for normalization, then evaluate requested split)
    train_ds = FastGenoPheno(args.data_dir, "train", meta_pt, args.pheno_tsv, task=args.task, covariates=cov_names, cov_fit=None)
    eval_ds = FastGenoPheno(args.data_dir, args.split, meta_pt, args.pheno_tsv, task=args.task, covariates=cov_names, cov_fit=train_ds.cov_fit)
    print(f"[INFO] eval split={args.split} n={len(eval_ds)}", flush=True)

    # Model hyperparams: prefer ckpt args if present, else defaults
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

    # dataloader (shard-aware, no shuffle for val)
    val_sampler = ShardBatchSampler(eval_ds, batch_size=args.batch_size, shuffle=False, seed=123)
    dl_kwargs = dict(num_workers=args.num_workers, pin_memory=False, persistent_workers=(args.num_workers > 0))
    if args.num_workers > 0:
        dl_kwargs["prefetch_factor"] = 1
    val_dl = DataLoader(eval_ds, batch_sampler=val_sampler, **dl_kwargs)

    use_amp = (args.device.startswith("cuda") and args.amp)
    print(f"[INFO] device={args.device} amp={use_amp}", flush=True)
    print(f"[INFO] tokenizer_mode={tokenizer_mode} token_dim={token_dim}", flush=True)

    if args.task == "cat5":
        print("[WARN] cat5 evaluation is not implemented (binary only).", flush=True)
        return

    print(f"[INFO] Running {args.split} forward pass...", flush=True)
    y, logit, prob, loss, auc = run_binary_eval(model, val_dl, args.device, use_amp)

    tn, fp, fn, tp = compute_confusion(y, prob, 0.5)
    prec, rec, f1, acc = precision_recall_f1(tn, fp, fn, tp)

    print(f"\n=========== {args.split.upper()} ===========")
    print(f"AUC:       {auc:.4f}")
    print(f"Loss:      {loss:.4f}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"Pos rate:  {float(y.mean()):.4f}")
    print(f"Confusion (tn fp / fn tp):")
    print(f"{tn:6d} {fp:6d}")
    print(f"{fn:6d} {tp:6d}")
    print("=================================\n")

    # Threshold chosen on this split itself: the threshold-based
    # metrics are descriptive, not an independent estimate.
    best_f1, best_thr, extra = best_threshold_by_f1(y, prob, grid=101)
    val_best = None
    if args.threshold_from.strip():
        vp = pd.read_csv(args.threshold_from, sep="\t")
        _, vthr, _ = best_threshold_by_f1(
            vp["y_true"].to_numpy(), vp["y_prob"].to_numpy(), grid=101)
        val_best = (vthr, compute_confusion(y, prob, vthr))
        print(f"Validation-selected threshold: {vthr:.2f}")
    tn2, fp2, fn2, tp2, prec2, rec2, acc2 = extra
    print(f"=== BEST THRESHOLD, chosen on {args.split.upper()} ===")
    print(f"Best threshold: {best_thr:.2f}")
    print(f"F1:        {best_f1:.4f}")
    print(f"Precision: {prec2:.4f}")
    print(f"Recall:    {rec2:.4f}")
    print(f"Accuracy:  {acc2:.4f}")
    print("Confusion (tn fp / fn tp):")
    print(f"{tn2:6d} {fp2:6d}")
    print(f"{fn2:6d} {tp2:6d}")
    print("=======================================\n")

    pos = prob[y == 1]
    neg = prob[y == 0]
    print("Probability summary:")
    print(f"Pos mean={pos.mean():.3f}  Neg mean={neg.mean():.3f}")
    print(f"Pos median={np.median(pos):.3f}  Neg median={np.median(neg):.3f}")

    out_dir = args.out_dir.strip() or args.plots_out.strip()
    os.makedirs(out_dir, exist_ok=True)
    order = [i for b in val_sampler for i in b]
    pd.DataFrame([eval_ds.items[i][2] for i in order],
                 columns=["FID", "IID"]).to_csv(
        os.path.join(out_dir, f"{args.split}_pred_ids.tsv"),
        sep="\t", index=False)
    if out_dir:
        save_eval_tables(
            out_dir=out_dir,
            split=args.split,
            task=args.task,
            ckpt=args.ckpt,
            y=y,
            logit=logit,
            prob=prob,
            loss=loss,
            auc=auc,
            thr05=(tn, fp, fn, tp, prec, rec, f1, acc),
            best=(best_f1, best_thr, extra),
            val_best=val_best,
        )
        print(f"[OK] wrote tables to {out_dir}", flush=True)
    if args.plots_out.strip():
        save_plots(y, prob, args.plots_out, args.split)
        print(f"[OK] wrote plots to {args.plots_out}", flush=True)


if __name__ == "__main__":
    run()
