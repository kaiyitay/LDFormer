r"""Training and checkpoint selection for LDFormer.

Linear warmup, then a constant (or optionally cosine) learning
rate, for a fixed number of epochs. The checkpoint with the
highest validation AUROC is kept.
"""

from __future__ import annotations

import argparse
import os, math, time, csv
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Sampler

from .model import LDFormer
from .compat import torch_load
from .dataset import (
    FastGenoPheno,
    ShardBatchSampler,
    _balance_train_and_make_val_rest,
    _count_binary_items,
    _parse_item,
    _refit_cov_from_items,
    _subsample_items,
    zapply,
    zfit,
)


# -------------------------
# Metrics (binary)
# -------------------------
@torch.no_grad()
def eval_binary_full(model, dl, device, use_amp):
    model.eval()
    ys, ps = [], []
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

        losses.append(loss.item())
        ys.append(y.detach().cpu())
        ps.append(logit.detach().cpu())

    y = torch.cat(ys).numpy()
    logit = torch.cat(ps).numpy()
    prob = 1 / (1 + np.exp(-logit))

    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(y, prob))
    except Exception:
        auc = float("nan")

    return {"loss": float(np.mean(losses)), "auc": auc}


# -------------------------
# Main
# -------------------------
def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)   # contains train/, val/, meta.pt
    ap.add_argument("--pheno_tsv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--run_name", default="", help="If set, outputs go to out_dir/run_name/")

    ap.add_argument("--task", default="bin130",
                    choices=["bin130","bin160","bin190","normal100vshigh190","normal100vshigh160"])

    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--adam_beta1", type=float, default=0.9)
    ap.add_argument("--adam_beta2", type=float, default=0.999)
    ap.add_argument("--adam_eps", type=float, default=1e-8)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=0)

    ap.add_argument("--accum_steps", type=int, default=1, help="Gradient accumulation steps")
    ap.add_argument("--clip_norm", type=float, default=10.0, help="Global grad clip L2 norm (0 to disable)")

    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--n_registers", type=int, default=4)
    ap.add_argument("--mlp_hidden", type=int, default=1024)
    ap.add_argument("--proj_dropout", type=float, default=0.1)
    ap.add_argument("--tr_dropout", type=float, default=0.1)
    ap.add_argument("--tokenizer_mode",
                    choices=["linear", "hierarchical", "mean"],
                    default="linear")
    ap.add_argument("--no_cross_block", action="store_true",
                    help="Ablation: replace self-attention with a "
                         "per-token MLP so no information crosses "
                         "LD blocks; readout becomes the mean of "
                         "block tokens.")
    ap.add_argument("--arch", choices=["vit", "mlp"], default="vit",
                    help="Ablation: 'mlp' ignores block structure "
                         "entirely and runs a dense network on the "
                         "flattened dosage matrix.")
    ap.add_argument("--token_dim", type=int, default=64, help="Internal SNP token dim for hierarchical tokenizer")

    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)

    # resume + logging
    ap.add_argument("--resume", action="store_true", help="Resume from out_dir/latest.pt if exists, else best.pt")
    ap.add_argument("--log_every", type=int, default=50, help="Print progress every N train batches")
    ap.add_argument("--save_every_epochs", type=int, default=1, help="Save latest checkpoint every N epochs")

    # research mode
    ap.add_argument("--mode", choices=["research","full"], default="full")
    ap.add_argument("--train_fraction", type=float, default=None)
    ap.add_argument("--val_fraction", type=float, default=None)
    ap.add_argument("--max_train_steps", type=int, default=None, help="If set, stop epoch early after N steps")
    ap.add_argument("--warmup_epochs", type=float, default=None)
    ap.add_argument("--warmup_steps", type=int, default=0, help="Step-based warmup. Overrides warmup_epochs if > 0.")
    ap.add_argument("--lr_schedule", choices=["constant", "cosine"], default="constant")
    ap.add_argument("--min_lr_ratio", type=float, default=0.0, help="For cosine schedule: min_lr = lr * min_lr_ratio")
    ap.add_argument("--balance_train_1to1", action="store_true", help="Binary tasks only: downsample train to 1:1.")
    ap.add_argument("--val_is_rest", action="store_true", help="With --balance_train_1to1, set val to all leftover labeled samples.")
    ap.add_argument("--use_pos_weight_dynamic", action="store_true", help="Binary tasks only: BCE pos_weight = n_neg / n_pos from train labels.")

    args = ap.parse_args()

    # output folder
    out_dir = args.out_dir
    if args.run_name.strip() != "":
        out_dir = os.path.join(out_dir, args.run_name)
    os.makedirs(out_dir, exist_ok=True)

    print(f"[RUN] mode={args.mode} run_name={args.run_name if args.run_name else '(none)'}", flush=True)
    print(f"[RUN] outputs -> {out_dir}", flush=True)

    # ---- Research presets (only if user didn't override) ----
    if args.mode == "research":
        if args.epochs is None:
            args.epochs = 8
        if args.accum_steps is None:
            args.accum_steps = 1
        if args.train_fraction is None:
            args.train_fraction = 0.2
        if args.val_fraction is None:
            args.val_fraction = 0.5
        if args.warmup_epochs is None:
            args.warmup_epochs = 0.0
        print("[MODE] Research presets applied:", flush=True)
        print(f"  epochs={args.epochs} accum_steps={args.accum_steps} train_fraction={args.train_fraction} val_fraction={args.val_fraction} warmup_epochs={args.warmup_epochs}", flush=True)

    # defaults for full mode / unspecified
    if args.train_fraction is None:
        args.train_fraction = 1.0
    if args.val_fraction is None:
        args.val_fraction = 1.0
    if args.warmup_epochs is None:
        args.warmup_epochs = 0.0

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True

    meta_pt = os.path.join(args.data_dir, "meta.pt")
    if not os.path.exists(meta_pt):
        raise FileNotFoundError(f"Expected {meta_pt} (created by 08 exporter).")

    cov_names = ("Age","Sex")

    train_ds = FastGenoPheno(
        args.data_dir, "train", meta_pt, args.pheno_tsv,
        task=args.task, covariates=cov_names, cov_fit=None
    )
    val_ds = FastGenoPheno(
        args.data_dir, "val", meta_pt, args.pheno_tsv,
        task=args.task, covariates=cov_names, cov_fit=train_ds.cov_fit
    )

    if args.balance_train_1to1:
        if args.task == "cat5":
            raise ValueError("--balance_train_1to1 is only for binary tasks.")
        if args.val_is_rest:
            _balance_train_and_make_val_rest(train_ds, val_ds, args.seed + 789)
        else:
            # balance train split only; keep val split unchanged
            all_train = list(train_ds.items)
            pos, neg = [], []
            for item in all_train:
                _, _, _, key = _parse_item(item)
                y = train_ds._get_label(key)
                if int(float(y) >= 0.5) == 1:
                    pos.append(item)
                else:
                    neg.append(item)
            n = min(len(pos), len(neg))
            rng = np.random.default_rng(args.seed + 789)
            pos_idx = rng.choice(len(pos), size=n, replace=False)
            neg_idx = rng.choice(len(neg), size=n, replace=False)
            train_ds.items = [pos[i] for i in np.sort(pos_idx).tolist()] + [neg[i] for i in np.sort(neg_idx).tolist()]
            rng.shuffle(train_ds.items)
            _refit_cov_from_items(train_ds, val_ds)
            tr0, tr1 = _count_binary_items(train_ds)
            va0, va1 = _count_binary_items(val_ds)
            print(
                f"[BALANCE] train 1:1 only -> train_n={len(train_ds)} (y0={tr0}, y1={tr1}) | "
                f"val_n={len(val_ds)} (y0={va0}, y1={va1})",
                flush=True,
            )

    # subsample AFTER join/label filtering
    train_ds = _subsample_items(train_ds, args.train_fraction, args.seed + 123)
    val_ds   = _subsample_items(val_ds,   args.val_fraction,   args.seed + 456)
    print(f"[DATA] after subsample: train_n={len(train_ds)} val_n={len(val_ds)}", flush=True)

    cov_dim = 2 * len(cov_names)
    num_outputs = 5 if args.task == "cat5" else 1

    model = LDFormer(
        n_patches=train_ds.P,
        n_max=train_ds.n_max,
        num_outputs=num_outputs,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        n_registers=args.n_registers,
        proj_dropout=args.proj_dropout,
        tr_dropout=args.tr_dropout,
        mlp_hidden=args.mlp_hidden,
        tokenizer_mode=args.tokenizer_mode,
        no_cross_block=bool(args.no_cross_block),
        arch=args.arch,
        token_dim=args.token_dim,
        cov_dim=cov_dim,
    ).to(args.device)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )

    if args.task == "cat5":
        loss_fn = nn.CrossEntropyLoss()
    else:
        if args.use_pos_weight_dynamic:
            tr0, tr1 = _count_binary_items(train_ds)
            if tr1 <= 0:
                raise ValueError("Cannot compute dynamic pos_weight: train positive class count is 0.")
            pos_weight = float(tr0) / float(max(1, tr1))
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=args.device, dtype=torch.float32))
            print(f"[INFO] dynamic pos_weight enabled: n_neg={tr0} n_pos={tr1} pos_weight={pos_weight:.4f}", flush=True)
        else:
            loss_fn = nn.BCEWithLogitsLoss()

    use_amp = (args.device.startswith("cuda") and args.amp)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # shard-aware batching
    train_sampler = ShardBatchSampler(train_ds, batch_size=args.batch_size, shuffle=True, seed=args.seed)
    val_sampler   = ShardBatchSampler(val_ds,   batch_size=args.batch_size, shuffle=False, seed=args.seed)

    dl_kwargs = dict(
        num_workers=args.num_workers,
        pin_memory=False,
        persistent_workers=(args.num_workers > 0),
    )
    if args.num_workers > 0:
        dl_kwargs["prefetch_factor"] = 1

    train_dl = DataLoader(train_ds, batch_sampler=train_sampler, **dl_kwargs)
    val_dl   = DataLoader(val_ds,   batch_sampler=val_sampler,   **dl_kwargs)

    steps_per_epoch = len(train_dl)
    micro_steps_per_epoch = min(
        steps_per_epoch,
        int(args.max_train_steps) if args.max_train_steps is not None else steps_per_epoch,
    )
    opt_steps_per_epoch = math.ceil(micro_steps_per_epoch / max(1, args.accum_steps))
    total_opt_steps_full = max(1, opt_steps_per_epoch * max(1, int(args.epochs)))
    eff_batch = args.batch_size * args.accum_steps

    print(f"[INFO] task={args.task} device={args.device} amp={use_amp}", flush=True)
    print(f"[INFO] train_n={len(train_ds)} val_n={len(val_ds)} P={train_ds.P} n_max={train_ds.n_max}", flush=True)
    print(f"[INFO] tokenizer_mode={args.tokenizer_mode} token_dim={args.token_dim}", flush=True)
    print(f"[INFO] micro_steps/epoch={micro_steps_per_epoch} accum_steps={args.accum_steps} -> opt_steps/epoch={opt_steps_per_epoch}", flush=True)
    print(f"[INFO] effective_batch={eff_batch} (batch_size * accum_steps)", flush=True)
    print(f"[INFO] grad_clip={args.clip_norm} lr={args.lr} wd={args.weight_decay}", flush=True)
    print(f"[INFO] adamw betas=({args.adam_beta1},{args.adam_beta2}) eps={args.adam_eps}", flush=True)
    print(f"[INFO] cov_dim={cov_dim} covariates={cov_names}", flush=True)

    # checkpoints
    best_path = os.path.join(out_dir, "best.pt")
    latest_path = os.path.join(out_dir, "latest.pt")
    best_metric = -1e9
    start_epoch = 1

    # metrics csv
    metrics_csv = os.path.join(out_dir, "metrics.csv")
    if not os.path.exists(metrics_csv):
        with open(metrics_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch","train_loss","val_loss","val_auc","best_metric"])

    # ---- Resume ----
    if args.resume:
        load_path = None
        if os.path.exists(latest_path):
            load_path = latest_path
        elif os.path.exists(best_path):
            load_path = best_path

        if load_path is not None:
            ck = torch_load(load_path)
            model.load_state_dict(ck["model"], strict=True)
            if ck.get("opt") is not None:
                opt.load_state_dict(ck["opt"])
            if ck.get("scaler") is not None:
                try:
                    scaler.load_state_dict(ck["scaler"])
                except Exception:
                    pass
            start_epoch = int(ck.get("epoch", 0)) + 1
            best_metric = float(ck.get("best_metric", best_metric))
            print(f"[RESUME] Loaded {load_path} | start_epoch={start_epoch} | best_metric={best_metric:.4f}", flush=True)

    # scheduler setup
    total_epochs = args.epochs
    base_lr = float(args.lr)
    warmup_steps = int(max(0, args.warmup_steps))
    if warmup_steps == 0 and float(args.warmup_epochs) > 0:
        warmup_steps = int(round(float(args.warmup_epochs) * opt_steps_per_epoch))
    warmup_steps = min(warmup_steps, max(0, total_opt_steps_full - 1))
    min_lr = base_lr * float(args.min_lr_ratio)
    global_opt_step = max(0, (start_epoch - 1) * opt_steps_per_epoch)

    print(
        f"[INFO] lr_schedule={args.lr_schedule} warmup_steps={warmup_steps} "
        f"total_opt_steps={total_opt_steps_full} min_lr={min_lr:.3e}",
        flush=True,
    )

    def set_lr(lr):
        for pg in opt.param_groups:
            pg["lr"] = lr

    def lr_at_step(step_1based: int) -> float:
        # Step-based warmup + optional cosine decay.
        if step_1based <= 0:
            return 0.0 if warmup_steps > 0 else base_lr
        if warmup_steps > 0 and step_1based <= warmup_steps:
            return base_lr * (step_1based / max(1, warmup_steps))

        if args.lr_schedule == "cosine":
            denom = max(1, total_opt_steps_full - warmup_steps)
            progress = (step_1based - warmup_steps) / denom
            progress = min(1.0, max(0.0, progress))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr + (base_lr - min_lr) * cosine

        return base_lr

    for ep in range(start_epoch, total_epochs + 1):
        train_sampler.set_epoch(ep)

        model.train()
        running = 0.0
        t0 = time.time()
        t_last = time.time()

        opt.zero_grad(set_to_none=True)

        for it, (x, m, cov, y) in enumerate(train_dl):
            if it == 0:
                print(f"[INFO] epoch {ep} first batch: x={tuple(x.shape)}", flush=True)

            if args.max_train_steps is not None and it >= int(args.max_train_steps):
                print(f"[MODE] max_train_steps hit ({args.max_train_steps}); ending epoch early.", flush=True)
                break

            x = x.to(args.device, non_blocking=True)
            m = m.to(args.device, non_blocking=True)
            cov = cov.to(args.device, non_blocking=True)
            y = y.to(args.device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model(x, m, cov)
                loss = loss_fn(out, y)
                loss = loss / max(1, args.accum_steps)

            scaler.scale(loss).backward()
            running += float(loss.item()) * max(1, args.accum_steps)

            do_step = (((it + 1) % max(1, args.accum_steps) == 0) or ((it + 1) == micro_steps_per_epoch))

            if do_step:
                if args.clip_norm and args.clip_norm > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.clip_norm))

                global_opt_step += 1
                set_lr(lr_at_step(global_opt_step))
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            # progress + ETA
            if (it + 1) % args.log_every == 0:
                steps_done = it + 1
                steps_total = len(train_dl)
                elapsed = time.time() - t0
                sps = steps_done / max(1e-8, elapsed)
                eta_sec = (steps_total - steps_done) / max(1e-8, sps)
                avg_loss = running / max(1, steps_done)
                dt = time.time() - t_last
                t_last = time.time()
                print(
                    f"[PROG] ep={ep} step={steps_done}/{steps_total} "
                    f"avg_loss={avg_loss:.4f} speed={sps:.2f} steps/s "
                    f"ETA={eta_sec/60:.1f}min lr={opt.param_groups[0]['lr']:.3e} "
                    f"(last{args.log_every} in {dt:.1f}s)",
                    flush=True
                )

        train_loss = running / max(1, (it + 1))

        # validation
        if args.task != "cat5":
            val = eval_binary_full(model, val_dl, args.device, use_amp)
            metric = val["auc"] if not math.isnan(val["auc"]) else -val["loss"]
            val_loss = val["loss"]
            val_auc = val["auc"]
            print(f"epoch {ep:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_auc={val_auc:.4f}", flush=True)
        else:
            # (cat5 evaluation omitted here)
            metric = -train_loss
            val_loss = float("nan")
            val_auc = float("nan")
            print(f"epoch {ep:03d} | train_loss={train_loss:.4f}", flush=True)

        # save latest every N epochs
        if (ep % args.save_every_epochs) == 0:
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict() if use_amp else None,
                    "epoch": ep,
                    "best_metric": best_metric,
                    "args": vars(args),
                },
                latest_path
            )
            print(f"[OK] saved {latest_path}", flush=True)

        # save best
        if metric > best_metric:
            best_metric = metric
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict() if use_amp else None,
                    "epoch": ep,
                    "best_metric": best_metric,
                    "args": vars(args),
                },
                best_path
            )
            print(f"[OK] saved {best_path} (best_metric={best_metric:.4f})", flush=True)

        # append metrics.csv
        with open(metrics_csv, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([ep, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{val_auc:.6f}", f"{best_metric:.6f}"])

    print(f"[DONE] best_metric={best_metric:.4f}", flush=True)
    print(f"[DONE] best={best_path}", flush=True)
    print(f"[DONE] latest={latest_path}", flush=True)


if __name__ == "__main__":
    run()
