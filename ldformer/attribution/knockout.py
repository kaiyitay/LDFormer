"""In silico removal of top-attributed variants."""

from __future__ import annotations

import json, os
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from ..compat import torch_load


def auc(y, p):
    n1 = int(y.sum())
    n0 = int(y.size - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(p).rank().values
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ci(y, p, n):
    g = np.random.default_rng(SEED)
    o = [auc(y[i], p[i]) for i in
         (g.integers(0, y.size, y.size) for _ in range(n))]
    return (float(np.nanquantile(o, .025)),
            float(np.nanquantile(o, .975)))


def cells(df):
    return list(zip(df.patch_id.astype(int),
                    df.within_block_idx.astype(int)))


def keep(cl):
    k = torch.ones(ev.P, ev.n_max)
    for p, j in cl:
        if p < ev.P and j < ev.n_max:
            k[p, j] = 0.
    return k.to(DEV)


# Inputs; override from the command line (see bottom).
D = "/path/to/export"
PH = "/path/to/LDL_per_individual_with_covariates.tsv"
CK = "/path/to/train/best.pt"
AT = "/path/to/attribution"
O = "/path/to/figures"
TASK, SPLIT = "normal100vshigh190", "test"
KS = [10, 50, 100, 250, 500]
NR, NB, BS, NBOOT, SEED = 5, 10, 64, 200, 42
AMP = True


def run():
    """Run the analysis. Paths are the constants above."""
    # Module-level helpers read these.
    global DEV, ev
    DEV = "cuda" if torch.cuda.is_available() else "cpu"

    from . import gradients as M
    os.makedirs(O, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    mp = D + "/meta.pt"
    ck = torch_load(CK)
    ca = ck.get("args", {}) or {}
    cov = ("Age", "Sex")
    tr = M.FastGenoPheno(D, "train", mp, PH, task=TASK, covariates=cov,
                         cov_fit=None)
    ev = M.FastGenoPheno(D, SPLIT, mp, PH, task=TASK, covariates=cov,
                         cov_fit=tr.cov_fit)
    print("[INFO] n=%d P=%d n_max=%d" % (len(ev), ev.P, ev.n_max))

    mdl = M.LDFormer(
        n_patches=ev.P, n_max=ev.n_max, num_outputs=1,
        d_model=int(ca.get("d_model", 256)),
        n_heads=int(ca.get("n_heads", 8)),
        n_layers=int(ca.get("n_layers", 6)),
        n_registers=int(ca.get("n_registers", 4)),
        proj_dropout=float(ca.get("proj_dropout", .1)),
        tr_dropout=float(ca.get("tr_dropout", .1)),
        mlp_hidden=int(ca.get("mlp_hidden", 1024)),
        tokenizer_mode=str(ca.get("tokenizer_mode", "linear")),
        token_dim=int(ca.get("token_dim", 64)),
        cov_dim=2 * len(cov)).to(DEV)
    mdl.load_state_dict(ck["model"], strict=True)
    mdl.eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    dl = DataLoader(ev, batch_sampler=M.ShardBatchSampler(
        ev, batch_size=BS, shuffle=False, seed=SEED))

    d = pd.read_csv(AT + "/snp_importance.tsv", sep="\t", low_memory=False)
    f = (d.mean_dosage / 2).clip(0, 1)
    d["maf"] = np.minimum(f, 1 - f)
    d = d.dropna(subset=["maf"]).sort_values("importance_raw",
                                             ascending=False)
    d = d.reset_index(drop=True)
    d["b"] = pd.qcut(d.maf, NB, labels=False, duplicates="drop")
    arms = {"base": keep([])}
    for k in KS:
        t = d.head(k)
        arms["top%d" % k] = keep(cells(t))
        want = t.b.value_counts()
        rest = d.iloc[k:]
        for r in range(NR):
            pk = [rest[rest.b == b].sample(
                      min(int(n), int((rest.b == b).sum())),
                      random_state=int(rng.integers(1e9)))
                  for b, n in want.items() if (rest.b == b).any()]
            arms["rnd%d_%d" % (k, r)] = keep(cells(pd.concat(pk)))
    print("[ARMS] %d" % len(arms))

    pr = {k: [] for k in arms}
    ys = []
    with torch.no_grad():
        for it, (x, m, c, yy) in enumerate(dl):
            x = x.to(DEV).float()
            m = m.to(DEV).float()
            c = c.to(DEV)
            ys.append(yy.numpy())
            for k, kp in arms.items():
                if AMP and DEV == "cuda":
                    with torch.cuda.amp.autocast():
                        lg = mdl(x * kp, m * kp, c)
                else:
                    lg = mdl(x * kp, m * kp, c)
                pr[k].append(
                    torch.sigmoid(lg.float().view(-1)).cpu().numpy())
            if it % 20 == 0:
                print("[EVAL] batch %d" % it, flush=True)
    y = np.concatenate(ys).astype(int)
    pr = {k: np.concatenate(v) for k, v in pr.items()}

    b = auc(y, pr["base"])
    blo, bhi = ci(y, pr["base"], NBOOT)
    print("[BASE] %.4f [%.4f,%.4f] n=%d" % (b, blo, bhi, y.size))
    rows = [dict(k=0, auroc_top=b, auroc_top_lo=blo, auroc_top_hi=bhi,
                 auroc_rand_mean=b, auroc_rand_lo=blo, auroc_rand_hi=bhi)]
    for k in KS:
        a = auc(y, pr["top%d" % k])
        lo, hi = ci(y, pr["top%d" % k], NBOOT)
        rr = np.array([auc(y, pr["rnd%d_%d" % (k, r)]) for r in range(NR)])
        rows.append(dict(k=k, auroc_top=a, auroc_top_lo=lo,
                         auroc_top_hi=hi, auroc_rand_mean=rr.mean(),
                         auroc_rand_lo=rr.min(), auroc_rand_hi=rr.max()))
        print("[k=%d] top %.4f rand %.4f drop_top %+.4f drop_rand %+.4f"
              % (k, a, rr.mean(), b - a, b - rr.mean()))

    pd.DataFrame(rows).to_csv(O + "/ablation_curve.tsv", sep="\t",
                              index=False)
    json.dump({"base": b, "n": int(y.size), "ks": KS, "n_random": NR},
              open(O + "/ablation_meta.json", "w"), indent=2, default=float)
    print("[OUT]", O + "/ablation_curve.tsv")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir", default=D,
                    help="`export` output directory")
    ap.add_argument("--pheno", default=PH,
                    help="phenotype TSV")
    ap.add_argument("--ckpt", default=CK,
                    help="trained checkpoint")
    ap.add_argument("--attr_dir", default=AT,
                    help="`attribute` output directory")
    ap.add_argument("--out_dir", default=O,
                    help="output directory")
    _a = ap.parse_args()
    D = _a.data_dir
    PH = _a.pheno
    CK = _a.ckpt
    AT = _a.attr_dir
    O = _a.out_dir
    run()
