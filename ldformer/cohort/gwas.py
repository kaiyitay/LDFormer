r"""Descriptive GWAS, QQ and Manhattan.
"""

from __future__ import annotations

import json, os, subprocess
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt


def sh(a):
    print("[RUN]", " ".join(a), flush=True)
    subprocess.run(a, check=True)


# Inputs; override from the command line (see bottom).
P = "/path/to/cohort_from_bed"
H = "/path/to/LDL_per_individual_with_covariates.tsv"
BM = "/path/to/LDL_per_individual.tsv"
G = "/path/to/gwas"
NPC = 10
NT = os.cpu_count() or 8
CC = ["#2f5d8a", "#9fbcd8"]


def run():
    """Run the analysis. Paths are the constants above."""
    matplotlib.use("Agg")
    os.makedirs(G, exist_ok=True)

    # ---- 1. PCA on LD-pruned common variants -------------------
    # Without PCs lambda_GC was 1.168 and a reviewer cannot tell
    # polygenicity from population structure. This is the fix.
    sh(["plink2", "--pfile", P, "--maf", "0.01", "--geno", "0.05",
        "--indep-pairwise", "200", "50", "0.2",
        "--threads", str(NT), "--out", G + "/prune"])
    sh(["plink2", "--pfile", P, "--extract", G + "/prune.prune.in",
        "--pca", "approx", str(NPC),
        "--threads", str(NT), "--out", G + "/pcs"])

    # ---- 2. phenotype + covariates -----------------------------
    b = pd.read_csv(BM, sep="\t", dtype=str)
    b = b.drop_duplicates(["FID", "IID"])
    b["LDL"] = pd.to_numeric(b.LDL, errors="coerce")
    ps = pd.read_csv(P + ".psam", sep=r"\s+", dtype=str)
    ps.columns = [c.lstrip("#") for c in ps.columns]
    b = b[b.IID.isin(set(ps.IID))]
    e = b[(b.LDL < 100) | (b.LDL >= 190)].copy()
    e["EXT"] = (e.LDL >= 190).astype(int) + 1

    c = pd.read_csv(H, sep="\t", dtype=str)
    c = c.drop_duplicates(["FID", "IID"])
    e = e.drop(columns=[x for x in ["Age", "Sex"] if x in e])
    e = e.merge(c[["FID", "IID", "Age", "Sex"]], on=["FID", "IID"],
                how="left")

    pc = pd.read_csv(G + "/pcs.eigenvec", sep=r"\s+", dtype=str)
    pc.columns = [x.lstrip("#") for x in pc.columns]
    k = ["FID", "IID"] if "FID" in pc.columns else ["IID"]
    e = e.merge(pc, on=k, how="left")
    PCS = ["PC%d" % i for i in range(1, NPC + 1)]
    e = e.dropna(subset=PCS + ["Age", "Sex"])
    E = G + "/ext_pc.tsv"
    e[["FID", "IID", "EXT", "Age", "Sex"] + PCS].to_csv(
        E, sep="\t", index=False)
    _x = pd.to_numeric(e.EXT, errors="coerce")
    nca = int((_x == 2).sum())
    nco = int((_x == 1).sum())
    assert nca and nco, "EXT must code 1=control 2=case: %s" % (
        _x.value_counts().to_dict(),)
    print("[PHENO] n=%d cases=%d controls=%d" % (len(e), nca, nco))

    # ---- 3. GWAS -----------------------------------------------
    O = G + "/ldl_ext_pc"
    sh(["plink2", "--pfile", P, "--pheno", E, "--pheno-name", "EXT",
        "--covar", E,
        "--covar-name", ",".join(["Age", "Sex"] + PCS),
        "--maf", "0.01", "--geno", "0.05", "--threads", str(NT),
        "--covar-variance-standardize", "--glm", "hide-covar",
        "--out", O])

    # ---- 4. lambda, QQ, Manhattan ------------------------------
    d = pd.read_csv(O + ".EXT.glm.logistic.hybrid", sep="\t",
                    low_memory=False)
    d = d[d.TEST == "ADD"].copy()
    d["P"] = pd.to_numeric(d.P, errors="coerce")
    d["CHR"] = pd.to_numeric(d["#CHROM"], errors="coerce")
    d = d.dropna(subset=["P", "CHR"]).sort_values(["CHR", "POS"])
    d = d.reset_index(drop=True)
    d["mlp"] = -np.log10(d.P.clip(lower=1e-300))
    z = pd.to_numeric(d.Z_STAT, errors="coerce").dropna()
    lam = float(np.median(z ** 2) / 0.4549)
    l1k = 1 + (lam - 1) * 500 * (1 / nca + 1 / nco)
    ngw = int((d.P < 5e-8).sum())
    print("[GWAS] %d variants | %d genome-wide" % (len(d), ngw))
    print("[GWAS] lambda_GC=%.3f lambda_1000=%.3f" % (lam, l1k))

    p = np.sort(d.P.values)
    N = len(p)
    ex = -np.log10((np.arange(1, N + 1) - 0.5) / N)
    ob = -np.log10(np.clip(p, 1e-300, None))
    s = np.r_[np.arange(0, min(2000, N)),
              np.arange(2000, N, max(1, N // 20000))]
    plt.figure(figsize=(4.2, 4.2))
    plt.plot([0, ex.max()], [0, ex.max()], c="grey", lw=1)
    plt.scatter(ex[s], ob[s], s=2, c=CC[0])
    plt.xlabel("Expected $-\\log_{10}P$")
    plt.ylabel("Observed $-\\log_{10}P$")
    plt.title("$\\lambda_{GC}$ = %.3f   $\\lambda_{1000}$ = %.3f"
              % (lam, l1k), fontsize=9)
    plt.tight_layout()
    plt.savefig(G + "/qq.png", dpi=300)
    plt.close()

    d["i"] = np.arange(len(d))
    t = d.groupby("CHR").i.median()
    plt.figure(figsize=(13, 4))
    for k2, (ch, g) in enumerate(d.groupby("CHR")):
        plt.scatter(g.i, g.mlp, s=2, c=CC[k2 % 2])
    plt.axhline(-np.log10(5e-8), ls="--", c="grey", lw=1)
    plt.xticks(t, [int(x) for x in t.index], fontsize=7)
    plt.xlabel("Chromosome")
    plt.ylabel("$-\\log_{10}(P)$")
    plt.tight_layout()
    plt.savefig(G + "/manhattan.png", dpi=300)
    plt.close()

    json.dump({"n_variants": len(d), "n_genome_wide": ngw,
               "lambda_gc": lam, "lambda_1000": l1k,
               "n_cases": nca, "n_controls": nco,
               "n_total": int(len(e)), "n_pcs": NPC},
              open(G + "/gwas_summary.json", "w"), indent=2)
    print("[OUT]", G)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pfile", default=P,
                    help="PLINK prefix (.pgen and .bed)")
    ap.add_argument("--pheno", default=H,
                    help="phenotype TSV with covariates")
    ap.add_argument("--pheno_ldl", default=BM,
                    help="phenotype TSV with LDL")
    ap.add_argument("--out_dir", default=G,
                    help="output directory")
    _a = ap.parse_args()
    P = _a.pfile
    H = _a.pheno
    BM = _a.pheno_ldl
    G = _a.out_dir
    run()
