r"""Attribution panels and locus tables.
"""

from __future__ import annotations

import json, os
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt


def cn(f, c):
    m = {x.lower(): x for x in f.columns}
    for k in c:
        if k.lower() in m:
            return m[k.lower()]
    raise KeyError(c)


def gene_at(c, p, win=300000):
    """Nearest GENES entry, or '' if none within win."""
    if GB is None:
        return ""
    g = GB[GB.c == c]
    if not len(g):
        return ""
    dist = (g.p - p).abs().to_numpy()
    i = int(np.argmin(dist))
    return g.g.iloc[i] if dist[i] <= win else ""


def near_fh(c, p):
    for _, fc, s, e in FHPOS:
        if c == fc and s - FHPAD <= p <= e + FHPAD:
            return True
    return False


def null_share(sc, nrep):
    tot = d[sc].sum()
    want = d.b[d.is_lead].value_counts()
    pool = {b: g[sc].to_numpy() for b, g in d[~d.is_lead].groupby("b")}
    o = np.empty(nrep)
    for r in range(nrep):
        s = 0.0
        for b, k in want.items():
            p = pool.get(b)
            if p is not None and p.size:
                s += rng.choice(p, int(k), replace=True).sum()
        o[r] = s / tot
    return o


# Inputs; override from the command line (see bottom).
A = "/path/to/attribution"
L = "/path/to/lead_snps_in_cohort.tsv"
W = "/path/to/ldl_ext_pc.EXT.glm.logistic.hybrid"
B = "/path/to/ablation_curve.tsv"
S2 = ""                       # 2nd-seed attr dir, "" to skip (e)
O = "/path/to/figures"
K, NREP, NB, SEED = 200, 1000, 10, 42
ANN = "/path/to/variants_annotated.tsv"
GENES = []                    # [("APOE",19,45400000), ...] hg19
NLAB = 15                     # how many top loci get a gene label
WIN = 500000                  # locus half-width for clumping
FORCE = []                    # extra genes to label at any rank
FH = {"LDLR", "APOB", "PCSK9", "LDLRAP1"}
FHPOS = [("LDLR", 19, 11200038, 11244506),
         ("APOB", 2, 21224301, 21266945),
         ("PCSK9", 1, 55505221, 55530525),
         ("LDLRAP1", 1, 25870075, 25895377)]
FHPAD = 100000
CC = ["#2f5d8a", "#9fbcd8"]
CK_FH, CK_NON = "#b3402f", "#1a7a5e"


def run():
    """Run the analysis. Paths are the constants above."""
    # Module-level helpers read these.
    global GB, d, rng
    matplotlib.use("Agg")

    # Gene names only label loci found by attribution; without an
    # annotation, loci are labelled by position (e.g. chr19:45.4Mb).
    # FH loci are classified by gene symbol or by position within
    # FHPAD of the GRCh37 gene body, because nearest-gene labels can
    # name a neighbouring gene (e.g. SPC24 at LDLR, TDRD15 at APOB).
    os.makedirs(O, exist_ok=True)
    d = pd.read_csv(A + "/snp_importance.tsv", sep="\t", low_memory=False)
    d = d.rename(columns={cn(d, ["chrom", "chr", "#CHROM"]): "chrom",
                          cn(d, ["pos", "POS", "bp"]): "pos"})
    d["chrom"] = pd.to_numeric(d.chrom, errors="coerce")
    d["pos"] = pd.to_numeric(d.pos, errors="coerce")
    d = d.dropna(subset=["chrom", "pos"]).reset_index(drop=True)
    d["chrom"] = d.chrom.astype(int)
    d["pos"] = d.pos.astype(int)
    f = (d.mean_dosage / 2).clip(0, 1)
    d["maf"] = np.minimum(f, 1 - f)

    lw = pd.read_csv(L, sep="\t", low_memory=False)
    kz = set(zip(
        pd.to_numeric(lw[cn(lw, ["chrom", "chr", "CHR", "#CHROM"])],
                      errors="coerce"),
        pd.to_numeric(lw[cn(lw, ["pos", "POS", "bp"])], errors="coerce")))
    d["is_lead"] = [(c, p) in kz for c, p in zip(d.chrom, d.pos)]
    nup = len(set(zip(d.chrom[d.is_lead], d.pos[d.is_lead])))
    print("[LEAD] %d of %d variant rows (%.1f%%) at %d unique "
          "positions; lead file has %d rows"
          % (d.is_lead.sum(), len(d), 100 * d.is_lead.mean(), nup,
             len(lw)))
    assert d.is_lead.sum() > 0, "no leads matched by position"
    gcol = ("gene_symbol" if "gene_symbol" in d
            else ("nearest_gene" if "nearest_gene" in d else None))
    GB = None
    top = d.nlargest(min(5000, len(d)), "importance_raw")
    tc = top.chrom.to_numpy()
    tp = top.pos.to_numpy()
    seen_c, seen_p, pick = [], [], []
    for i in range(len(top)):
        if any(tc[i] == c and abs(tp[i] - p) < WIN
               for c, p in zip(seen_c, seen_p)):
            continue
        seen_c.append(tc[i])
        seen_p.append(tp[i])
        pick.append(top.index[i])
    loci = d.loc[pick].copy()
    share, nvar = [], []
    for c, p in zip(loci.chrom, loci.pos):
        s = (d.chrom == c) & (d.pos - p).abs().lt(WIN)
        share.append(d.loc[s, "importance_norm"].sum())
        nvar.append(int(s.sum()))
    loci["locus_share"] = share
    loci["locus_n_variants"] = nvar
    loci["is_FH"] = (loci.gene.str.upper().isin(FH)
                     | [near_fh(c, p)
                        for c, p in zip(loci.chrom, loci.pos)])
    loci["FH_gene"] = ["".join([g for g, fc, s, e in FHPOS
                                if c == fc and
                                s - FHPAD <= p <= e + FHPAD])
                       for c, p in zip(loci.chrom, loci.pos)]
    loci = loci.sort_values("locus_share", ascending=False)
    loci = loci.reset_index(drop=True)
    loci.insert(0, "locus_rank", np.arange(1, len(loci) + 1))

    nfh = int(loci.is_FH.sum())
    fh_share = float(loci.locus_share[loci.is_FH].sum())
    print("[LOCI] %d loci; %d are monogenic FH genes carrying "
          "%.1f%% of attribution" % (len(loci), nfh, 100 * fh_share))
    print("[LOCI] %.1f%% of attribution lies OUTSIDE FH genes"
          % (100 * (1 - fh_share)))
    print("[LOCI] top %d by attribution:" % NLAB)
    for _, q in loci.head(NLAB).iterrows():
        print("   %2d %-12s chr%-2d:%-10d %5.2f%%  %s"
              % (q.locus_rank, q.gene or "?", q.chrom, q.pos,
                 100 * q.locus_share, "FH" if q.is_FH else "non-FH"))

    rng = np.random.default_rng(SEED)
    d["b"] = pd.qcut(d.maf, NB, labels=False, duplicates="drop")
    v = np.sort(d.importance_norm.values)[::-1]
    st = {"n_variants": len(d), "n_blocks": int(d.patch_id.nunique()),
          "top1": v[0], "top10": v[:10].sum(), "eff_n": 1 / np.sum(v ** 2)}

    obs = d.importance_norm[d.is_lead].sum() / d.importance_norm.sum()
    nl = null_share("importance_norm", NREP)
    fold = obs / nl.mean()
    pv = max((nl >= obs).mean(), 1 / NREP)
    st.update(lead_frac=d.is_lead.mean(), lead_obs=obs,
              lead_null=nl.mean(), fold=fold, p=pv)
    print("[ENRICH] obs %.1f%% null %.1f%% fold %.1f P %.1e"
          % (100 * obs, 100 * nl.mean(), fold, pv))

    o2 = d.mean_abs_grad[d.is_lead].sum() / d.mean_abs_grad.sum()
    n2 = null_share("mean_abs_grad", 200)
    st.update(lead_obs_grad=o2, fold_grad=o2 / n2.mean())
    print("[CHECK] mean_abs_grad %.1f%% fold %.1f"
          % (100 * o2, o2 / n2.mean()))

    d["rk"] = d.groupby("patch_id").importance_raw.rank(
        ascending=False, method="min")
    d["nb"] = d.groupby("patch_id").importance_raw.transform("size")
    # Per BLOCK, not per lead. Among blocks holding >=1 lead, is the
    # block's top variant a lead? The null is nlead/nb, since any of
    # the block's leads could top it by chance -- NOT 1/nb, which
    # only holds for blocks with exactly one lead.
    nlead = d.groupby("patch_id").is_lead.sum()
    nbk = d.groupby("patch_id").size()
    hasl = nlead[nlead > 0].index
    rk = d[d.is_lead].groupby("patch_id").rk.min().to_frame()
    rk = rk.join(nbk.rename("nb")).join(nlead.rename("nlead"))
    nt = int((rk.rk == 1).sum())
    nbl = len(rk)
    ex = float((nlead[hasl] / nbk[hasl]).mean())
    st.update(blocks=nbl, lead_top=nt, lead_top_frac=nt / nbl,
              lead_top_exp=ex, lead_top_fold=(nt / nbl) / ex)
    print("[BLOCK] %d/%d blocks (%.1f%%) null %.1f%% fold %.1f"
          % (nt, nbl, 100 * nt / nbl, 100 * ex, (nt / nbl) / ex))

    tk = d.nlargest(K, "importance_raw")
    nlk = int(tk.is_lead.sum())
    ek = K * d.is_lead.mean()
    st.update(topK=K, topK_lead=nlk, topK_exp=ek, topK_fold=nlk / ek)
    print("[TOPK] %d/%d exp %.1f fold %.1f" % (nlk, K, ek, nlk / ek))

    g = None
    mx = d.groupby("chrom").pos.max()
    off, r = {}, 0
    for c in sorted(mx.index):
        off[c] = r
        r += int(mx[c]) + 20000000
    d["gx"] = d.pos + d.chrom.map(off)

    fig = plt.figure(figsize=(11, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, .85], hspace=.38,
                          wspace=.30)
    ax = fig.add_subplot(gs[0, :])
    y = 100 * d.importance_norm.values
    for k, c in enumerate(sorted(d.chrom.unique())):
        s = d.chrom.values == c
        ax.scatter(d.gx.values[s], y[s], s=2.5, c=CC[k % 2], lw=0)
    lab = loci.head(NLAB)
    pts = []
    for _, q in lab.iterrows():
        s = (d.chrom == q.chrom) & (d.pos - q.pos).abs().lt(WIN)
        i = d.loc[s, "importance_norm"].idxmax()
        nm = q.gene if q.gene else "chr%d:%.1fMb" % (q.chrom,
                                                     q.pos / 1e6)
        pts.append((float(d.gx[i]), 100 * d.importance_norm[i],
                    nm, bool(q.is_FH)))
    pts.sort()
    span = pts[-1][0] - pts[0][0]
    ytop = float(y.max())
    lastx, lvl = -1e18, 0
    for gxp, yp, nm, isfh in pts:
        lvl = lvl + 1 if gxp - lastx < span * 0.05 else 0
        lastx = gxp
        ytxt = yp + ytop * (0.07 + 0.085 * lvl)
        ax.plot([gxp, gxp], [yp + ytop * .02, ytxt - ytop * .015],
                c="#bbbbbb", lw=.5, zorder=1)
        ax.annotate(nm, (gxp, ytxt), ha="center", fontsize=7,
                    style="italic", va="bottom",
                    c=CK_FH if isfh else CK_NON)
    ax.set_ylim(top=ytop * 1.45)
    ax.scatter([], [], s=12, c=CK_FH, label="monogenic FH gene")
    ax.scatter([], [], s=12, c=CK_NON, label="other LDL locus")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_xticks([off[c] + mx[c] / 2 for c in sorted(off)])
    ax.set_xticklabels(sorted(off), fontsize=6)
    ax.set_xlabel("Chromosome", fontsize=8)
    ax.set_ylabel("Attribution (% of total)", fontsize=8)
    ax.set_title("a", loc="left", fontweight="bold")
    ax.margins(x=.01)

    ax = fig.add_subplot(gs[1, 0])
    ax.hist(100 * nl, bins=40, color="#c9d8e8", ec="#9fbcd8", lw=.4)
    ax.axvline(100 * obs, c="#b3402f", lw=2)
    ax.set_xlabel("Lead-SNP attribution share (%)", fontsize=8)
    ax.set_ylabel("MAF-matched draws", fontsize=8)
    ax.set_title("b", loc="left", fontweight="bold")
    ax.text(.97, .80, "%.1f-fold\nP = %.1e" % (fold, pv), fontsize=7,
            transform=ax.transAxes, ha="right", va="top")

    ax = fig.add_subplot(gs[1, 1])
    ax.hist(rk.rk.clip(upper=21), bins=np.arange(.5, 22.5),
            color="#2f5d8a", ec="white", lw=.4)
    ax.axhline(ex * len(rk), c="#b3402f", ls="--", lw=1.2)
    ax.text(11, ex * len(rk), " uniform null %.1f%%" % (100 * ex),
            c="#b3402f", fontsize=7, va="bottom")
    ax.set_xlabel("Rank of lead SNP within its block", fontsize=8)
    ax.set_ylabel("Blocks", fontsize=8)
    ax.set_title("c", loc="left", fontweight="bold")

    ax = fig.add_subplot(gs[1, 2])
    ax.set_title("d", loc="left", fontweight="bold")
    fig.savefig(O + "/figure5.png", dpi=400, bbox_inches="tight")
    fig.savefig(O + "/figure5.pdf", bbox_inches="tight")
    s4 = d.nlargest(K, "importance_raw").copy()
    s4.insert(0, "rank", np.arange(1, len(s4) + 1))
    cols = ["rank", "chrom", "pos", "patch_id", "within_block_idx",
            "importance_raw", "importance_norm", "mean_abs_grad",
            "maf", "direction", "n_observed", "is_lead",
            "gwas_P", "gwas_OR", "gwas_OR_alt", "gwas_AF"]
    for c in ["ID", "rsid", "ref", "alt", "block_id", "consequence",
              "gene"]:
        if c in s4:
            cols.insert(3, c)
    # GWAS columns were merged onto d above, allele-corrected, so
    # s4 already carries them -- no second merge here.
    s4 = s4[[c for c in cols if c in s4]]
    st.update(n_loci=len(loci), n_loci_FH=nfh, fh_share=fh_share,
              non_fh_share=1 - fh_share,
              topNLAB_non_fh=int((~loci.head(NLAB).is_FH).sum()))
    lc = ["locus_rank", "gene", "chrom", "pos", "locus_share",
          "locus_n_variants", "is_FH", "is_lead", "direction",
          "importance_norm"]
    loci[[c for c in lc if c in loci]].to_csv(
        O + "/attribution_loci.tsv", sep="\t", index=False)
    s4.to_csv(O + "/table_S4.tsv", sep="\t", index=False)
    rk.reset_index().to_csv(O + "/lead_rank_block.tsv",
                            sep="\t", index=False)
    np.savetxt(O + "/null_draws.txt", nl)
    json.dump(st, open(O + "/fig5_stats.json", "w"), indent=2,
              default=float)
    print("[OUT]", O)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--attr_dir", default=A,
                    help="`attribute` output directory")
    ap.add_argument("--leads", default=L,
                    help="lead_snps_in_cohort.tsv")
    ap.add_argument("--gwas", default=W,
                    help="PLINK --glm results")
    ap.add_argument("--ablation", default=B,
                    help="knockout ablation_curve.tsv")
    ap.add_argument("--annotation", default=ANN,
                    help="variants_annotated.tsv")
    ap.add_argument("--attr_dir_seed2", default=S2,
                    help="second-seed attribution directory")
    ap.add_argument("--out_dir", default=O,
                    help="output directory")
    _a = ap.parse_args()
    A = _a.attr_dir
    L = _a.leads
    W = _a.gwas
    B = _a.ablation
    ANN = _a.annotation
    S2 = _a.attr_dir_seed2
    O = _a.out_dir
    run()
