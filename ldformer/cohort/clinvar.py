r"""ClinVar carrier frequency in the extremes.
"""

from __future__ import annotations

import os
import numpy as np, pandas as pd
from scipy.stats import fisher_exact


# Inputs; override from the command line (see bottom).
RAW = "/path/to/fh2.raw"
PH = "/path/to/LDL_per_individual_with_covariates.tsv"
O = "/path/to/clinvar"


def run():
    """Run the analysis. Paths are the constants above."""

    # RAW is a plink --export A / --recode A file. Record the exact
    # command that produced it here so this is reproducible, e.g.
    #   plink2 --pfile <pfile> --extract <clinvar_ids.txt> \
    #          --export A --out /tmp/fh2

    os.makedirs(O, exist_ok=True)
    r = pd.read_csv(RAW, sep=r"\s+")
    d = pd.read_csv(PH, sep="\t")
    d["LDL"] = pd.to_numeric(d.LDL, errors="coerce")
    r["IID"] = r.IID.astype(str).str.strip()
    d["IID"] = d.IID.astype(str).str.strip()
    j = r.merge(d[["IID", "LDL"]], on="IID")
    gc = [c for c in r.columns if c.startswith("rs")]
    print("[INFO] %d individuals, %d ClinVar variants"
          % (len(j), len(gc)))

    rows = []
    for g in gc:
        v = pd.to_numeric(j[g], errors="coerce")
        obs = v.notna()
        # --export A counts the allele named last in the column
        # header, so v==2 is homozygous for THAT allele and v<2
        # means the individual carries the other one. Do not
        # "fix" this to v>=1 without rechecking the header.
        carr = (v < 2) & obs
        hi = (j.LDL >= 190) & obs
        lo = (j.LDL < 100) & obs
        a = int((carr & hi).sum())
        b = int(hi.sum()) - a
        c = int((carr & lo).sum())
        e = int(lo.sum()) - c
        orr, p = fisher_exact([[a, b], [c, e]])
        if min(a, b, c, e) > 0:
            se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / e)
            lo95 = float(np.exp(np.log(orr) - 1.96 * se))
            hi95 = float(np.exp(np.log(orr) + 1.96 * se))
        else:
            lo95 = hi95 = np.nan
        rows.append(dict(
            variant=g, n_case=a + b, carriers_case=a,
            pct_case=100 * a / max(a + b, 1),
            n_ctrl=c + e, carriers_ctrl=c,
            pct_ctrl=100 * c / max(c + e, 1),
            OR=orr, lo95=lo95, hi95=hi95, p=p))
        print("%-20s >=190 n=%5d carriers=%4d (%.2f%%)"
              % (g, a + b, a, 100 * a / max(a + b, 1)))
        print("%-20s  <100 n=%5d carriers=%4d (%.2f%%)"
              % (g, c + e, c, 100 * c / max(c + e, 1)))
        print("%-20s    OR %.2f [%.2f, %.2f]  p=%.3g"
              % (g, orr, lo95, hi95, p))

    out = pd.DataFrame(rows).sort_values("p")
    out["p_bonf"] = np.minimum(out.p * len(out), 1.0)
    out.to_csv(O + "/clinvar_carriers.tsv", sep="\t", index=False)
    print("[OUT]", O + "/clinvar_carriers.tsv")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default=RAW,
                    help="plink --export A file of ClinVar variants")
    ap.add_argument("--pheno", default=PH,
                    help="phenotype TSV with covariates")
    ap.add_argument("--out_dir", default=O,
                    help="output directory")
    _a = ap.parse_args()
    RAW = _a.raw
    PH = _a.pheno
    O = _a.out_dir
    run()
