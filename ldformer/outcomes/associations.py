r"""Clinical outcome associations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import numpy as np
import pandas as pd
from ..compat import read_plink_table


# Name:DateColumn  -> 1 if the date is present
# Name             -> already a 0/1 column
DEFAULT_OUTCOMES = (
    "CAD:CADDate,"
    "CEPVD:CEPVDDate,"
    "Death:DeathDate,"
    "Premature_CAD,"
    "Premature_CEPVD,"
    "cci_mi,"
    "cci_chf,"
    "cci_dm,"
    "cci_renal,"
    "cci_cvd"
)


# ------------------------------------------------
# IO
# ------------------------------------------------
def read_table(path):
    """Read xlsx/csv/tsv by extension."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls", ".xlsm"):
        return pd.read_excel(path, dtype=str)
    if ext in (".csv",):
        return pd.read_csv(path, dtype=str)
    # Explicit tab: a whitespace regex would collapse empty
    # cells and shift later columns.
    df = pd.read_csv(path, sep="\t", dtype=str)
    if df.shape[1] == 1:
        df = read_plink_table(path)
    return df


def norm_ids(df):
    for c in ("FID", "IID"):
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()
    return df


def load_scores(pred_path, ids_path, score_name):
    """LDFormer predictions plus row-aligned sidecar ids."""
    p = pd.read_csv(pred_path, sep="\t")
    ids = pd.read_csv(ids_path, sep="\t", dtype=str)
    if len(p) != len(ids):
        raise ValueError(
            f"rows {len(p)} != id rows {len(ids)}; "
            "regenerate both from one `evaluate` run."
        )
    ids = norm_ids(ids)
    if "y_logit" in p.columns:
        s = p["y_logit"].astype(float).values
    else:
        pr = p["y_prob"].astype(float).values
        pr = np.clip(pr, 1e-7, 1 - 1e-7)
        s = np.log(pr / (1 - pr))
    return pd.DataFrame({
        "FID": ids["FID"].values,
        "IID": ids["IID"].values,
        "y_true": p["y_true"].astype(float).values,
        "prob": p["y_prob"].astype(float).values,
        score_name: s,
    })


def load_prs_scores(pred_path, score_name):
    p = pd.read_csv(pred_path, sep="\t", dtype=str)
    p = norm_ids(p)
    pr = pd.to_numeric(p["prob"]).values
    pr = np.clip(pr, 1e-7, 1 - 1e-7)
    return pd.DataFrame({
        "FID": p["FID"].values,
        "IID": p["IID"].values,
        score_name: np.log(pr / (1 - pr)),
    })


def link_fh(fh, scores, id_map_path=""):
    """Join the outcome file (PatientNo) to scores (FID/IID)."""
    if "PatientNo" not in fh.columns:
        raise ValueError(
            "FH file has no PatientNo column: "
            f"{list(fh.columns)[:10]}"
        )
    fh["PatientNo"] = fh["PatientNo"].astype(str).str.strip()

    if id_map_path.strip():
        mp = read_table(id_map_path)
        mp = norm_ids(mp)
        mp["PatientNo"] = (
            mp["PatientNo"].astype(str).str.strip()
        )
        keep = [c for c in ("PatientNo", "FID", "IID")
                if c in mp.columns]
        fh = fh.merge(mp[keep], on="PatientNo", how="inner")
        m = scores.merge(fh, on=["FID", "IID"], how="inner")
        print(
            f"[LINK] via --id_map: {len(m)} matched",
            flush=True,
        )
        return m

    best, best_n, best_how = None, -1, ""
    for col in ("IID", "FID"):
        cand = scores.merge(
            fh, left_on=col, right_on="PatientNo",
            how="inner",
        )
        print(
            f"[LINK] {col} == PatientNo -> "
            f"{len(cand)} matched",
            flush=True,
        )
        if len(cand) > best_n:
            best, best_n, best_how = cand, len(cand), col
    if best_n == 0:
        raise ValueError(
            "Could not link the outcome file to predictions. "
            "Supply --id_map with PatientNo + FID/IID.\n"
            f"  PatientNo sample: "
            f"{list(fh['PatientNo'].head(3))}\n"
            f"  IID sample: {list(scores['IID'].head(3))}"
        )
    print(
        f"[LINK] using {best_how} == PatientNo "
        f"({best_n}/{len(scores)} of the test split)",
        flush=True,
    )
    return best


# ------------------------------------------------
# Outcomes
# ------------------------------------------------
def build_outcomes(df, spec, incident_only=False,
                   index_col="IndexDate"):
    """
    Return ({name: (y, at_risk)}, skipped).

    Token forms:
      NAME                  binary 0/1 column
      NAME:DATECOL          event = DATECOL present
      NAME:DATECOL:FLAGCOL  event = DATECOL present AND
                            FLAGCOL == 1

    With incident_only, a dated event counts only if it
    occurs AFTER index_col, and individuals whose event
    predates the index date are REMOVED from the at-risk
    set for that outcome (you cannot incur an event you
    already have). Plain binary outcomes carry no date,
    and the CCI fields are defined as "before index date"
    by the codebook, so they are prevalent by
    construction and are skipped under incident_only.
    """
    out, skipped = {}, []
    n = len(df)
    idx_dt = None
    if incident_only:
        if index_col not in df.columns:
            raise ValueError(
                f"--incident_only needs column {index_col}"
            )
        idx_dt = pd.to_datetime(
            df[index_col], errors="coerce"
        )
        print(
            f"[INCIDENT] index={index_col}; "
            f"{int(idx_dt.isna().sum())} unparseable",
            flush=True,
        )

    def present(col):
        raw = df[col]
        t = raw.astype(str).str.strip().str.lower()
        return (
            raw.notna() & (t != "")
            & (~t.isin(["nan", "nat", "none", "null"]))
        )

    for tok in [t.strip() for t in spec.split(",")
                if t.strip()]:
        parts = [p.strip() for p in tok.split(":")]
        name = parts[0]
        at_risk = np.ones(n, dtype=bool)

        if len(parts) == 1:
            if incident_only:
                skipped.append(f"{name} (no date column)")
                continue
            if name not in df.columns:
                skipped.append(f"{name} (missing)")
                continue
            v = pd.to_numeric(df[name], errors="coerce")
            y = (v.fillna(0) > 0).astype(int).values
        else:
            date_col = parts[1]
            if date_col not in df.columns:
                skipped.append(
                    f"{name} (no col {date_col})"
                )
                continue
            has = present(date_col)
            y = has.astype(int).values
            if len(parts) == 3:
                flag = parts[2]
                if flag not in df.columns:
                    skipped.append(
                        f"{name} (no col {flag})"
                    )
                    continue
                fv = pd.to_numeric(
                    df[flag], errors="coerce"
                ).fillna(0) > 0
                y = (has & fv).astype(int).values
            if incident_only:
                ev_dt = pd.to_datetime(
                    df[date_col], errors="coerce"
                )
                after = (ev_dt > idx_dt).fillna(False)
                prevalent = (
                    has.values & ~after.values
                )
                at_risk = ~prevalent
                y = (y == 1) & after.values
                y = y.astype(int)
                print(
                    f"[INCIDENT] {name}: "
                    f"{int(prevalent.sum())} prevalent "
                    f"removed, {int(y.sum())} incident",
                    flush=True,
                )

        n1 = int(y[at_risk].sum())
        n_at = int(at_risk.sum())
        if n1 < 10 or n1 == n_at:
            skipped.append(f"{name} (n_events={n1})")
            continue
        out[name] = (y, at_risk)
    return out, skipped


# ------------------------------------------------
# Stats
# ------------------------------------------------
def norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def cochran_armitage(y, groups, n_groups):
    """Trend test across ordered groups (scores 0..k-1)."""
    N = len(y)
    R = int(y.sum())
    if N == 0 or R == 0 or R == N:
        return float("nan"), float("nan")
    p = R / N
    t = np.arange(n_groups, dtype=float)
    n_i = np.array(
        [int((groups == g).sum()) for g in range(n_groups)],
        dtype=float,
    )
    r_i = np.array(
        [int(y[groups == g].sum()) for g in range(n_groups)],
        dtype=float,
    )
    T = float(np.sum(t * (r_i - n_i * p)))
    var = p * (1 - p) * float(
        np.sum(n_i * t ** 2)
        - (np.sum(n_i * t) ** 2) / N
    )
    if var <= 0:
        return float("nan"), float("nan")
    z = T / math.sqrt(var)
    return z, 2.0 * norm_sf(abs(z))


def fit_logit(y, X, names):
    """Logistic fit -> per-term OR, CI, p. None on fail."""
    try:
        import statsmodels.api as sm
    except ImportError:
        return None
    try:
        Xc = sm.add_constant(
            np.asarray(X, dtype=float), has_constant="add"
        )
        res = sm.Logit(
            np.asarray(y, dtype=float), Xc
        ).fit(disp=0)
        ci = res.conf_int()
        out = {}
        for i, nm in enumerate(names, start=1):
            out[nm] = {
                "or": float(np.exp(res.params[i])),
                "or_lo": float(np.exp(ci[i][0])),
                "or_hi": float(np.exp(ci[i][1])),
                "beta": float(res.params[i]),
                "se": float(res.bse[i]),
                "p": float(res.pvalues[i]),
            }
        return out
    except Exception as e:
        print(f"[WARN] logit failed: {e}", flush=True)
        return None


def zscore(v):
    v = np.asarray(v, dtype=float)
    sd = float(np.nanstd(v))
    if sd <= 0:
        sd = 1.0
    return (v - float(np.nanmean(v))) / sd


# ------------------------------------------------
# Main
# ------------------------------------------------
def run():
    ap = argparse.ArgumentParser(
        description="LDFormer score vs clinical outcomes."
    )
    ap.add_argument("--fh_file", required=True,
                    help="Outcome file: xlsx, csv or tsv")
    ap.add_argument("--vit_pred", required=True,
                    help="LDFormer test_predictions.tsv")
    ap.add_argument("--vit_ids", required=True,
                    help="LDFormer test_pred_ids.tsv")
    ap.add_argument("--prs_pred", default="",
                    help="Optional PRS prs_predictions.tsv")
    ap.add_argument("--id_map", default="",
                    help="Optional PatientNo <-> FID/IID map")
    ap.add_argument("--outcomes", default=DEFAULT_OUTCOMES)
    ap.add_argument(
        "--incident_only", action="store_true",
        help="Count only events occurring AFTER the "
             "index date, and drop individuals whose "
             "event predates it. Turns prevalence "
             "association into incidence prediction.",
    )
    ap.add_argument(
        "--index_date_col", default="IndexDate",
        help="Index date column (LDL measurement date).",
    )
    ap.add_argument("--n_bins", type=int, default=10,
                    help="Risk bins (10 = deciles)")
    ap.add_argument("--label", default="task")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- load ----
    print("[INFO] loading predictions", flush=True)
    sc = load_scores(
        args.vit_pred, args.vit_ids, "score_vit"
    )
    print(f"[INFO] test split n={len(sc)}", flush=True)

    if args.prs_pred.strip():
        prs = load_prs_scores(args.prs_pred, "score_prs")
        sc = sc.merge(prs, on=["FID", "IID"], how="left")
        n_prs = int(sc["score_prs"].notna().sum())
        print(
            f"[INFO] PRS scores joined for {n_prs}",
            flush=True,
        )

    print(f"[INFO] reading {args.fh_file}", flush=True)
    fh = read_table(args.fh_file)
    print(
        f"[INFO] FH rows={len(fh)} cols={len(fh.columns)}",
        flush=True,
    )

    df = link_fh(fh, sc, args.id_map)
    if len(df) == 0:
        raise ValueError("No linked individuals.")

    # The outcome file may hold several rows per patient; keep one.
    before = len(df)
    df = df.drop_duplicates(subset=["FID", "IID"])
    if len(df) != before:
        print(
            f"[WARN] dropped {before - len(df)} duplicate "
            "patient rows (kept first)",
            flush=True,
        )

    # ---- covariates ----
    for c in ("Age", "Sex", "LDL"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            print(
                f"[WARN] no {c} column; models using it "
                "will be skipped",
                flush=True,
            )

    outcomes, skipped = build_outcomes(
        df, args.outcomes,
        incident_only=args.incident_only,
        index_col=args.index_date_col,
    )
    if skipped:
        print(
            f"[INFO] skipped outcomes: {skipped}",
            flush=True,
        )
    if not outcomes:
        raise ValueError("No usable outcomes found.")
    print(
        f"[INFO] outcomes: {sorted(outcomes.keys())}",
        flush=True,
    )

    score_cols = ["score_vit"]
    if "score_prs" in df.columns:
        score_cols.append("score_prs")

    # =========================================
    # A) Risk-decile prevalence + trend test
    # =========================================
    nb = int(args.n_bins)
    rows_dec = []
    trend = {}
    for scol in score_cols:
        s = pd.to_numeric(df[scol], errors="coerce")
        ok = s.notna().values
        # rank-based bins so ties cannot empty a bin
        r = s[ok].rank(method="first").values
        g = np.floor((r - 1) / len(r) * nb).astype(int)
        g = np.clip(g, 0, nb - 1)

        trend[scol] = {}
        for name, (y, at_risk) in outcomes.items():
            sel_ok = ok & at_risk
            r = s[sel_ok].rank(method="first").values
            g = np.floor(
                (r - 1) / max(len(r), 1) * nb
            ).astype(int)
            g = np.clip(g, 0, nb - 1)
            y_ok = y[sel_ok]
            z, p = cochran_armitage(y_ok, g, nb)
            trend[scol][name] = {"z": z, "p": p}
            for b in range(nb):
                sel = g == b
                n = int(sel.sum())
                k = int(y_ok[sel].sum())
                rows_dec.append({
                    "score": scol,
                    "outcome": name,
                    "bin": b + 1,
                    "n": n,
                    "events": k,
                    "prevalence": (k / n) if n else np.nan,
                    "score_mean": float(
                        np.mean(s[sel_ok].values[sel])
                    ) if n else np.nan,
                })

    dec = pd.DataFrame(rows_dec)
    dec_path = os.path.join(
        args.out_dir, f"decile_prevalence_{args.label}.tsv"
    )
    dec.to_csv(dec_path, sep="\t", index=False)
    print(f"[OK] {dec_path}", flush=True)

    # =========================================
    # B) Adjusted logistic models
    # =========================================
    has_age = "Age" in df.columns
    has_sex = "Sex" in df.columns
    has_ldl = "LDL" in df.columns

    models = [("crude", [])]
    if has_age and has_sex:
        models.append(("adj_age_sex", ["Age", "Sex"]))
        if has_ldl:
            models.append(
                ("adj_age_sex_ldl", ["Age", "Sex", "LDL"])
            )

    rows_fit = []
    for scol in score_cols:
        z_s = zscore(df[scol].values)
        for name, (y, at_risk) in outcomes.items():
            for mname, covs in models:
                cols = [z_s] + [
                    df[c].values.astype(float) for c in covs
                ]
                X = np.column_stack(cols)
                keep = np.isfinite(X).all(axis=1)
                keep &= np.isfinite(y.astype(float))
                keep &= at_risk
                if keep.sum() < 50 or y[keep].sum() < 10:
                    continue
                res = fit_logit(
                    y[keep], X[keep],
                    ["score"] + list(covs),
                )
                if res is None:
                    continue
                r = res["score"]
                rows_fit.append({
                    "score": scol,
                    "outcome": name,
                    "model": mname,
                    "n": int(keep.sum()),
                    "events": int(y[keep].sum()),
                    "or_per_sd": round(r["or"], 4),
                    "or_lo": round(r["or_lo"], 4),
                    "or_hi": round(r["or_hi"], 4),
                    "beta": round(r["beta"], 6),
                    "se": round(r["se"], 6),
                    "p_value": r["p"],
                })

    fit = pd.DataFrame(rows_fit)
    if len(fit) == 0:
        print(
            "[WARN] no models fitted (statsmodels "
            "missing, or too few events).",
            flush=True,
        )
    fit_path = os.path.join(
        args.out_dir, f"assoc_models_{args.label}.tsv"
    )
    fit.to_csv(fit_path, sep="\t", index=False)
    print(f"[OK] {fit_path}", flush=True)

    # ---- summary json ----
    summary = {
        "label": args.label,
        "n_linked": int(len(df)),
        "n_bins": nb,
        "incident_only": bool(args.incident_only),
        "outcomes": {
            k: {"events": int(v[0][v[1]].sum()),
                "at_risk": int(v[1].sum())}
            for k, v in outcomes.items()
        },
        "skipped_outcomes": skipped,
        "scores": score_cols,
        "trend_tests": trend,
        "note": (
            "Test split only; extreme-LDL selected "
            "sample, so prevalences are not population "
            "rates."
        ),
    }
    js = os.path.join(
        args.out_dir, f"comorbidity_{args.label}.json"
    )
    with open(js, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] {js}", flush=True)

    # ---- plot ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = sorted(outcomes.keys())
        ncol = 3
        nrow = int(math.ceil(len(names) / ncol))
        fig, axes = plt.subplots(
            nrow, ncol,
            figsize=(4.2 * ncol, 3.2 * nrow),
            squeeze=False,
        )
        for i, name in enumerate(names):
            ax = axes[i // ncol][i % ncol]
            for scol in score_cols:
                d = dec[
                    (dec["score"] == scol)
                    & (dec["outcome"] == name)
                ]
                lab = (
                    "LDFormer" if scol == "score_vit" else "PRS"
                )
                ax.plot(
                    d["bin"], d["prevalence"] * 100,
                    marker="o", label=lab,
                )
            tz = trend["score_vit"][name]
            ax.set_title(
                f"{name}\nViT trend p="
                f"{tz['p']:.2e}", fontsize=9,
            )
            ax.set_xlabel(f"Risk bin (1-{nb})", fontsize=8)
            ax.set_ylabel("Prevalence (%)", fontsize=8)
            ax.grid(True, alpha=0.3)
            if len(score_cols) > 1:
                ax.legend(fontsize=7)
        for j in range(len(names), nrow * ncol):
            axes[j // ncol][j % ncol].axis("off")
        fig.suptitle(
            f"Outcome prevalence by predicted risk "
            f"- {args.label} (test split)",
            fontsize=11,
        )
        fig.tight_layout()
        pp = os.path.join(
            args.out_dir,
            f"decile_prevalence_{args.label}.png",
        )
        fig.savefig(pp, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] {pp}", flush=True)
    except ImportError:
        print(
            "[WARN] matplotlib missing; no plot.",
            flush=True,
        )

    # ---- console summary ----
    print("\n" + "=" * 62, flush=True)
    print(
        f"  COMORBIDITY ASSOCIATION - {args.label}",
        flush=True,
    )
    print("=" * 62, flush=True)
    print(f"  linked n = {len(df)}", flush=True)
    print("", flush=True)
    print(
        "  Outcome         events   LDF trend p   "
        "OR/SD (adj Age,Sex,LDL)",
        flush=True,
    )
    for name in sorted(outcomes.keys()):
        yv, ar = outcomes[name]
        ev = int(yv[ar].sum())
        tp = trend["score_vit"][name]["p"]
        sub = fit[
            (fit["score"] == "score_vit")
            & (fit["outcome"] == name)
            & (fit["model"] == "adj_age_sex_ldl")
        ] if len(fit) else fit
        if len(sub):
            r = sub.iloc[0]
            oc = (
                f"{r['or_per_sd']:.2f} "
                f"[{r['or_lo']:.2f},{r['or_hi']:.2f}] "
                f"p={r['p_value']:.2e}"
            )
        else:
            oc = "n/a"
        print(
            f"  {name:<15} {ev:>6}   {tp:>10.2e}   {oc}",
            flush=True,
        )
    print("=" * 62 + "\n", flush=True)


if __name__ == "__main__":
    run()
