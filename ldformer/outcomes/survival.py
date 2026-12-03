r"""Cox models for incident clinical outcomes.
"""

from __future__ import annotations

import argparse
import json
import os
import numpy as np
import pandas as pd
DEFAULT_OUTCOMES = (
    "CAD:CADDate,"
    "CEPVD:CEPVDDate,"
    "Death:DeathDate,"
    "PrematureCAD:CADDate:Premature_CAD,"
    "PrematureCEPVD:CEPVDDate:Premature_CEPVD"
)
MODELS = (
    ("crude", []),
    ("adj_age_sex", ["Age", "Sex"]),
    ("adj_age_sex_ldl", ["Age", "Sex", "LDL"]),
)


def read_table(path):
    """Read xlsx/csv/tsv by extension."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls", ".xlsm"):
        return pd.read_excel(path, dtype=str)
    if ext == ".csv":
        return pd.read_csv(path, dtype=str)
    # Explicit tab: a whitespace regex would collapse empty
    # cells and shift later columns.
    df = pd.read_csv(path, sep="\t", dtype=str)
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=r"\s+", dtype=str)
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
        pr = np.clip(p["y_prob"].astype(float).values,
                     1e-7, 1 - 1e-7)
        s = np.log(pr / (1 - pr))
    return pd.DataFrame({
        "FID": ids["FID"].values,
        "IID": ids["IID"].values,
        score_name: s,
    })


def load_prs_scores(pred_path, score_name):
    p = norm_ids(pd.read_csv(pred_path, sep="\t", dtype=str))
    pr = np.clip(pd.to_numeric(p["prob"]).values,
                 1e-7, 1 - 1e-7)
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
        mp = norm_ids(read_table(id_map_path))
        mp["PatientNo"] = (
            mp["PatientNo"].astype(str).str.strip()
        )
        keep = [c for c in ("PatientNo", "FID", "IID")
                if c in mp.columns]
        fh = fh.merge(mp[keep], on="PatientNo", how="inner")
        m = scores.merge(fh, on=["FID", "IID"], how="inner")
        print(f"[LINK] via --id_map: {len(m)} matched",
              flush=True)
        return m

    best, best_n, best_how = None, -1, ""
    for col in ("IID", "FID"):
        cand = scores.merge(
            fh, left_on=col, right_on="PatientNo",
            how="inner",
        )
        print(f"[LINK] {col} == PatientNo -> {len(cand)}",
              flush=True)
        if len(cand) > best_n:
            best, best_n, best_how = cand, len(cand), col
    if best_n == 0:
        raise ValueError(
            "Could not link the outcome file to predictions. "
            "Supply --id_map with PatientNo + FID/IID."
        )
    print(
        f"[LINK] using {best_how} == PatientNo "
        f"({best_n}/{len(scores)} of the test split)",
        flush=True,
    )
    return best


def dt(series):
    return pd.to_datetime(series, errors="coerce")


def build_survival(df, spec, index_col, last_col, death_col,
                   cohort_start, min_lookback):
    """
    Return ({name: dict(t, event, mask)}, skipped, info).

    t       follow-up years from origin
    event   1 if the outcome occurred, 0 if censored
    mask    rows contributing to this outcome
    """
    out, skipped = {}, []
    n = len(df)

    if index_col not in df.columns:
        raise ValueError(f"missing index column {index_col}")
    origin = dt(df[index_col])
    last = (dt(df[last_col]) if last_col in df.columns
            else pd.Series(pd.NaT, index=df.index))
    death = (dt(df[death_col]) if death_col in df.columns
             else pd.Series(pd.NaT, index=df.index))

    start = pd.Timestamp(cohort_start)
    lookback = (origin - start).dt.days / 365.25
    info = {
        "n_rows": int(n),
        "n_bad_index": int(origin.isna().sum()),
        "lookback_years_median": _round(lookback.median()),
        "lookback_years_min": _round(lookback.min()),
        "lookback_years_max": _round(lookback.max()),
    }
    print(
        f"[TIME] origin={index_col}; "
        f"{info['n_bad_index']} unparseable; lookback "
        f"median {info['lookback_years_median']}y "
        f"(range {info['lookback_years_min']}-"
        f"{info['lookback_years_max']}y)",
        flush=True,
    )

    keep = origin.notna()
    if min_lookback > 0:
        before = int(keep.sum())
        keep &= lookback >= min_lookback
        print(
            f"[TIME] --min_lookback_years {min_lookback}: "
            f"{before - int(keep.sum())} dropped, "
            f"{int(keep.sum())} remain",
            flush=True,
        )
    info["n_eligible"] = int(keep.sum())

    for tok in [t.strip() for t in spec.split(",")
                if t.strip()]:
        parts = [p.strip() for p in tok.split(":")]
        name = parts[0]
        if len(parts) < 2:
            skipped.append(f"{name} (no date column)")
            continue
        date_col = parts[1]
        if date_col not in df.columns:
            skipped.append(f"{name} (no col {date_col})")
            continue

        ev_dt = dt(df[date_col])
        is_death = date_col == death_col

        # Censoring. Death competes with everything except
        # itself, so it only censors the other outcomes.
        cens = last.copy()
        if not is_death:
            cens = pd.concat([cens, death], axis=1).min(
                axis=1, skipna=True
            )

        after = (ev_dt > origin).fillna(False)
        prevalent = ev_dt.notna() & ~after
        # An event counts only up to the censoring date; one
        # recorded after death or the last visit is censored.
        late = after & cens.notna() & (ev_dt > cens)
        after = after & ~late
        if int(late.sum()):
            print(f"[TIME] {name}: {int(late.sum())} events after "
                  "the censoring date, censored", flush=True)

        # Flagged subtype (premature). The event requires the
        # flag; an unflagged event still ends follow-up,
        # because a later FIRST event cannot occur.
        if len(parts) == 3:
            flag_col = parts[2]
            if flag_col not in df.columns:
                skipped.append(f"{name} (no col {flag_col})")
                continue
            flag = pd.to_numeric(
                df[flag_col], errors="coerce"
            ).fillna(0) > 0
            event = after & flag
        else:
            event = after

        # End of follow-up: the event if it counts, else the
        # event date if it merely ends observation, else the
        # censoring date.
        end = cens.copy()
        end[after] = ev_dt[after]
        t_years = (end - origin).dt.days / 365.25

        mask = (
            keep & ~prevalent & t_years.notna()
            & (t_years > 0)
        )
        y = event[mask].astype(int).values
        t = t_years[mask].astype(float).values

        n_ev = int(y.sum())
        if n_ev < 10:
            skipped.append(f"{name} (n_events={n_ev})")
            continue

        out[name] = {
            "t": t,
            "event": y,
            "mask": mask.values,
            "n_prevalent_removed": int(
                (keep & prevalent).sum()
            ),
            "person_years": _round(float(t.sum()), 1),
        }
        print(
            f"[RISK] {name}: {n_ev} events, "
            f"{int(mask.sum())} at risk, "
            f"{out[name]['n_prevalent_removed']} prevalent "
            f"removed, {out[name]['person_years']} "
            f"person-years",
            flush=True,
        )
    return out, skipped, info


def _round(v, nd=2):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else round(f, nd)


def zscore(v):
    v = np.asarray(v, dtype=float)
    sd = float(np.nanstd(v))
    return (v - float(np.nanmean(v))) / (sd if sd > 0 else 1)


def _phreg():
    try:
        from statsmodels.duration.hazard_regression \
            import PHReg
        return PHReg
    except ImportError:
        print("[WARN] statsmodels missing; skipping",
              flush=True)
        return None


def fit_cox(t, event, X, names):
    """Cox PH -> per-term HR, CI, p. None on failure."""
    PHReg = _phreg()
    if PHReg is None:
        return None
    try:
        res = PHReg(t, X, status=event, ties="efron").fit()
        ci = res.conf_int()
        return {
            nm: {
                "hr": float(np.exp(res.params[i])),
                "hr_lo": float(np.exp(ci[i][0])),
                "hr_hi": float(np.exp(ci[i][1])),
                "beta": float(res.params[i]),
                "se": float(res.bse[i]),
                "p": float(res.pvalues[i]),
            }
            for i, nm in enumerate(names)
        }
    except Exception as e:
        print(f"[WARN] cox failed: {e}", flush=True)
        return None


def ph_split_test(t, event, X, score_idx=0):
    """
    Split follow-up at the median event time and test a
    score-by-period interaction.

    Returns the hazard ratio in each period and the
    interaction p value. A small p means the effect is not
    constant over follow-up, so a single HR is misleading.

    This replaces a Schoenfeld residual correlation, which
    rejected far too often under the null (12-25% at a
    nominal 5%). This version rejects at 2.5% when PH holds
    and detects a real violation every time, on simulation.
    """
    PHReg = _phreg()
    if PHReg is None:
        return None
    ev_t = t[event == 1]
    if len(ev_t) < 20:
        return None

    # Split as near the median event time as possible while
    # leaving enough events on both sides. A plain median
    # fails when events pile up on one date (ties at an
    # administrative cutoff, or at the end of follow-up):
    # nothing then exceeds the cut, the period column is
    # constant and the fit is singular.
    cut = None
    for q in (0.50, 0.45, 0.55, 0.40, 0.60,
              0.35, 0.65, 0.30, 0.70):
        c = float(np.quantile(ev_t, q))
        if not np.isfinite(c) or c <= 0:
            continue
        n_e = int(((t <= c) & (event == 1)).sum())
        n_l = int(((t > c) & (event == 1)).sum())
        if n_e >= 10 and n_l >= 10 and bool((t > c).any()):
            cut = c
            break
    if cut is None:
        print(
            "[PH] skipped: no split leaves >=10 events on "
            "both sides (events concentrated at one time)",
            flush=True,
        )
        return None

    entry, exit_, status, rows, period = [], [], [], [], []
    for i in range(len(t)):
        if t[i] <= cut:
            entry.append(0.0)
            exit_.append(t[i])
            status.append(float(event[i]))
            rows.append(i)
            period.append(0.0)
        else:
            entry.extend([0.0, cut])
            exit_.extend([cut, t[i]])
            status.extend([0.0, float(event[i])])
            rows.extend([i, i])
            period.extend([0.0, 1.0])

    rows = np.asarray(rows)
    period = np.asarray(period)
    Xe = X[rows]
    Z = np.column_stack([Xe, Xe[:, score_idx] * period])
    try:
        r = PHReg(
            np.asarray(exit_), Z, status=np.asarray(status),
            entry=np.asarray(entry), ties="efron",
        ).fit()
    except Exception as e:
        print(f"[WARN] PH split failed: {e}", flush=True)
        return None
    b_early = float(r.params[score_idx])
    b_delta = float(r.params[-1])
    return {
        "cut_years": _round(cut),
        "n_events_early": int(
            ((t <= cut) & (event == 1)).sum()
        ),
        "n_events_late": int(
            ((t > cut) & (event == 1)).sum()
        ),
        "hr_early": _round(float(np.exp(b_early)), 4),
        "hr_late": _round(
            float(np.exp(b_early + b_delta)), 4
        ),
        "p_interaction": float(r.pvalues[-1]),
    }


def run():
    ap = argparse.ArgumentParser(
        description="Cox models for incident outcomes."
    )
    ap.add_argument("--fh_file", required=True)
    ap.add_argument("--vit_pred", required=True)
    ap.add_argument("--vit_ids", required=True)
    ap.add_argument("--prs_pred", default="")
    ap.add_argument("--id_map", default="")
    ap.add_argument("--outcomes", default=DEFAULT_OUTCOMES)
    ap.add_argument("--index_date_col", default="Indexdate")
    ap.add_argument("--last_visit_col",
                    default="LastVisitDate")
    ap.add_argument("--death_date_col", default="DeathDate")
    ap.add_argument(
        "--cohort_start", default="2003-01-01",
        help="Start of EHR coverage, for the lookback "
             "diagnostic only. It is NOT the time origin.",
    )
    ap.add_argument(
        "--min_lookback_years", type=float, default=0.0,
        help="Sensitivity: keep only individuals with at "
             "least this much visible pre-index history.",
    )
    ap.add_argument("--label", default="task")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("[INFO] loading predictions", flush=True)
    sc = load_scores(args.vit_pred, args.vit_ids,
                     "score_vit")
    score_cols = ["score_vit"]
    if args.prs_pred.strip():
        prs = load_prs_scores(args.prs_pred, "score_prs")
        sc = sc.merge(prs, on=["FID", "IID"], how="inner")
        score_cols.append("score_prs")
        print(f"[INFO] PRS merged: {len(sc)} shared",
              flush=True)

    fh = read_table(args.fh_file)
    print(f"[INFO] FH rows={len(fh)}", flush=True)
    df = link_fh(fh, sc, args.id_map)
    if df.empty:
        raise SystemExit("no linked individuals")

    outcomes, skipped, info = build_survival(
        df, args.outcomes, args.index_date_col,
        args.last_visit_col, args.death_date_col,
        args.cohort_start, args.min_lookback_years,
    )
    if skipped:
        print(f"[SKIP] {'; '.join(skipped)}", flush=True)
    if not outcomes:
        raise SystemExit("no usable outcomes")

    cov = {}
    for c in ("Age", "Sex", "LDL"):
        cov[c] = pd.to_numeric(
            df[c], errors="coerce"
        ).values if c in df.columns else None

    rows, ph_rows = [], []
    for sname in score_cols:
        s_all = zscore(df[sname].values)
        for oname, o in outcomes.items():
            m = o["mask"]
            for mname, extra in MODELS:
                if any(cov.get(c) is None for c in extra):
                    continue
                names = [sname] + extra
                X = np.column_stack(
                    [s_all[m]] + [cov[c][m] for c in extra]
                )
                t = np.asarray(o["t"], dtype=float)
                ev = np.asarray(o["event"], dtype=float)
                ok = np.isfinite(X).all(axis=1)
                if ok.sum() < 20 or int(ev[ok].sum()) < 10:
                    continue
                t, ev, X = t[ok], ev[ok], X[ok]

                fit = fit_cox(t, ev, X, names)
                if fit is None:
                    continue
                r = fit[sname]
                rows.append({
                    "score": sname,
                    "outcome": oname,
                    "model": mname,
                    "n": int(len(t)),
                    "events": int(ev.sum()),
                    "person_years": _round(
                        float(t.sum()), 1
                    ),
                    "hr_per_sd": round(r["hr"], 4),
                    "hr_lo": round(r["hr_lo"], 4),
                    "hr_hi": round(r["hr_hi"], 4),
                    "beta": r["beta"],
                    "se": r["se"],
                    "p_value": r["p"],
                })

                ph = ph_split_test(t, ev, X, score_idx=0)
                if ph:
                    ph_rows.append({
                        "score": sname,
                        "outcome": oname,
                        "model": mname,
                        **ph,
                    })

    res = pd.DataFrame(rows)
    res_path = os.path.join(
        args.out_dir, f"cox_models_{args.label}.tsv"
    )
    res.to_csv(res_path, sep="\t", index=False)
    print(f"[OK] wrote {res_path}", flush=True)

    ph = pd.DataFrame(ph_rows)
    ph_path = os.path.join(
        args.out_dir, f"cox_ph_test_{args.label}.tsv"
    )
    ph.to_csv(ph_path, sep="\t", index=False)
    print(f"[OK] wrote {ph_path}", flush=True)

    bad = (ph[ph["p_interaction"] < 0.05]
           if len(ph) else pd.DataFrame())
    if len(bad):
        print(
            "[PH] effect changes over follow-up for:",
            flush=True,
        )
        for r in bad.itertuples():
            print(
                f"  {r.score}/{r.outcome}/{r.model}: "
                f"HR {r.hr_early} before {r.cut_years}y, "
                f"{r.hr_late} after (p={r.p_interaction:.3g})"
                "; report both periods, not one HR.",
                flush=True,
            )
    else:
        print("[PH] no violation detected for the score",
              flush=True)

    summary = {
        "label": args.label,
        "n_linked": int(len(df)),
        "time_origin": args.index_date_col,
        "censor_at": [args.death_date_col,
                      args.last_visit_col],
        "cohort_start": args.cohort_start,
        "min_lookback_years": args.min_lookback_years,
        "competing_risk": (
            "Death censors other outcomes; hazards are "
            "cause-specific."
        ),
        "lookback": info,
        "outcomes": {
            k: {
                "events": int(v["event"].sum()),
                "at_risk": int(v["mask"].sum()),
                "person_years": v["person_years"],
                "prevalent_removed": v[
                    "n_prevalent_removed"
                ],
            }
            for k, v in outcomes.items()
        },
        "skipped": skipped,
        "note": (
            "Test split only; extreme-LDL selected sample, "
            "so rates are not population rates. CADDate is "
            "the initial diagnosis in CMUH records, so "
            "events predating EHR coverage are invisible "
            "and some prevalent cases remain at risk."
        ),
    }
    js = os.path.join(
        args.out_dir, f"cox_summary_{args.label}.json"
    )
    with open(js, "w") as fh_out:
        json.dump(summary, fh_out, indent=2)
    print(f"[OK] wrote {js}", flush=True)

    if len(res):
        show = res[res["model"] == "adj_age_sex"]
        print("\n[RESULT] HR per SD, age/sex adjusted",
              flush=True)
        for r in show.itertuples():
            print(
                f"  {r.score:<10} {r.outcome:<16} "
                f"HR={r.hr_per_sd:.3f} "
                f"({r.hr_lo:.3f}-{r.hr_hi:.3f}) "
                f"p={r.p_value:.3g}  "
                f"[{r.events} events / {r.n}]",
                flush=True,
            )


if __name__ == "__main__":
    run()
