#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Compute lead-to-candidate LD using plink2 and normalize the output.

Expected inputs
---------------
- --pfile_prefix: PLINK2 pfile prefix for the cohort
- --lead_snps_in_cohort: TSV from blocks/match.py
- --lead_variant_candidates: TSV from blocks/candidates.py

Expected normalized outputs
---------------------------
- lead_variant_ld.tsv
  Columns:
    lead_id lead_rsid lead_var_idx lead_variant_id var_idx variant_id chrom pos r2
- lead_variant_ld_per_lead_summary.tsv
  Columns:
    lead_id lead_rsid lead_var_idx lead_variant_id chrom lead_pos n_ld_partners
    n_variants_including_lead locus_start locus_end locus_span_bp mean_r2 median_r2 max_r2
- lead_variant_ld_qc.tsv

PLINK2 assumptions
------------------
- Uses `--r2-unphased`.
- It writes a temporary `plink2` `.vcor` or `.vcor.zst` text output and then
  normalizes it into a stable TSV.
- Common PLINK2 LD columns are handled: `ID_A`, `ID_B`, and one of `R2`,
  `UNPHASED_R2`, or `PHASED_R2`.
EOF
}

PFILE_PREFIX=""
BFILE_PREFIX=""
LEADS=""
CANDIDATES=""
OUT_DIR=""
R2="0.1"
THREADS="1"
MEMORY_MB=""
LD_WINDOW="20000"
LD_WINDOW_KB="1000"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pfile_prefix) PFILE_PREFIX="$2"; shift 2 ;;
    --bfile_prefix) BFILE_PREFIX="$2"; shift 2 ;;
    --lead_snps_in_cohort) LEADS="$2"; shift 2 ;;
    --lead_variant_candidates) CANDIDATES="$2"; shift 2 ;;
    --out_dir) OUT_DIR="$2"; shift 2 ;;
    --r2) R2="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --memory_mb) MEMORY_MB="$2"; shift 2 ;;
    --ld_window) LD_WINDOW="$2"; shift 2 ;;
    --ld_window_kb) LD_WINDOW_KB="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
  esac
done

[[ -n "$LEADS" && -n "$CANDIDATES" && -n "$OUT_DIR" ]] || { usage >&2; exit 1; }
[[ -n "$PFILE_PREFIX" || -n "$BFILE_PREFIX" ]] || { echo "Provide --pfile_prefix or --bfile_prefix" >&2; exit 1; }
command -v plink2 >/dev/null 2>&1 || { echo "plink2 not found in PATH" >&2; exit 1; }

mkdir -p "$OUT_DIR"
TMP_DIR="$OUT_DIR/tmp"
mkdir -p "$TMP_DIR"

LEAD_IDS="$TMP_DIR/lead_ids.txt"
CANDIDATE_IDS="$TMP_DIR/candidate_ids.txt"
export LEADS CANDIDATES LEAD_IDS CANDIDATE_IDS

python3 - <<'PY'
import os
import pandas as pd

leads = pd.read_csv(os.environ["LEADS"], sep="\t")
candidates = pd.read_csv(os.environ["CANDIDATES"], sep="\t")
if "plink_id" in leads.columns:
    lead_ids = leads["plink_id"].fillna("").astype(str)
elif "cohort_rsid" in leads.columns:
    lead_ids = leads["cohort_rsid"].fillna("").astype(str)
else:
    lead_ids = leads["variant_id"].astype(str)
lead_ids = lead_ids[lead_ids != ""].drop_duplicates()
lead_ids.to_csv(os.environ["LEAD_IDS"], index=False, header=False)
candidate_id_col = "plink_id" if "plink_id" in candidates.columns else ("rsid" if "rsid" in candidates.columns else "variant_id")
candidates[candidate_id_col].fillna("").astype(str).replace("", pd.NA).dropna().drop_duplicates().to_csv(os.environ["CANDIDATE_IDS"], index=False, header=False)
PY

PLINK_OUT="$TMP_DIR/lead_variant_ld_raw"
MEMORY_ARGS=()
if [[ -n "$MEMORY_MB" ]]; then
  MEMORY_ARGS=(--memory "$MEMORY_MB")
fi

GENO_ARGS=()
if [[ -n "$PFILE_PREFIX" ]]; then
  GENO_ARGS=(--pfile "$PFILE_PREFIX")
else
  GENO_ARGS=(--bfile "$BFILE_PREFIX")
fi

plink2 \
  "${GENO_ARGS[@]}" \
  --extract "$CANDIDATE_IDS" \
  --ld-snp-list "$LEAD_IDS" \
  --r2-unphased \
  --ld-window "$LD_WINDOW" \
  --ld-window-kb "$LD_WINDOW_KB" \
  --ld-window-r2 "$R2" \
  --threads "$THREADS" \
  "${MEMORY_ARGS[@]}" \
  --out "$PLINK_OUT"

RAW_LD=""
if [[ -f "${PLINK_OUT}.vcor" ]]; then
  RAW_LD="${PLINK_OUT}.vcor"
elif [[ -f "${PLINK_OUT}.vcor.zst" ]]; then
  RAW_LD="${PLINK_OUT}.vcor.zst"
else
  echo "Could not find PLINK2 LD output under ${PLINK_OUT}.vcor*" >&2
  exit 1
fi

export RAW_LD OUT_DIR R2
python3 - <<'PY'
import json
import os
import subprocess
from pathlib import Path

import pandas as pd

raw_ld = os.environ["RAW_LD"]
out_dir = Path(os.environ["OUT_DIR"])
r2_threshold = float(os.environ["R2"])

if raw_ld.endswith(".zst"):
    text = subprocess.check_output(["zstd", "-dc", raw_ld], text=True)
    from io import StringIO
    ld = pd.read_csv(StringIO(text), sep=r"\s+")
else:
    ld = pd.read_csv(raw_ld, sep=r"\s+")

r2_col = None
for candidate in ["R2", "UNPHASED_R2", "PHASED_R2"]:
    if candidate in ld.columns:
        r2_col = candidate
        break
if r2_col is None:
    raise ValueError("Could not find LD r2 column in raw file.")

leads = pd.read_csv(out_dir / "tmp" / "lead_ids.txt", header=None, names=["lead_lookup"])
lead_meta = pd.read_csv(os.environ["LEADS"], sep="\t")
candidate_meta = pd.read_csv(os.environ["CANDIDATES"], sep="\t")
lead_name_col = "plink_id" if "plink_id" in lead_meta.columns else ("cohort_rsid" if "cohort_rsid" in lead_meta.columns else "variant_id")
lead_cols = [lead_name_col, "lead_id", "lead_rsid", "var_idx", "variant_id"]
if "plink_id" in lead_meta.columns and "plink_id" not in lead_cols:
    lead_cols.append("plink_id")
lead_keyed = lead_meta[lead_cols].copy().rename(
    columns={lead_name_col: "ID_A", "var_idx": "lead_var_idx", "variant_id": "lead_variant_id"}
)
candidate_id_col = "plink_id" if "plink_id" in candidate_meta.columns else ("rsid" if "rsid" in candidate_meta.columns else "variant_id")
candidate_keyed = candidate_meta[[candidate_id_col, "variant_id", "var_idx", "chrom", "pos"]].drop_duplicates().rename(columns={candidate_id_col: "ID_B"})
out = ld.merge(lead_keyed, on="ID_A", how="left").merge(candidate_keyed, on="ID_B", how="left")
out = out.rename(columns={"ID_B": "plink_id", r2_col: "r2"})
out["r2"] = pd.to_numeric(out["r2"], errors="coerce")
out = out[out["r2"] >= r2_threshold].copy()
out["var_idx"] = out["var_idx"].astype("Int64")
out = out[["lead_id", "lead_rsid", "lead_var_idx", "lead_variant_id", "var_idx", "variant_id", "plink_id", "chrom", "pos", "r2"]]
out = out.sort_values(["lead_id", "r2", "chrom", "pos"], ascending=[True, False, True, True]).reset_index(drop=True)
out.to_csv(out_dir / "lead_variant_ld.tsv", sep="\t", index=False)

lead_pos_col = "pos" if "pos" in lead_meta.columns else "lead_pos"
lead_chrom_col = "chrom" if "chrom" in lead_meta.columns else "lead_chrom"
lead_base = lead_meta[["lead_id", "lead_rsid", "var_idx", "variant_id", lead_chrom_col, lead_pos_col]].copy()
lead_base = lead_base.rename(
    columns={
        "var_idx": "lead_var_idx",
        "variant_id": "lead_variant_id",
        lead_chrom_col: "chrom",
        lead_pos_col: "lead_pos",
    }
)
lead_base["lead_pos"] = pd.to_numeric(lead_base["lead_pos"], errors="coerce")

if len(out):
    per_lead = (
        out.groupby(["lead_id", "lead_rsid", "lead_var_idx", "lead_variant_id", "chrom"], as_index=False)
        .agg(
            n_ld_partners=("var_idx", "nunique"),
            locus_start=("pos", "min"),
            locus_end=("pos", "max"),
            mean_r2=("r2", "mean"),
            median_r2=("r2", "median"),
            max_r2=("r2", "max"),
        )
    )
else:
    per_lead = pd.DataFrame(columns=["lead_id", "lead_rsid", "lead_var_idx", "lead_variant_id", "chrom", "n_ld_partners", "locus_start", "locus_end", "mean_r2", "median_r2", "max_r2"])

per_lead = lead_base.merge(per_lead, on=["lead_id", "lead_rsid", "lead_var_idx", "lead_variant_id", "chrom"], how="left")
per_lead["n_ld_partners"] = pd.to_numeric(per_lead["n_ld_partners"], errors="coerce").fillna(0).astype(int)
per_lead["locus_start"] = pd.to_numeric(per_lead["locus_start"], errors="coerce").fillna(per_lead["lead_pos"]).astype(int)
per_lead["locus_end"] = pd.to_numeric(per_lead["locus_end"], errors="coerce").fillna(per_lead["lead_pos"]).astype(int)
per_lead["n_variants_including_lead"] = per_lead["n_ld_partners"] + 1
per_lead["locus_start"] = per_lead[["locus_start", "lead_pos"]].min(axis=1).astype(int)
per_lead["locus_end"] = per_lead[["locus_end", "lead_pos"]].max(axis=1).astype(int)
per_lead["locus_span_bp"] = per_lead["locus_end"] - per_lead["locus_start"]
for col in ["mean_r2", "median_r2", "max_r2"]:
    per_lead[col] = pd.to_numeric(per_lead[col], errors="coerce")
per_lead = per_lead[
    [
        "lead_id",
        "lead_rsid",
        "lead_var_idx",
        "lead_variant_id",
        "chrom",
        "lead_pos",
        "n_ld_partners",
        "n_variants_including_lead",
        "locus_start",
        "locus_end",
        "locus_span_bp",
        "mean_r2",
        "median_r2",
        "max_r2",
    ]
].sort_values(["chrom", "lead_pos", "lead_id"]).reset_index(drop=True)
per_lead.to_csv(out_dir / "lead_variant_ld_per_lead_summary.tsv", sep="\t", index=False)

def q(series, quantile):
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if len(vals) == 0:
        return 0.0
    return float(vals.quantile(quantile))

qc = pd.DataFrame(
    [
        {"stage": "lead_variant_ld", "metric": "ld_rows_retained", "value": len(out)},
        {"stage": "lead_variant_ld", "metric": "unique_leads_with_ld", "value": out["lead_id"].nunique() if len(out) else 0},
        {"stage": "lead_variant_ld", "metric": "unique_variants_with_ld", "value": out["var_idx"].nunique() if len(out) else 0},
        {"stage": "lead_variant_ld", "metric": "r2_threshold", "value": r2_threshold},
        {"stage": "lead_variant_ld", "metric": "leads_total", "value": len(per_lead)},
        {"stage": "lead_variant_ld", "metric": "leads_with_any_ld_partner", "value": int((per_lead["n_ld_partners"] > 0).sum())},
        {"stage": "lead_variant_ld", "metric": "mean_variants_including_lead", "value": float(per_lead["n_variants_including_lead"].mean()) if len(per_lead) else 0.0},
        {"stage": "lead_variant_ld", "metric": "median_variants_including_lead", "value": float(per_lead["n_variants_including_lead"].median()) if len(per_lead) else 0.0},
        {"stage": "lead_variant_ld", "metric": "p90_variants_including_lead", "value": q(per_lead["n_variants_including_lead"], 0.90)},
        {"stage": "lead_variant_ld", "metric": "p95_variants_including_lead", "value": q(per_lead["n_variants_including_lead"], 0.95)},
        {"stage": "lead_variant_ld", "metric": "max_variants_including_lead", "value": int(per_lead["n_variants_including_lead"].max()) if len(per_lead) else 0},
        {"stage": "lead_variant_ld", "metric": "mean_locus_span_bp", "value": float(per_lead["locus_span_bp"].mean()) if len(per_lead) else 0.0},
        {"stage": "lead_variant_ld", "metric": "median_locus_span_bp", "value": float(per_lead["locus_span_bp"].median()) if len(per_lead) else 0.0},
        {"stage": "lead_variant_ld", "metric": "p90_locus_span_bp", "value": q(per_lead["locus_span_bp"], 0.90)},
        {"stage": "lead_variant_ld", "metric": "p95_locus_span_bp", "value": q(per_lead["locus_span_bp"], 0.95)},
        {"stage": "lead_variant_ld", "metric": "max_locus_span_bp", "value": int(per_lead["locus_span_bp"].max()) if len(per_lead) else 0},
        {"stage": "lead_variant_ld", "metric": "median_mean_r2", "value": float(pd.to_numeric(per_lead["mean_r2"], errors="coerce").median()) if len(per_lead) else 0.0},
    ]
)
qc.to_csv(out_dir / "lead_variant_ld_qc.tsv", sep="\t", index=False)
PY
