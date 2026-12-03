#!/usr/bin/env bash
set -euo pipefail

# Purpose:
#   LD-prune (clump-like) the lead SNP feature set before downstream modeling.
#
# Why:
#   Only the lead set is pruned, not all cohort variants.
#   This removes highly redundant lead features while keeping representative SNPs.
#
# Method:
#   1) Extract lead SNP IDs from lead_snps_in_cohort table.
#   2) Build temporary lead-only pgen.
#   3) Run PLINK2 indep-pairwise on that lead-only set.
#   4) Export:
#      - lead_ids_kept.txt
#      - lead_ids_removed.txt
#      - lead_snps_pruned.tsv
#      - lead_clump_qc.tsv
#
# Notes:
#   - This is LD pruning (pairwise) rather than p-value clumping.
#   - Default parameters are conservative for "merge similar leads":
#       window=999999, step=1, r2=0.8

usage() {
  cat <<'EOF'
Usage:
  bash prune_leads.sh \
    --pfile_prefix /path/to/cohort_from_bed \
    --lead_snps_in_cohort /path/to/lead_snps_in_cohort.tsv \
    --out_dir /path/to/pruned_leads \
    [--ld_window 999999] [--ld_step 1] [--ld_r2 0.8] [--threads 8]

Required:
  --pfile_prefix          PLINK2 pfile prefix (.pgen/.pvar/.psam)
  --lead_snps_in_cohort   Lead SNP table from blocks/match.py
  --out_dir               Output directory

Optional:
  --ld_window             indep-pairwise window variant count (default: 999999)
  --ld_step               indep-pairwise step size (default: 1)
  --ld_r2                 indep-pairwise r2 threshold (default: 0.8)
  --threads               PLINK2 threads (default: 8)
EOF
}

PFILE_PREFIX=""
LEAD_SNPS=""
OUT_DIR=""
LD_WINDOW="999999"
LD_STEP="1"
LD_R2="0.8"
THREADS="8"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pfile_prefix) PFILE_PREFIX="$2"; shift 2 ;;
    --lead_snps_in_cohort) LEAD_SNPS="$2"; shift 2 ;;
    --out_dir) OUT_DIR="$2"; shift 2 ;;
    --ld_window) LD_WINDOW="$2"; shift 2 ;;
    --ld_step) LD_STEP="$2"; shift 2 ;;
    --ld_r2) LD_R2="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "${PFILE_PREFIX}" || -z "${LEAD_SNPS}" || -z "${OUT_DIR}" ]]; then
  echo "ERROR: Missing required arguments." >&2
  usage
  exit 1
fi

for fp in "${PFILE_PREFIX}.pgen" "${PFILE_PREFIX}.pvar" "${PFILE_PREFIX}.psam" "${LEAD_SNPS}"; do
  if [[ ! -f "${fp}" ]]; then
    echo "ERROR: Missing input file: ${fp}" >&2
    exit 1
  fi
done

command -v plink2 >/dev/null 2>&1 || { echo "ERROR: plink2 not found in PATH" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found in PATH" >&2; exit 1; }

mkdir -p "${OUT_DIR}"
TMP_DIR="${OUT_DIR}/tmp"
mkdir -p "${TMP_DIR}"

LEAD_IDS_TXT="${OUT_DIR}/lead_ids_input.txt"
KEPT_IDS_TXT="${OUT_DIR}/lead_ids_kept.txt"
REMOVED_IDS_TXT="${OUT_DIR}/lead_ids_removed.txt"
PRUNED_TSV="${OUT_DIR}/lead_snps_pruned.tsv"
QC_TSV="${OUT_DIR}/lead_clump_qc.tsv"

echo "[INFO] extracting lead SNP IDs from: ${LEAD_SNPS}"
python3 - "${LEAD_SNPS}" "${LEAD_IDS_TXT}" <<'PY'
import sys
import pandas as pd

inp, outp = sys.argv[1], sys.argv[2]
df = pd.read_csv(inp, sep="\t", dtype=str)
df.columns = [c.strip() for c in df.columns]
for c in ("plink_id", "variant_id", "lead_rsid"):
    if c in df.columns:
        ids = df[c].dropna().astype(str).str.strip()
        ids = ids[ids != ""].drop_duplicates()
        if len(ids):
            ids.to_csv(outp, index=False, header=False)
            print(f"[INFO] id_col={c} n_ids={len(ids)}")
            raise SystemExit(0)
raise SystemExit("No usable ID column found in lead table (need one of: plink_id, variant_id, lead_rsid)")
PY

echo "[INFO] building temporary lead-only pgen"
plink2 \
  --pfile "${PFILE_PREFIX}" \
  --extract "${LEAD_IDS_TXT}" \
  --make-pgen \
  --out "${TMP_DIR}/lead_only" \
  --threads "${THREADS}"

echo "[INFO] LD-pruning lead set with indep-pairwise (window=${LD_WINDOW}, step=${LD_STEP}, r2=${LD_R2})"
plink2 \
  --pfile "${TMP_DIR}/lead_only" \
  --indep-pairwise "${LD_WINDOW}" "${LD_STEP}" "${LD_R2}" \
  --out "${TMP_DIR}/lead_prune" \
  --threads "${THREADS}"

cp "${TMP_DIR}/lead_prune.prune.in" "${KEPT_IDS_TXT}"
cp "${TMP_DIR}/lead_prune.prune.out" "${REMOVED_IDS_TXT}"

echo "[INFO] creating pruned lead table: ${PRUNED_TSV}"
python3 - "${LEAD_SNPS}" "${KEPT_IDS_TXT}" "${PRUNED_TSV}" "${QC_TSV}" "${LD_WINDOW}" "${LD_STEP}" "${LD_R2}" <<'PY'
import sys
import pandas as pd

lead_fp, keep_fp, out_fp, qc_fp, ld_window, ld_step, ld_r2 = sys.argv[1:8]
lead = pd.read_csv(lead_fp, sep="\t", dtype=str)
lead.columns = [c.strip() for c in lead.columns]
keep = pd.read_csv(keep_fp, header=None, dtype=str)[0].astype(str).str.strip()
keep_set = set(keep.tolist())

id_col = None
for c in ("plink_id", "variant_id", "lead_rsid"):
    if c in lead.columns:
        id_col = c
        break
if id_col is None:
    raise SystemExit("lead table has no ID column among plink_id/variant_id/lead_rsid")

lead_id = lead[id_col].astype(str).str.strip()
pruned = lead[lead_id.isin(keep_set)].copy()
removed = lead[~lead_id.isin(keep_set)].copy()
pruned.to_csv(out_fp, sep="\t", index=False)

rows = [
    ("ld_clump", "id_col", id_col),
    ("ld_clump", "ld_window", ld_window),
    ("ld_clump", "ld_step", ld_step),
    ("ld_clump", "ld_r2", ld_r2),
    ("ld_clump", "n_input_leads", str(len(lead))),
    ("ld_clump", "n_kept_leads", str(len(pruned))),
    ("ld_clump", "n_removed_leads", str(len(removed))),
    ("ld_clump", "kept_fraction", f"{(len(pruned)/max(1,len(lead))):.6f}"),
]
pd.DataFrame(rows, columns=["stage", "metric", "value"]).to_csv(qc_fp, sep="\t", index=False)
print(f"[INFO] n_input={len(lead)} n_kept={len(pruned)} n_removed={len(removed)}")
PY

echo "[DONE] wrote:"
echo "  ${LEAD_IDS_TXT}"
echo "  ${KEPT_IDS_TXT}"
echo "  ${REMOVED_IDS_TXT}"
echo "  ${PRUNED_TSV}"
echo "  ${QC_TSV}"

