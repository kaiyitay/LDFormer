#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Compute within-merged-locus pairwise LD using plink2.

Normalized outputs
------------------
- pairwise_ld_within_locus.tsv
  Columns:
    merged_locus_id var_idx_a var_idx_b variant_id_a variant_id_b chrom pos_a pos_b r2
- pairwise_ld_qc.tsv
EOF
}

PFILE_PREFIX=""
BFILE_PREFIX=""
VARIANT_TO_MERGED=""
OUT_DIR=""
R2="0.8"
THREADS="1"
MEMORY_MB=""
LD_WINDOW="20000"
LD_WINDOW_KB="1000"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pfile_prefix) PFILE_PREFIX="$2"; shift 2 ;;
    --bfile_prefix) BFILE_PREFIX="$2"; shift 2 ;;
    --variant_to_merged_locus) VARIANT_TO_MERGED="$2"; shift 2 ;;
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

[[ -n "$VARIANT_TO_MERGED" && -n "$OUT_DIR" ]] || { usage >&2; exit 1; }
[[ -n "$PFILE_PREFIX" || -n "$BFILE_PREFIX" ]] || { echo "Provide --pfile_prefix or --bfile_prefix" >&2; exit 1; }
command -v plink2 >/dev/null 2>&1 || { echo "plink2 not found in PATH" >&2; exit 1; }

mkdir -p "$OUT_DIR"
TMP_DIR="$OUT_DIR/tmp"
mkdir -p "$TMP_DIR"

export VARIANT_TO_MERGED TMP_DIR
python3 - <<'PY'
import os
from pathlib import Path
import pandas as pd

df = pd.read_csv(os.environ["VARIANT_TO_MERGED"], sep="\t")
tmp_dir = Path(os.environ["TMP_DIR"])
for merged_locus_id, sub in df.groupby("merged_locus_id", sort=False):
    path = tmp_dir / ("%s.extract.txt" % merged_locus_id)
    id_col = "plink_id" if "plink_id" in sub.columns else ("rsid" if "rsid" in sub.columns else "variant_id")
    sub[id_col].astype(str).drop_duplicates().to_csv(path, index=False, header=False)
PY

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

for EXTRACT_FILE in "$TMP_DIR"/*.extract.txt; do
  BASENAME="$(basename "$EXTRACT_FILE" .extract.txt)"
  plink2 \
    "${GENO_ARGS[@]}" \
    --extract "$EXTRACT_FILE" \
    --r2-unphased \
    --ld-window "$LD_WINDOW" \
    --ld-window-kb "$LD_WINDOW_KB" \
    --ld-window-r2 "$R2" \
    --threads "$THREADS" \
    "${MEMORY_ARGS[@]}" \
    --out "$TMP_DIR/$BASENAME"
done

export OUT_DIR TMP_DIR R2 VARIANT_TO_MERGED
python3 - <<'PY'
import os
import subprocess
from io import StringIO
from pathlib import Path

import pandas as pd

tmp_dir = Path(os.environ["TMP_DIR"])
variant_map = pd.read_csv(os.environ["VARIANT_TO_MERGED"], sep="\t")
if "chrom" not in variant_map.columns:
    if "variant_id" in variant_map.columns:
        variant_map["chrom"] = variant_map["variant_id"].astype(str).str.split(":").str[0]
    else:
        variant_map["chrom"] = ""
if "pos" not in variant_map.columns:
    if "variant_id" in variant_map.columns:
        variant_map["pos"] = pd.to_numeric(variant_map["variant_id"].astype(str).str.split(":").str[1], errors="coerce")
    else:
        variant_map["pos"] = pd.NA
variant_map["var_idx"] = pd.to_numeric(variant_map["var_idx"], errors="coerce")
variant_map["pos"] = pd.to_numeric(variant_map["pos"], errors="coerce")
variant_map = variant_map.dropna(subset=["var_idx", "pos"]).copy()
variant_map["var_idx"] = variant_map["var_idx"].astype(int)
variant_map["pos"] = variant_map["pos"].astype(int)
id_col = "plink_id" if "plink_id" in variant_map.columns else ("rsid" if "rsid" in variant_map.columns else "variant_id")
variant_lookup = variant_map[["merged_locus_id", "var_idx", "variant_id", id_col, "chrom", "pos"]].drop_duplicates()
rows = []
for path in sorted(tmp_dir.glob("*.vcor")) + sorted(tmp_dir.glob("*.vcor.zst")):
    merged_locus_id = path.name.split(".vcor")[0]
    if path.suffix == ".zst":
        text = subprocess.check_output(["zstd", "-dc", str(path)], text=True)
        df = pd.read_csv(StringIO(text), sep=r"\s+")
    else:
        df = pd.read_csv(path, sep=r"\s+")
    r2_col = None
    for candidate in ["R2", "UNPHASED_R2", "PHASED_R2"]:
        if candidate in df.columns:
            r2_col = candidate
            break
    if r2_col is None:
        continue
    sub = df[["ID_A", "ID_B", r2_col]].rename(columns={r2_col: "r2"})
    sub["merged_locus_id"] = merged_locus_id
    rows.append(sub)

if rows:
    ld = pd.concat(rows, axis=0, ignore_index=True)
    a = variant_lookup.rename(columns={id_col: "ID_A", "var_idx": "var_idx_a", "pos": "pos_a", "variant_id": "variant_id_a"})
    b = variant_lookup.rename(columns={id_col: "ID_B", "var_idx": "var_idx_b", "pos": "pos_b", "variant_id": "variant_id_b"})
    out = ld.merge(a[["merged_locus_id", "ID_A", "var_idx_a", "chrom", "pos_a"]], on=["merged_locus_id", "ID_A"], how="left")
    out = out.merge(b[["merged_locus_id", "ID_B", "var_idx_b", "variant_id_b", "pos_b"]], on=["merged_locus_id", "ID_B"], how="left")
    out = out.merge(a[["merged_locus_id", "ID_A", "variant_id_a"]], on=["merged_locus_id", "ID_A"], how="left")
    out = out[["merged_locus_id", "var_idx_a", "var_idx_b", "variant_id_a", "variant_id_b", "chrom", "pos_a", "pos_b", "r2"]]
    out = out.sort_values(["merged_locus_id", "r2", "pos_a", "pos_b"], ascending=[True, False, True, True]).reset_index(drop=True)
else:
    out = pd.DataFrame(columns=["merged_locus_id", "var_idx_a", "var_idx_b", "variant_id_a", "variant_id_b", "chrom", "pos_a", "pos_b", "r2"])

out.to_csv(Path(os.environ["OUT_DIR"]) / "pairwise_ld_within_locus.tsv", sep="\t", index=False)
qc = pd.DataFrame(
    [
        {"stage": "pairwise_ld", "metric": "ld_rows_retained", "value": len(out)},
        {"stage": "pairwise_ld", "metric": "merged_loci_with_ld", "value": out["merged_locus_id"].nunique() if len(out) else 0},
        {"stage": "pairwise_ld", "metric": "r2_threshold", "value": float(os.environ["R2"])},
    ]
)
qc.to_csv(Path(os.environ["OUT_DIR"]) / "pairwise_ld_qc.tsv", sep="\t", index=False)
PY
