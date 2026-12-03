#!/usr/bin/env bash
# End-to-end smoke test on synthetic data.
#
# Builds a small cohort with real LD structure, then runs the
# pipeline through the `ldformer` command line: LD blocks, export,
# train, evaluate, comparators, DeLong, attribution, grid metadata
# and scoring, including target cohorts with REF/ALT swapped and
# with variants missing. No cohort access needed.
#
#   bash tests/smoke_test.sh [workdir]
#
# Needs plink2, pgenlib and the package installed. Takes under a
# minute on a laptop. 

set -euo pipefail

WORK="${1:-$(mktemp -d)}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$WORK"
echo "[SMOKE] workdir: $WORK"

command -v plink2 >/dev/null || { echo "plink2 not on PATH"; exit 1; }

# ---- 1. synthetic cohort ------------------------------------
python3 "$HERE/tests/make_synthetic_cohort.py" \
  --out_dir "$WORK" --n_samples 1200

# A VCF carries no sample IDs beyond IID and no sex, so go via a
# .bed the way a real run does: that is where FID and sex come
# from. plink2 drops an all-zero FID column, so set FID = IID.
plink2 --vcf "$WORK/cohort.vcf" --make-bed --out "$WORK/raw" \
  >/dev/null 2>&1
awk 'BEGIN{OFS="\t"}
     {n = substr($2, 2) + 0;
      print $2, $2, 0, 0, (n % 2 == 0 ? 1 : 2), -9}' \
  "$WORK/raw.fam" > "$WORK/raw.fam.new"
mv "$WORK/raw.fam.new" "$WORK/raw.fam"
plink2 --bfile "$WORK/raw" --make-pgen --sort-vars \
  --out "$WORK/cohort" >/dev/null 2>&1
cp "$WORK/raw.bed" "$WORK/cohort.bed"
cp "$WORK/raw.bim" "$WORK/cohort.bim"
cp "$WORK/raw.fam" "$WORK/cohort.fam"

# ---- 2. config ----------------------------------------------
cat > "$WORK/base.yaml" <<YAML
inputs:
  genotype_prefix: $WORK/cohort
  phenotype_tsv: $WORK/phenotype.tsv
  gwas_catalog: $WORK/gwas_catalog.tsv
  vep_table: $WORK/vep.tsv
output_root: $WORK/out
blocks:
  search_window_bp: 300000
  lead_expand_r2: 0.10
  within_locus_r2: 0.80
  catalogue_columns:
    rsid: rsid
    chrom: CHR
    pos: POS
    trait: TRAIT
    pvalue: PVALUE
    study: STUDY
export:
  pad_cutoff: p95
  shard_size: 128
  seed: 42
  split: {train_frac: 0.70, val_frac: 0.15, test_frac: 0.15}
  tasks:
    - {name: ldl_190_vs_100, low_threshold: 100, high_threshold: 190}
model: {d_model: 64, n_layers: 2, n_heads: 4, n_registers: 2,
        mlp_hidden: 128, token_dim: 16, tokenizer_mode: hierarchical,
        proj_dropout: 0.1, tr_dropout: 0.1}
train: {epochs: 3, batch_size: 32, accum_steps: 1, lr: 0.001,
        warmup_epochs: 1, weight_decay: 0.01, clip_norm: 10,
        amp: false, seed: 42}
compute: {device: cpu, threads: 4, memory_mb: 4000}
YAML

C="--config $WORK/base.yaml"
META="$WORK/out/metadata/ldl_190_vs_100"

# ---- 3. the pipeline ----------------------------------------
for stage in blocks export train evaluate baselines compare \
             attribute metadata; do
  echo
  echo "[SMOKE] --- $stage ---"
  ldformer "$stage" $C
done

# ---- 4. scoring target cohorts ------------------------------
# Built from the training cohort: one with REF/ALT swapped (and
# genotypes recoded) at 20 model variants, one with 10 model
# variants removed. Scored with the inference-only weights.
awk -F'\t' 'NR > 1 && $3 == 0 {print $6 "\t" $8}' \
  "$META/grid_variants.tsv" | head -20 > "$WORK/swap.txt"
awk -F'\t' 'NR > 1 && $3 == 1 {print $6}' \
  "$META/grid_variants.tsv" | head -10 > "$WORK/drop.txt"
plink2 --pfile "$WORK/cohort" --ref-allele force "$WORK/swap.txt" 2 1 \
  --make-pgen --out "$WORK/swapped" >/dev/null 2>&1
plink2 --pfile "$WORK/cohort" --exclude "$WORK/drop.txt" \
  --make-pgen --out "$WORK/missing" >/dev/null 2>&1

for target in cohort swapped missing; do
  { cat "$WORK/base.yaml"; cat <<YAML; } > "$WORK/score_$target.yaml"
score:
  checkpoint: $META/weights.pt
  meta_pt: $META/grid_metadata.pt
  genotype_prefix: $WORK/$target
  phenotype_tsv: $WORK/phenotype.tsv
YAML
  echo
  echo "[SMOKE] --- score $target ---"
  ldformer score --config "$WORK/score_$target.yaml"
done

# Metadata for one task must be refused for another.
if python3 -m ldformer.scoring.apply --meta_pt "$META/grid_metadata.pt" \
     --ckpt "$META/weights.pt" --ext_pfile_prefix "$WORK/cohort" \
     --ext_pheno_tsv "$WORK/phenotype.tsv" --task normal100vshigh160 \
     --out_dir "$WORK/mismatch" --device cpu --allow_cpu \
     >/dev/null 2>&1; then
  echo "scoring accepted a task that does not match the metadata"
  exit 1
fi

# ---- 5. checks ----------------------------------------------
echo
echo "[SMOKE] --- checks ---"
python3 - "$WORK" <<'PY'
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

work = Path(sys.argv[1])
blocks = work / "out" / "blocks"
export = work / "out" / "export" / "ldl_190_vs_100"

def need(path):
    assert path.exists(), f"missing output: {path}"
    print(f"  ok  {path.relative_to(work)}")

need(blocks / "components" / "blocks.tsv")
need(blocks / "components" / "variant_to_block.tsv")
need(blocks / "pruned_leads" / "lead_snps_pruned.tsv")
need(export / "meta.pt")
need(work / "out" / "train" / "ldl_190_vs_100" / "best.pt")

n_blocks = sum(1 for _ in open(
    blocks / "components" / "blocks.tsv")) - 1
assert n_blocks > 0, "no LD blocks were built"
print(f"  ok  {n_blocks} LD blocks")

ev = work / "out" / "evaluate" / "ldl_190_vs_100"
summary = json.loads((ev / "test_metrics_summary.json").read_text())
auroc = summary["auroc"]
assert math.isfinite(auroc) and 0 <= auroc <= 1, auroc
prob = pd.read_csv(ev / "test_predictions.tsv", sep="\t")["y_prob"]
assert np.isfinite(prob).all() and prob.between(0, 1).all()
assert "threshold_val_best_f1" in summary, "no validation threshold"
print(f"  ok  test AUROC {auroc:.3f}, predictions finite")

from ldformer.compat import torch_load
meta = torch_load(export / "meta.pt")
assert meta["lead_snps_tsv"], "export did not filter to lead blocks"
print(f"  ok  {meta['P']} blocks with a retained lead on the grid")

grid = torch_load(
    work / "out" / "metadata" / "ldl_190_vs_100" / "grid_metadata.pt")
allowed = {"schema_version", "P", "n_max", "pad_cutoff",
           "patch_offsets", "patch_n_snps", "binary_low_threshold",
           "binary_high_threshold", "grid_variants", "grid_sha256",
           "cov_fit", "cov_names"}
extra = set(grid) - allowed
assert not extra, f"grid metadata exports extra keys: {extra}"
print("  ok  grid metadata holds allowlisted keys only")

weights = torch_load(work / "out" / "metadata" / "ldl_190_vs_100"
                     / "weights.pt")
assert set(weights) == {"model", "args", "grid_sha256"}, set(weights)
assert weights["grid_sha256"] == grid["grid_sha256"]
assert not any("/" in str(v) for v in weights["args"].values())
print("  ok  inference-only weights hold no optimiser state or paths")

def scored(target):
    d = work / "out" / "score" / target / "ldl_190_vs_100"
    vm = json.loads(
        (d / "ext_metrics_summary.json").read_text())["variant_mapping"]
    pred = pd.read_csv(d / "ext_predictions.tsv", sep="\t")
    assert np.isfinite(pred["y_prob"]).all(), target
    return vm, pred.set_index("IID")["y_prob"]

n_swap = sum(1 for _ in open(work / "swap.txt"))
n_drop = sum(1 for _ in open(work / "drop.txt"))
vm, base = scored("cohort")
assert vm["used_match_rate"] == 1.0 and vm["n_matched_flipped"] == 0
print(f"  ok  scoring matched {vm['n_used_matched']}/{vm['n_used']}"
      " model input variants")

vm, swapped = scored("swapped")
assert vm["n_matched_flipped"] == n_swap and vm["n_missing"] == 0, vm
assert np.allclose(swapped[base.index], base, atol=1e-6)
print(f"  ok  {n_swap} REF/ALT swaps recoded; predictions unchanged")

vm, missing = scored("missing")
assert vm["n_missing"] == n_drop, vm
assert vm["n_used_matched"] == vm["n_used"] - n_drop, vm
print(f"  ok  {n_drop} missing variants masked")
print("  ok  each target cohort scored to its own directory")
PY

echo
echo "[SMOKE] PASS"
