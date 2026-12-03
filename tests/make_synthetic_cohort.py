#!/usr/bin/env python3
"""Generate a small synthetic cohort for the smoke test.

Writes a VCF with genuine LD structure -- correlated variants
around each lead -- plus a phenotype table, a lead-SNP list and
an age table. Nothing here resembles real data; it exists so the
pipeline can be exercised end to end without cohort access.

    python3 tests/make_synthetic_cohort.py --out_dir /tmp/synth
    plink2 --vcf /tmp/synth/cohort.vcf --make-pgen \
           --out /tmp/synth/cohort
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ALLELES = ["A", "C", "G", "T"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthetic cohort for the LDFormer smoke test."
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--n_samples", type=int, default=600)
    parser.add_argument("--n_leads", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    n = args.n_samples

    records, dosages, lead_rows = [], [], []
    effects = []

    position = 100_000
    for lead in range(args.n_leads):
        chrom = 1 if lead < args.n_leads // 2 else 2
        if lead == args.n_leads // 2:
            position = 100_000
        freq = float(rng.uniform(0.1, 0.45))
        haplotype = rng.binomial(2, freq, size=n).astype(float)

        # The lead, then its LD partners: the same haplotype with
        # a little independent noise, so r2 falls off gradually.
        partners = int(rng.integers(3, 12))
        for slot in range(partners + 1):
            if slot == 0:
                genotype = haplotype.copy()
            else:
                noise = rng.binomial(2, freq, size=n).astype(float)
                weight = float(rng.uniform(0.90, 0.995))
                mixed = np.where(
                    rng.random(n) < weight, haplotype, noise
                )
                genotype = mixed
            ref, alt = rng.choice(ALLELES, size=2, replace=False)
            variant_id = f"rs{chrom}{position}"
            records.append(
                {
                    "CHROM": chrom,
                    "POS": position,
                    "ID": variant_id,
                    "REF": ref,
                    "ALT": alt,
                }
            )
            dosages.append(genotype)
            if slot == 0:
                lead_rows.append(
                    {
                        "lead_id": f"lead_{lead:06d}",
                        "lead_rsid": variant_id,
                        "chrom": chrom,
                        "pos": position,
                    }
                )
                # Only a handful of leads actually drive LDL.
                effects.append(
                    (len(dosages) - 1, float(rng.normal(0, 18)))
                    if lead < 8
                    else (len(dosages) - 1, 0.0)
                )
            position += int(rng.integers(2_000, 9_000))
        position += 400_000      # gap so loci do not all merge

    variants = pd.DataFrame(records)
    matrix = np.vstack(dosages)        # (n_variants, n_samples)

    age = rng.normal(55, 12, size=n).clip(20, 90)
    sex = rng.integers(1, 3, size=n)   # PLINK: 1 male, 2 female
    genetic = sum(
        weight * matrix[index] for index, weight in effects
    )
    ldl = (
        132.0
        + genetic
        + 0.35 * (age - 55)
        + np.where(sex == 1, 6.0, 0.0)
        + rng.normal(0, 34, size=n)
    ).clip(35, 320)

    samples = [f"S{i:05d}" for i in range(n)]
    vcf = out_dir / "cohort.vcf"
    with open(vcf, "w") as handle:
        handle.write("##fileformat=VCFv4.2\n")
        for chrom in sorted(variants.CHROM.unique()):
            handle.write(
                f"##contig=<ID={chrom},length=300000000>\n"
            )
        handle.write(
            '##FORMAT=<ID=GT,Number=1,Type=String,'
            'Description="Genotype">\n'
        )
        handle.write(
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"
            "\tFORMAT\t" + "\t".join(samples) + "\n"
        )
        codes = {0: "0/0", 1: "0/1", 2: "1/1"}
        for row, record in enumerate(records):
            calls = "\t".join(
                codes[int(value)] for value in matrix[row]
            )
            handle.write(
                f"{record['CHROM']}\t{record['POS']}\t"
                f"{record['ID']}\t{record['REF']}\t{record['ALT']}"
                f"\t.\tPASS\t.\tGT\t{calls}\n"
            )

    pd.DataFrame(
        {
            "FID": samples,
            "IID": samples,
            "LDL": np.round(ldl, 1),
            "Age": np.round(age, 1),
            # Model coding: 1 male, 0 female.
            "Sex": np.where(sex == 1, 1, 0),
        }
    ).to_csv(out_dir / "phenotype.tsv", sep="\t", index=False)

    # A GWAS Catalogue extract, in the shape the first stage of
    # the LD-block chain reads. Keeping it raw means the test
    # exercises that stage too, rather than hand-writing the
    # schema it produces.
    pd.DataFrame(
        {
            "rsid": [r["lead_rsid"] for r in lead_rows],
            "CHR": [r["chrom"] for r in lead_rows],
            "POS": [r["pos"] for r in lead_rows],
            "TRAIT": "LDL cholesterol",
            "PVALUE": 1e-12,
            "STUDY": "SYNTH0001",
        }
    ).to_csv(
        out_dir / "gwas_catalog.tsv", sep="\t", index=False
    )

    # A minimal VEP annotation table. The annotation stage of the
    # LD-block chain requires one; it only labels loci, so the
    # consequences here are placeholders.
    vep_path = out_dir / "vep.tsv"
    with open(vep_path, "w") as handle:
        handle.write(
            "#Uploaded_variation\tLocation\tAllele\t"
            "Consequence\tSYMBOL\tGene\tFeature\tIMPACT\t"
            "BIOTYPE\n"
        )
        for record in records:
            handle.write(
                "\t".join(
                    [
                        record["ID"],
                        f"{record['CHROM']}:{record['POS']}",
                        record["ALT"],
                        "intron_variant",
                        f"GENE{record['CHROM']}",
                        f"ENSG{record['CHROM']:09d}",
                        f"ENST{record['CHROM']:09d}",
                        "MODIFIER",
                        "protein_coding",
                    ]
                )
                + "\n"
            )
    print(
        f"[SYNTH] {n:,} samples, {len(records):,} variants, "
        f"{len(lead_rows):,} leads -> {out_dir}"
    )
    print(
        f"[SYNTH] LDL <100: {int((ldl < 100).sum()):,}  "
        f">=160: {int((ldl >= 160).sum()):,}  "
        f">=190: {int((ldl >= 190).sum()):,}"
    )


if __name__ == "__main__":
    main()
