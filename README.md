# LDFormer

LDFormer is a transformer-based framework for genotype-to-phenotype
prediction that uses linkage disequilibrium (LD) blocks as input tokens.

![LDFormer architecture](docs/img/architecture.png)

## System requirements

- Python 3.12
- PLINK 2.0
- Python dependencies listed in `environment.yml`
- CUDA-enabled GPU recommended for full-scale training and inference

The demonstration was tested on macOS (CPU) with Python 3.12. The study models were trained on an NVIDIA Tesla V100 (32 GB) with Python 3.8.5, PyTorch 1.7.1 and CUDA 11.0.

## Installation

```bash
conda env create -f environment.yml
conda activate ldformer
pip install -e .
```

## Quick start

Run the demonstration using synthetic genotype and phenotype data. The demo takes approximately one minute on CPU and does not require access to the study cohorts.

```bash
bash tests/smoke_test.sh
```

## Usage

Copy the example configuration and specify the input files.

```bash
cp config.example.yaml config.yaml
```

The LDL-C-associated lead SNPs used in this study are provided in `resources/lead_snps_eas_ldl.tsv`. Alternatively, a prefiltered GWAS Catalog extract may be supplied.

```bash
ldformer blocks   --config config.yaml
ldformer export   --config config.yaml
ldformer train    --config config.yaml
ldformer evaluate --config config.yaml
```

Training with the study configuration takes several hours per task on a single GPU.

| Command | Description |
|---|---|
| `blocks` | LD block construction |
| `export` | Genotype preprocessing |
| `train` | Model training |
| `evaluate` | Model evaluation |
| `baselines` | Logistic regression and random forest |
| `prs` | Polygenic risk score evaluation |
| `compare` | Model comparison |
| `attribute` | Variant attribution |
| `outcomes` | Clinical outcome analyses |
| `metadata` | Model and metadata export |
| `score` | External cohort evaluation |

### Input format

Genotypes must be aligned to GRCh37 and provided in both PLINK 1 (`.bed`/`.bim`/`.fam`) and PLINK 2 (`.pgen`/`.pvar`/`.psam`) formats, using the same prefix and variant order.

Phenotypes must be provided as a tab-separated file containing the following columns:

| Column | Description |
|---|---|
| `FID` | Family identifier |
| `IID` | Individual identifier |
| `LDL` | Statin-adjusted LDL-C (mg/dL) |
| `Age` | Age in years |
| `Sex` | Male = 1, female = 0 |

A VEP annotation file is required for LD block construction. Additional input specifications are provided in `config.example.yaml`.

Generated outputs may contain individual-level data and should not be included in version control. Load model checkpoints only from trusted sources.

### External cohort scoring

```yaml
score:
  checkpoint: /path/to/weights.pt
  meta_pt: /path/to/grid_metadata.pt
  genotype_prefix: /path/to/target_cohort
  phenotype_tsv: /path/to/target_phenotype.tsv
  task: ldl_190_vs_100
  cohort: TWB
```

```bash
ldformer score --config config.yaml
```

The `metadata` command exports the trained model and corresponding variant grid metadata required for external evaluation.

Variants are harmonised to the training grid, with missing variants masked and covariates standardised using training-set statistics.

Results are saved to `output_root/score/<cohort>/<task>`.

### Supplementary analyses

Additional analyses and figure-generation scripts can be run as standalone Python modules.

| Module | Description |
|---|---|
| `ldformer.cohort.gwas` | descriptive GWAS, QQ and Manhattan plots |
| `ldformer.cohort.clinvar` | ClinVar carrier frequency |
| `ldformer.attribution.knockout` | in silico removal of top variants |
| `ldformer.attribution.figure` | attribution panels and locus tables |
| `ldformer.attribution.top_snps` | top SNPs of the tabular models |
| `ldformer.comparison.figure` | AUROC comparison figure |
| `ldformer.outcomes.figure` | outcome decile and odds-ratio panels |
| `ldformer.scoring.prepare_cohort` | TWB phenotype preparation |

```bash
python -m ldformer.attribution.knockout --help
```

## Data and model availability

Access to the study cohorts, GWAS summary statistics and trained model weights is described in the Data and Code availability statements of the accompanying manuscript.

## Citation

*Pending.*

