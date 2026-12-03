"""Configuration loading and output path derivation."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULTS: Dict[str, Any] = {
    "inputs": {
        "genotype_prefix": None,
        "phenotype_tsv": None,
        "vep_table": None,
        "gwas_catalog": None,
    },
    "output_root": "./output",
    "blocks": {
        "lead_snps": "resources/lead_snps_eas_ldl.tsv",
        "search_window_bp": 1_000_000,
        "lead_expand_r2": 0.10,
        "within_locus_r2": 0.80,
    },
    "export": {
        "pad_cutoff": "p95",
        "shard_size": 256,
        "save_float16": True,
        "seed": 42,
        "tasks": [
            {
                "name": "ldl_190_vs_100",
                "low_threshold": 100,
                "high_threshold": 190,
            },
            {
                "name": "ldl_160_vs_100",
                "low_threshold": 100,
                "high_threshold": 160,
            },
        ],
        "split": {
            "train_frac": 0.70,
            "val_frac": 0.15,
            "test_frac": 0.15,
        },
    },
    "model": {
        "tokenizer_mode": "hierarchical",
        "token_dim": 64,
        "d_model": 1024,
        "n_layers": 12,
        "n_heads": 16,
        "n_registers": 8,
        "mlp_hidden": 3072,
        "proj_dropout": 0.20,
        "tr_dropout": 0.20,
    },
    "train": {
        "epochs": 115,
        "batch_size": 16,
        "accum_steps": 16,
        "lr": 8e-5,
        "weight_decay": 0.10,
        "warmup_epochs": 8,
        "lr_schedule": "constant",
        "clip_norm": 10,
        "amp": True,
        "seed": 42,
    },
    "baselines": {
        "rf_max_features": ["sqrt", 0.02, 0.05, 0.10, 0.20],
    },
    "prs": {
        "weight_files": [],
    },
    "attribution": {
        "top_k": 200,
    },
    "outcomes": {
        "outcome_file": None,
        "n_bins": 10,
        "index_date_col": "IndexDate",
        "id_map": None,
        "spec": None,
        "incident_spec": None,
    },
    "score": {
        "checkpoint": None,
        "cohort": None,
    },
    "compute": {
        "threads": 8,
        "memory_mb": 32_000,
        "device": "cuda",
    },
}

class ConfigError(ValueError):
    """Raised when the configuration cannot be used as given."""


def _merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively overlay ``over`` onto a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in (over or {}).items():
        if (
            key in out
            and isinstance(out[key], dict)
            and isinstance(value, dict)
        ):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


# Threshold pairs with a built-in task code. Any other pair
# needs `task_code` set explicitly in the config.
TASK_CODES = {
    (100.0, 190.0): "normal100vshigh190",
    (100.0, 160.0): "normal100vshigh160",
}


def _default_task_code(low: float, high: float) -> str:
    try:
        return TASK_CODES[(low, high)]
    except KeyError:
        raise ConfigError(
            f"no built-in task code for LDL < {low:g} vs "
            f">= {high:g}; set `task_code` on this task. "
            "Accepted: normal100vshigh190, "
            "normal100vshigh160, bin130, bin160, bin190."
        ) from None


@dataclass(frozen=True)
class Task:
    """One binary classification task.

    ``name`` labels this task's output directories and is yours
    to choose. ``task_code`` is the value passed to each
    module's ``--task`` flag; the two built-in threshold pairs
    set it automatically.
    """

    name: str
    low_threshold: float
    high_threshold: float
    task_code: str = "normal100vshigh190"

    def describe(self) -> str:
        return (
            f"LDL-C >= {self.high_threshold:g} vs "
            f"< {self.low_threshold:g} mg/dL"
        )


class Config:
    """Parsed configuration with derived output paths."""

    def __init__(self, data: Dict[str, Any], source: Optional[Path] = None):
        self.data = data
        self.source = source
        self.root = Path(data["output_root"]).expanduser().resolve()

    # -- loading ------------------------------------------------

    @classmethod
    def load(
        cls,
        path: Optional[str],
        overrides: Optional[Dict[str, Any]] = None,
    ) -> "Config":
        """Load YAML, overlay defaults, then CLI overrides."""
        raw: Dict[str, Any] = {}
        source = None
        if path:
            source = Path(path).expanduser().resolve()
            if not source.exists():
                raise ConfigError(f"config not found: {source}")
            with open(source) as handle:
                raw = yaml.safe_load(handle) or {}
        merged = _merge(DEFAULTS, raw)
        if overrides:
            merged = _merge(merged, overrides)
        return cls(merged, source)

    # -- access -------------------------------------------------

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, dotted: str, default: Any = None) -> Any:
        """Fetch a nested value, e.g. ``cfg.get("model.d_model")``."""
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted: str) -> Any:
        """Fetch a nested value, raising if it is unset."""
        value = self.get(dotted)
        if value is None:
            raise ConfigError(
                f"'{dotted}' must be set in the config "
                f"({self.source or 'no config file given'})"
            )
        return value

    # -- inputs -------------------------------------------------

    @property
    def genotype_prefix(self) -> Path:
        return Path(self.require("inputs.genotype_prefix")).expanduser()

    @property
    def phenotype_tsv(self) -> Path:
        return Path(self.require("inputs.phenotype_tsv")).expanduser()

    @property
    def vep_table(self) -> Optional[Path]:
        value = self.get("inputs.vep_table")
        return Path(value).expanduser() if value else None

    @property
    def lead_snps(self) -> Path:
        """Shipped lead-SNP list, or a user-supplied one."""
        value = self.get("blocks.lead_snps")
        path = Path(value).expanduser()
        if not path.is_absolute() and not path.exists():
            path = REPO_ROOT / value
        if not path.exists():
            raise ConfigError(
                f"lead SNP list not found: {path}. Set "
                "`blocks.lead_snps`, or `inputs.gwas_catalog` to "
                "build it from a GWAS Catalog extract.")
        return path

    @property
    def tasks(self) -> List[Task]:
        return [
            Task(
                name=entry["name"],
                low_threshold=float(entry["low_threshold"]),
                high_threshold=float(entry["high_threshold"]),
                task_code=entry.get("task_code")
                or _default_task_code(
                    float(entry["low_threshold"]),
                    float(entry["high_threshold"]),
                ),
            )
            for entry in self.get("export.tasks", [])
        ]

    def task(self, name: str) -> Task:
        for item in self.tasks:
            if item.name == name:
                return item
        known = ", ".join(t.name for t in self.tasks) or "none"
        raise ConfigError(f"unknown task '{name}'; configured: {known}")

    # -- derived paths ------------------------------------------
    #
    # Every step writes under output_root/<step>[/<task>]. Nothing
    # downstream is ever told where an upstream step wrote.

    def dir(self, step: str, task: Optional[str] = None) -> Path:
        path = self.root / step
        if task:
            path = path / task
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def blocks_dir(self) -> Path:
        return self.dir("blocks")

    # The LD-block chain writes one directory per stage, named
    # for the stage, so a part-finished run is easy to read. The
    # names below are where each stage leaves its output.

    @property
    def blocks_match_dir(self) -> Path:
        return self.blocks_dir / "match"

    @property
    def blocks_annotation_dir(self) -> Path:
        return self.blocks_dir / "annotation"

    @property
    def blocks_components_dir(self) -> Path:
        return self.blocks_dir / "components"

    @property
    def blocks_pruned_dir(self) -> Path:
        return self.blocks_dir / "pruned_leads"

    @property
    def leads_in_cohort(self) -> Path:
        return self.blocks_match_dir / "lead_snps_in_cohort.tsv"

    @property
    def variant_to_block(self) -> Path:
        return self.blocks_components_dir / "variant_to_block.tsv"

    @property
    def blocks_table(self) -> Path:
        return self.blocks_components_dir / "blocks.tsv"

    @property
    def leads_pruned(self) -> Path:
        return self.blocks_pruned_dir / "lead_snps_pruned.tsv"

    @property
    def variant_annotation(self) -> Path:
        return self.blocks_annotation_dir / "variants_annotated.tsv"

    def export_dir(self, task: str) -> Path:
        return self.dir("export", task)

    def meta_pt(self, task: str) -> Path:
        return self.export_dir(task) / "meta.pt"

    def train_dir(self, task: str) -> Path:
        return self.dir("train", task)

    def checkpoint(self, task: str) -> Path:
        return self.train_dir(task) / "best.pt"

    def eval_dir(self, task: str) -> Path:
        return self.dir("evaluate", task)

    def predictions(self, task: str, split: str = "test") -> Path:
        return self.eval_dir(task) / f"{split}_predictions.tsv"

    def baselines_dir(self, task: str) -> Path:
        return self.dir("baselines", task)

    def prs_dir(self, task: str) -> Path:
        return self.dir("prs", task)

    def compare_dir(self, task: str) -> Path:
        return self.dir("compare", task)

    @property
    def cohort_dir(self) -> Path:
        return self.dir("cohort")

    @property
    def gwas_sumstats(self) -> Path:
        return self.cohort_dir / "gwas_sumstats.tsv"

    def attribution_dir(self, task: str) -> Path:
        return self.dir("attribute", task)

    def snp_importance(self, task: str) -> Path:
        return self.attribution_dir(task) / "snp_importance.tsv"

    def ablation_curve(self, task: str) -> Path:
        return self.attribution_dir(task) / "ablation_curve.tsv"

    def outcomes_dir(self, task: str) -> Path:
        return self.dir("outcomes", task)

    def score_dir(self, task: str) -> Path:
        """score/<cohort>/<task>, so cohorts and tasks never
        overwrite each other. The cohort name defaults to the
        target genotype prefix's file name."""
        cohort = self.get("score.cohort")
        if not cohort:
            prefix = self.get("score.genotype_prefix") or "cohort"
            cohort = Path(str(prefix)).name
        return self.dir(f"score/{cohort}", task)

    # -- validation ---------------------------------------------

    def check_inputs(self, need_phenotype: bool = True) -> None:
        """Fail early and clearly on missing inputs."""
        prefix = self.genotype_prefix
        have_pgen = Path(f"{prefix}.pgen").exists()
        have_bed = Path(f"{prefix}.bed").exists()
        if not (have_pgen or have_bed):
            raise ConfigError(
                f"no .pgen or .bed found at '{prefix}'. The prefix "
                "carries no file extension, e.g. /data/cohort for "
                "/data/cohort.pgen"
            )
        if need_phenotype and not self.phenotype_tsv.exists():
            raise ConfigError(
                f"phenotype table not found: {self.phenotype_tsv}"
            )
