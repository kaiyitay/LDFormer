"""Command line for LDFormer."""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .config import Config, ConfigError

# A step is either a python module to call, or one of the two
# packaged plink2 shell scripts the LD chain uses.
Step = Dict[str, Any]

SCRIPTS = Path(__file__).parent / "blocks" / "scripts"


def _flags(**pairs: Any) -> List[str]:
    """Turn keyword pairs into an argv list, dropping blanks.

    ``True`` becomes a bare switch; ``None``, ``False`` and empty
    strings are omitted so the module's own default applies.
    """
    argv: List[str] = []
    for key, value in pairs.items():
        if value is None or value is False or value == "":
            continue
        flag = "--" + key
        if value is True:
            argv.append(flag)
        elif isinstance(value, (list, tuple)):
            argv.extend([flag] + [str(v) for v in value])
        else:
            argv.extend([flag, str(value)])
    return argv


def _module(name: str, argv: Sequence[str], label: str) -> Step:
    return {"kind": "module", "target": name, "argv": list(argv),
            "label": label}


def _shell(name: str, argv: Sequence[str], label: str) -> Step:
    return {"kind": "shell", "target": name, "argv": list(argv),
            "label": label}


# -- blocks ------------------------------------------------------


def steps_blocks(cfg: Config, task: Optional[str]) -> List[Step]:
    """The LD-block chain, in order."""
    root = cfg.blocks_dir
    prefix = cfg.genotype_prefix
    threads = cfg.get("compute.threads", 8)
    # The two LD scripts build `--memory` into a bash array and
    # expand it under `set -u`. On bash 3.2 (macOS) expanding an
    # empty array is an "unbound variable" error, so always give
    # plink2 a memory budget rather than leaving it unset.
    memory_mb = cfg.get("compute.memory_mb") or 8000
    expand = cfg.get("blocks.lead_expand_r2")
    within = cfg.get("blocks.within_locus_r2")
    window = cfg.get("blocks.search_window_bp")
    catalogue = cfg.get("inputs.gwas_catalog")

    leads_dir = root / "leads"
    match_dir = cfg.blocks_match_dir
    cand_dir = root / "candidates"
    ld_dir = root / "lead_ld"
    loci_dir = root / "loci"
    merge_dir = root / "merged_loci"
    ann_dir = cfg.blocks_annotation_dir
    pair_dir = root / "pairwise_ld"
    block_dir = cfg.blocks_components_dir

    steps: List[Step] = []

    if catalogue:
        # Column names vary between catalogue exports, so they
        # are configurable; the defaults are the Catalogue's own.
        columns = cfg.get("blocks.catalogue_columns", {}) or {}
        steps.append(_module(
            "ldformer.blocks.leads",
            _flags(
                gwas_catalog=catalogue,
                out_dir=leads_dir,
                rsid_col=columns.get("rsid"),
                chrom_col=columns.get("chrom"),
                pos_col=columns.get("pos"),
                trait_col=columns.get("trait"),
                pvalue_col=columns.get("pvalue"),
                study_col=columns.get("study"),
            ),
            "lead SNPs from the GWAS Catalogue",
        ))
        lead_list = leads_dir / "lead_snps_dedup.tsv"
    else:
        # A prepared lead-SNP list, such as the one the paper used.
        lead_list = cfg.lead_snps

    steps += [
        _module(
            "ldformer.blocks.match",
            _flags(lead_snps=lead_list, bim=f"{prefix}.bim",
                   out_dir=match_dir),
            "match leads to this cohort",
        ),
        _module(
            "ldformer.blocks.candidates",
            _flags(
                lead_snps_in_cohort=(
                    match_dir / "lead_snps_in_cohort.tsv"
                ),
                bim=f"{prefix}.bim",
                out_dir=cand_dir,
                window_bp=window,
            ),
            "lead-centred candidate windows",
        ),
        _shell(
            "lead_variant_ld.sh",
            _flags(
                bfile_prefix=prefix,
                lead_snps_in_cohort=(
                    match_dir / "lead_snps_in_cohort.tsv"
                ),
                lead_variant_candidates=(
                    cand_dir / "lead_variant_candidates.tsv"
                ),
                out_dir=ld_dir, r2=expand, threads=threads,
                memory_mb=memory_mb,
            ),
            "lead-to-candidate LD (plink2)",
        ),
        _module(
            "ldformer.blocks.loci",
            _flags(
                lead_snps_in_cohort=(
                    match_dir / "lead_snps_in_cohort.tsv"
                ),
                lead_variant_ld=ld_dir / "lead_variant_ld.tsv",
                out_dir=loci_dir,
            ),
            "expand leads into preliminary loci",
        ),
        _module(
            "ldformer.blocks.merge",
            _flags(
                lead_loci=loci_dir / "lead_loci.tsv",
                variant_to_lead_locus=(
                    loci_dir / "variant_to_lead_locus.tsv"
                ),
                out_dir=merge_dir,
            ),
            "merge overlapping loci",
        ),
        _module(
            "ldformer.blocks.annotate",
            _flags(
                bim=f"{prefix}.bim",
                vep=cfg.get("inputs.vep_table"),
                variant_to_merged_locus=(
                    merge_dir / "variant_to_merged_locus.tsv"
                ),
                out_dir=ann_dir,
            ),
            "per-variant annotation",
        ),
        _shell(
            "within_locus_ld.sh",
            _flags(
                bfile_prefix=prefix,
                variant_to_merged_locus=(
                    merge_dir / "variant_to_merged_locus.tsv"
                ),
                out_dir=pair_dir, r2=within, threads=threads,
                memory_mb=memory_mb,
            ),
            "within-locus pairwise LD (plink2)",
        ),
        _module(
            "ldformer.blocks.components",
            _flags(
                variants_annotated=(
                    ann_dir / "variants_annotated.tsv"
                ),
                variant_to_merged_locus=(
                    merge_dir / "variant_to_merged_locus.tsv"
                ),
                pairwise_ld_within_locus=(
                    pair_dir / "pairwise_ld_within_locus.tsv"
                ),
                out_dir=block_dir, r2=within,
            ),
            "connected components -> LD blocks",
        ),
        _shell(
            "prune_leads.sh",
            _flags(
                pfile_prefix=prefix,
                lead_snps_in_cohort=(
                    match_dir / "lead_snps_in_cohort.tsv"
                ),
                out_dir=cfg.blocks_pruned_dir,
                ld_r2=cfg.get("blocks.prune_r2", 0.80),
                threads=threads,
            ),
            "prune redundant leads (plink2)",
        ),
    ]
    return steps


# -- per-task stages ---------------------------------------------


def check_variant_order(prefix: Path) -> None:
    """Fail if the .bim and .pvar at ``prefix`` list variants
    differently. Block membership is built from .bim row indices
    and genotypes are read by .pvar row index."""
    from .compat import read_plink_table
    import pandas as pd
    bim_path = Path(f"{prefix}.bim")
    pvar_path = Path(f"{prefix}.pvar")
    if not (bim_path.exists() and pvar_path.exists()):
        return
    bim = pd.read_csv(bim_path, sep=r"\s+", header=None, dtype=str,
                      usecols=[0, 1, 3], names=["CHROM", "ID", "POS"])
    pvar = read_plink_table(pvar_path).rename(
        columns={"#CHROM": "CHROM"})[["CHROM", "ID", "POS"]]
    if len(bim) != len(pvar):
        raise ConfigError(
            f"{bim_path.name} has {len(bim)} variants, "
            f"{pvar_path.name} has {len(pvar)}; they must match row "
            "for row")
    strip = lambda s: s.str.replace("^chr", "", regex=True)
    same = ((strip(bim["CHROM"]).values == strip(pvar["CHROM"]).values)
            & (bim["POS"].values == pvar["POS"].values)
            & (bim["ID"].values == pvar["ID"].values))
    if not same.all():
        i = int((~same).argmax())
        raise ConfigError(
            f"{bim_path.name} and {pvar_path.name} differ first at "
            f"row {i}; regenerate one from the other so variant "
            "order is identical")
    print(f"[check] .bim and .pvar agree on {len(bim)} variants")


def steps_export(cfg: Config, task: str) -> List[Step]:
    spec = cfg.task(task)
    return [_module(
        "ldformer.dataset",
        _flags(
            pfile_prefix=cfg.genotype_prefix,
            variant_to_block_tsv=cfg.variant_to_block,
            blocks_tsv=cfg.blocks_table,
            out_dir=cfg.export_dir(task),
            phenotype_tsv=cfg.phenotype_tsv,
            pheno_col=cfg.get("export.pheno_col", "LDL"),
            binary_low_threshold=spec.low_threshold,
            binary_high_threshold=spec.high_threshold,
            pad_cutoff=cfg.get("export.pad_cutoff"),
            shard_size=cfg.get("export.shard_size"),
            train_frac=cfg.get("export.split.train_frac"),
            val_frac_split=cfg.get("export.split.val_frac"),
            test_frac=cfg.get("export.split.test_frac"),
            seed=cfg.get("export.seed"),
            save_float16=cfg.get("export.save_float16", True),
            write_variant_tsv=True,
            lead_snps_tsv=cfg.leads_pruned,
            ld_r2_tag=cfg.get("blocks.within_locus_r2"),
        ),
        f"export {task} onto the block grid",
    )]


def steps_train(cfg: Config, task: str) -> List[Step]:
    return [_module(
        "ldformer.train",
        _flags(
            data_dir=cfg.export_dir(task),
            pheno_tsv=cfg.phenotype_tsv,
            out_dir=cfg.dir("train"),
            run_name=task,
            task=cfg.task(task).task_code,
            epochs=cfg.get("train.epochs"),
            batch_size=cfg.get("train.batch_size"),
            accum_steps=cfg.get("train.accum_steps"),
            lr=cfg.get("train.lr"),
            weight_decay=cfg.get("train.weight_decay"),
            warmup_epochs=cfg.get("train.warmup_epochs"),
            lr_schedule=cfg.get("train.lr_schedule"),
            clip_norm=cfg.get("train.clip_norm"),
            d_model=cfg.get("model.d_model"),
            n_heads=cfg.get("model.n_heads"),
            n_layers=cfg.get("model.n_layers"),
            n_registers=cfg.get("model.n_registers"),
            mlp_hidden=cfg.get("model.mlp_hidden"),
            proj_dropout=cfg.get("model.proj_dropout"),
            tr_dropout=cfg.get("model.tr_dropout"),
            tokenizer_mode=cfg.get("model.tokenizer_mode"),
            token_dim=cfg.get("model.token_dim"),
            seed=cfg.get("train.seed"),
            amp=cfg.get("train.amp", False),
            device=cfg.get("compute.device"),
        ),
        f"train {task}",
    )]


def steps_evaluate(cfg: Config, task: str) -> List[Step]:
    """Evaluate on the validation split, then on `evaluate.split`.

    The validation pass supplies the best-F1 threshold that is
    applied to the evaluated split.
    """
    split = cfg.get("evaluate.split", "test")
    out = cfg.eval_dir(task)

    def evaluate(s: str, threshold_from=None) -> Step:
        return _module(
            "ldformer.evaluate",
            _flags(
                data_dir=cfg.export_dir(task),
                pheno_tsv=cfg.phenotype_tsv,
                ckpt=cfg.checkpoint(task),
                task=cfg.task(task).task_code,
                plots_out=out,
                split=s,
                threshold_from=threshold_from,
                device=cfg.get("compute.device"),
                amp=cfg.get("train.amp", False),
            ),
            f"evaluate {task} ({s})",
        )

    steps = [] if split == "val" else [evaluate("val")]
    vfile = None if split == "val" else out / "val_predictions.tsv"
    return steps + [evaluate(split, vfile), _module(
        "ldformer.calibration",
        _flags(
            pred=cfg.eval_dir(task) / f"{split}_predictions.tsv",
            label=task,
            out_dir=cfg.eval_dir(task) / "calibration",
        ),
        f"calibration for {task} ({split})",
    )]


def steps_baselines(cfg: Config, task: str) -> List[Step]:
    """Comparators on the same split as LDFormer.

    Logistic regression on the pruned lead SNPs; logistic
    regression (C tuned on validation) and random forests
    (max_features swept, chosen on validation) on the block
    variants. All with Age and Sex.
    """
    spec = cfg.task(task)
    out = cfg.baselines_dir(task)
    shared = dict(
        data_dir=cfg.export_dir(task),
        pheno_tsv=cfg.phenotype_tsv,
        task=spec.task_code,
    )
    steps = [
        _module(
            "ldformer.baselines.tabular",
            _flags(
                pfile_prefix=cfg.genotype_prefix,
                lead_snps_in_cohort=cfg.leads_pruned,
                pheno_tsv=cfg.phenotype_tsv,
                out_dir=out / "lead_snp_logreg",
                pheno_col=cfg.get("export.pheno_col", "LDL"),
                binary_low_threshold=spec.low_threshold,
                binary_high_threshold=spec.high_threshold,
                feature_set="lead_plus_covariate",
                model="logreg",
                split_ids_dir=cfg.export_dir(task),
            ),
            f"lead-SNP logistic regression for {task}",
        ),
        _module(
            "ldformer.baselines.additive",
            _flags(out_dir=out / "block_logreg", **shared),
            f"block-variant logistic regression for {task}",
        ),
    ]
    for mf in cfg.get("baselines.rf_max_features", []) or []:
        steps.append(_module(
            "ldformer.baselines.additive",
            _flags(out_dir=out / f"block_rf_mf{mf}", model="rf",
                   rf_max_features=mf, **shared),
            f"block-variant random forest (max_features={mf})"
            f" for {task}",
        ))
    return steps


PRS_TASKS = {"normal100vshigh190": "100v190",
             "normal100vshigh160": "100v160"}


def steps_prs(cfg: Config, task: str) -> List[Step]:
    weights = cfg.get("prs.weight_files", []) or []
    code = cfg.task(task).task_code
    if weights and code not in PRS_TASKS:
        raise ConfigError(
            f"`prs` supports {', '.join(PRS_TASKS)}; task {task} "
            f"is {code}")
    steps = []
    for path in weights:
        name = Path(path).stem
        steps.append(_module(
            "ldformer.baselines.prs",
            _flags(
                prs_weights=path,
                meta_pt=cfg.meta_pt(task),
                pheno_tsv=cfg.phenotype_tsv,
                out_dir=cfg.prs_dir(task) / name,
                pfile_prefix=cfg.genotype_prefix,
                task=PRS_TASKS.get(code),
            ),
            f"polygenic score {name} on {task}",
        ))
    return steps


def _best_rf(base: Path) -> Optional[Path]:
    """The block random forest with the highest validation AUROC."""
    best, best_auc = None, -1.0
    for run_dir in sorted(base.glob("block_rf_mf*")):
        summary = run_dir / "ablation_metrics_summary.json"
        if summary.exists():
            auc = float(json.loads(summary.read_text())["val_auroc"])
            if auc > best_auc:
                best, best_auc = run_dir, auc
    return best


def steps_compare(cfg: Config, task: str) -> List[Step]:
    """Paired DeLong tests of LDFormer against each comparator."""
    eval_dir = cfg.eval_dir(task)
    split = cfg.get("evaluate.split", "test")
    base = cfg.baselines_dir(task)
    others = {
        name: cfg.prs_dir(task) / name / "prs_predictions.tsv"
        for name in (Path(p).stem for p in
                     cfg.get("prs.weight_files", []) or [])
    }
    others["lead_snp_logreg"] = (
        base / "lead_snp_logreg" / "validation_predictions.tsv"
    )
    others["block_logreg"] = base / "block_logreg" / "test_predictions.tsv"
    rf = _best_rf(base)
    if rf is not None:
        others[rf.name] = rf / "test_predictions.tsv"
    return [
        _module(
            "ldformer.comparison.delong",
            _flags(
                vit_pred=eval_dir / f"{split}_predictions.tsv",
                vit_ids=eval_dir / f"{split}_pred_ids.tsv",
                prs_pred=path,
                label=f"{task}_vs_{name}",
                out_dir=cfg.compare_dir(task) / name,
            ),
            f"DeLong: {task} vs {name}",
        )
        for name, path in others.items()
    ]


def steps_attribute(cfg: Config, task: str) -> List[Step]:
    return [_module(
        "ldformer.attribution.gradients",
        _flags(
            data_dir=cfg.export_dir(task),
            pheno_tsv=cfg.phenotype_tsv,
            ckpt=cfg.checkpoint(task),
            pfile_prefix=cfg.genotype_prefix,
            out_dir=cfg.attribution_dir(task),
            task=cfg.task(task).task_code,
            top_k=cfg.get("attribution.top_k"),
            split=cfg.get("evaluate.split", "test"),
            device=cfg.get("compute.device"),
        ),
        f"attribution for {task}",
    )]


def steps_outcomes(cfg: Config, task: str) -> List[Step]:
    outcome_file = cfg.get("outcomes.outcome_file")
    if not outcome_file:
        return []
    eval_dir = cfg.eval_dir(task)
    out = cfg.outcomes_dir(task)
    split = cfg.get("evaluate.split", "test")
    shared = dict(
        fh_file=outcome_file,
        vit_pred=eval_dir / f"{split}_predictions.tsv",
        vit_ids=eval_dir / f"{split}_pred_ids.tsv",
        n_bins=cfg.get("outcomes.n_bins"),
        id_map=cfg.get("outcomes.id_map"),
    )
    return [
        _module(
            "ldformer.outcomes.associations",
            _flags(
                label=task,
                out_dir=out,
                outcomes=cfg.get("outcomes.spec"),
                **shared,
            ),
            f"outcomes for {task}: all recorded events",
        ),
        _module(
            "ldformer.outcomes.associations",
            _flags(
                label=f"{task}_incident",
                out_dir=out,
                incident_only=True,
                index_date_col=cfg.get("outcomes.index_date_col"),
                outcomes=cfg.get("outcomes.incident_spec"),
                **shared,
            ),
            f"outcomes for {task}: incident events only",
        ),
        _module(
            "ldformer.outcomes.survival",
            _flags(
                label=task,
                out_dir=out,
                index_date_col=cfg.get("outcomes.index_date_col"),
                last_visit_col=cfg.get("outcomes.last_visit_col"),
                death_date_col=cfg.get("outcomes.death_date_col"),
                cohort_start=cfg.get("outcomes.cohort_start"),
                min_lookback_years=cfg.get(
                    "outcomes.min_lookback_years"
                ),
                outcomes=cfg.get("outcomes.incident_spec"),
                **shared,
            ),
            f"Cox models for {task}: incident events",
        ),
        _module(
            "ldformer.multiple_testing",
            _flags(
                model=cfg.get("outcomes.bh_model"),
                family=cfg.get("outcomes.bh_family"),
            ) + [str(out)],
            f"Benjamini-Hochberg across {task} outcome tables",
        ),
    ]


def steps_score(cfg: Config, task: Optional[str]) -> List[Step]:
    """Score another cohort with an already-trained model.

    The threshold pair comes from the task the checkpoint was
    trained for: `--task`, else `score.task`, else the single
    configured task.
    """
    name = task or cfg.get("score.task")
    if not name:
        configured = [t.name for t in cfg.tasks]
        if len(configured) != 1:
            raise ConfigError(
                "`score` needs to know which task the checkpoint "
                "was trained for: pass --task, or set "
                f"`score.task`. Configured: {configured}"
            )
        name = configured[0]
    spec = cfg.task(name)

    return [_module(
        "ldformer.scoring.apply",
        _flags(
            meta_pt=cfg.get("score.meta_pt"),
            ckpt=cfg.get("score.checkpoint"),
            ext_pfile_prefix=cfg.get("score.genotype_prefix"),
            ext_pheno_tsv=cfg.get("score.phenotype_tsv"),
            task=spec.task_code,
            out_dir=cfg.score_dir(spec.name),
            device=cfg.get("compute.device"),
            allow_cpu=str(cfg.get("compute.device", "cuda"))
            .startswith("cpu"),
        ),
        f"score another cohort with the {spec.name} model",
    )]


# -- command table -----------------------------------------------

def steps_metadata(cfg: Config, task: str) -> List[Step]:
    """Export-safe grid metadata and inference-only weights."""
    return [_module(
        "ldformer.scoring.grid_metadata",
        _flags(
            meta_pt=cfg.meta_pt(task),
            pvar=f"{cfg.genotype_prefix}.pvar",
            pheno_tsv=cfg.phenotype_tsv,
            ckpt=cfg.checkpoint(task),
            out_dir=cfg.dir("metadata", task),
        ),
        f"grid metadata for {task}",
    )]


PER_TASK: Dict[str, Callable[[Config, str], List[Step]]] = {
    "export": steps_export,
    "train": steps_train,
    "evaluate": steps_evaluate,
    "baselines": steps_baselines,
    "prs": steps_prs,
    "compare": steps_compare,
    "attribute": steps_attribute,
    "outcomes": steps_outcomes,
    "metadata": steps_metadata,
}

WHOLE_COHORT: Dict[str, Callable[[Config, Optional[str]],
                                 List[Step]]] = {
    "blocks": steps_blocks,
    "score": steps_score,
}

HELP = {
    "blocks": "lead SNPs -> cohort LD -> LD blocks",
    "export": "genotypes onto the padded block grid",
    "train": "fit LDFormer",
    "evaluate": "discrimination, calibration, ROC and PR curves",
    "baselines": "logistic regression and random forest comparators",
    "prs": "polygenic score comparators",
    "compare": "AUROC with DeLong CIs; paired DeLong vs comparators",
    "attribute": "gradient x dosage attribution",
    "outcomes": "outcome associations, Cox models, BH correction",
    "metadata": "export-safe grid metadata for scoring",
    "score": "apply a trained model to another cohort",
}


# -- running -----------------------------------------------------


def run_step(step: Step, dry_run: bool) -> None:
    kind, target, argv = step["kind"], step["target"], step["argv"]
    if kind == "shell":
        command = ["bash", str(SCRIPTS / target), *argv]
    else:
        command = [f"python -m {target}", *argv]

    print(f"\n[{step['label']}]")
    print("  " + " ".join(str(c) for c in command))
    if dry_run:
        return

    if kind == "shell":
        if not shutil.which("bash"):
            raise ConfigError("bash is required for the LD steps")
        result = subprocess.run(command)
        if result.returncode != 0:
            raise ConfigError(
                f"{target} failed with exit {result.returncode}"
            )
        return

    module = importlib.import_module(target)
    if not hasattr(module, "run"):
        raise ConfigError(f"{target} has no run()")
    saved = sys.argv
    sys.argv = [target, *[str(a) for a in argv]]
    try:
        module.run()
    finally:
        sys.argv = saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ldformer",
        description=(
            "Transformer over linkage disequilibrium blocks for "
            "extreme LDL-C."
        ),
    )
    subs = parser.add_subparsers(dest="command", metavar="COMMAND")
    for name, blurb in HELP.items():
        sub = subs.add_parser(name, help=blurb)
        sub.add_argument("--config", required=True)
        sub.add_argument(
            "--task",
            help="one configured task; default is every task",
        )
        sub.add_argument(
            "--dry-run",
            action="store_true",
            dest="dry_run",
            help="print the argument lists and stop",
        )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 1

    try:
        cfg = Config.load(Path(args.config))

        if args.command in WHOLE_COHORT:
            steps = WHOLE_COHORT[args.command](cfg, args.task)
        else:
            builder = PER_TASK[args.command]
            names = (
                [cfg.task(args.task).name]
                if args.task
                else [t.name for t in cfg.tasks]
            )
            steps = []
            for name in names:
                steps += builder(cfg, name)

        if not steps:
            print(
                f"[{args.command}] nothing to do with this "
                "configuration"
            )
            return 0

        if args.command == "export" and not args.dry_run:
            check_variant_order(cfg.genotype_prefix)
        for step in steps:
            run_step(step, args.dry_run)

        if args.dry_run:
            print(f"\n[{args.command}] {len(steps)} step(s), "
                  "nothing run (--dry-run)")
        else:
            print(f"\n[{args.command}] done")
        return 0

    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
