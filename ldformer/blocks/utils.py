r"""Shared helpers for the LD-block chain.
"""

from __future__ import annotations

from __future__ import annotations
import gzip
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import numpy as np
import pandas as pd


def open_text(path: str, mode: str = "rt"):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, mode)
    return open(path, mode)


def mkdir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def clean_str(value) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip()
    if s.lower() in {"", ".", "na", "nan", "none", "null"}:
        return ""
    return s


def normalize_chrom(value) -> str:
    s = clean_str(value).lstrip("#")
    if s.lower().startswith("chr"):
        s = s[3:]
    if s == "M":
        return "MT"
    return s


def canonical_variant_id(chrom, pos, ref="", alt="") -> str:
    chrom = normalize_chrom(chrom)
    pos = int(pos)
    ref = clean_str(ref)
    alt = clean_str(alt)
    if ref and alt:
        return "%s:%d:%s:%s" % (chrom, pos, ref, alt)
    return "%s:%d" % (chrom, pos)


def ensure_columns(df: pd.DataFrame, required: Sequence[str], label: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError("%s missing required columns: %s" % (label, missing))


def read_table(path: str, sep: Optional[str] = None, dtype=None) -> pd.DataFrame:
    if sep is None:
        lower = str(path).lower()
        sep = "," if lower.endswith(".csv") else "\t"
    return pd.read_csv(path, sep=sep, dtype=dtype)


def write_tsv(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def write_json(data: Mapping, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)


def parse_numeric(value, default=np.nan) -> float:
    s = clean_str(value)
    if not s:
        return float(default)
    try:
        return float(s)
    except ValueError:
        return float(default)


def parse_int(value, default=-1) -> int:
    val = parse_numeric(value, default=np.nan)
    if np.isnan(val):
        return int(default)
    return int(round(val))


def parse_delimited_set(value, primary_sep=",", secondary_sep="&") -> List[str]:
    s = clean_str(value)
    if not s:
        return []
    tokens = []
    for chunk in s.replace(secondary_sep, primary_sep).split(primary_sep):
        part = chunk.strip()
        if part and part not in tokens:
            tokens.append(part)
    return tokens


def find_first_present(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    normalized = {c.lower(): c for c in columns}
    for candidate in candidates:
        if candidate in columns:
            return candidate
        hit = normalized.get(candidate.lower())
        if hit is not None:
            return hit
    return None


def read_pvar(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", dtype=str, comment=None)
    df.columns = [col.lstrip("#") for col in df.columns]
    ensure_columns(df, ["CHROM", "POS", "ID", "REF", "ALT"], "pvar")
    df = df.copy()
    df["CHROM"] = df["CHROM"].map(normalize_chrom)
    df["POS"] = df["POS"].astype(int)
    df["ID"] = df["ID"].astype(str).str.strip()
    df["REF"] = df["REF"].astype(str).str.strip()
    df["ALT"] = df["ALT"].astype(str).str.strip()
    df["var_idx"] = np.arange(len(df), dtype=np.int64)
    df["variant_id"] = [
        canonical_variant_id(c, p, r, a)
        for c, p, r, a in zip(df["CHROM"], df["POS"], df["REF"], df["ALT"])
    ]
    df["chrom"] = df["CHROM"]
    df["pos"] = df["POS"]
    df["ref"] = df["REF"]
    df["alt"] = df["ALT"]
    df["rsid"] = df["ID"]
    df["plink_id"] = df["ID"]
    return df


def read_bim(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=["CHROM", "ID", "CM", "POS", "ALT", "REF"],
        dtype={0: str, 1: str, 2: float, 3: int, 4: str, 5: str},
    )
    df["CHROM"] = df["CHROM"].map(normalize_chrom)
    df["var_idx"] = np.arange(len(df), dtype=np.int64)
    df["variant_id"] = [
        canonical_variant_id(c, p, r, a)
        for c, p, r, a in zip(df["CHROM"], df["POS"], df["REF"], df["ALT"])
    ]
    df["chrom"] = df["CHROM"]
    df["pos"] = df["POS"]
    df["rsid"] = df["ID"]
    df["ref"] = df["REF"]
    df["alt"] = df["ALT"]
    df["plink_id"] = df["ID"]
    return df


def read_psam(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", dtype=str, comment=None)
    df.columns = [col.lstrip("#") for col in df.columns]
    ensure_columns(df, ["FID", "IID"], "psam")
    return df


def parse_vep_location(value: str) -> Tuple[str, int]:
    s = clean_str(value)
    chrom, rest = s.split(":", 1)
    pos = int(rest.split("-", 1)[0])
    return normalize_chrom(chrom), pos


def consequence_flags(consequence: str) -> Dict[str, int]:
    terms = set(parse_delimited_set(consequence))
    coding = {
        "missense_variant",
        "synonymous_variant",
        "stop_gained",
        "stop_lost",
        "start_lost",
        "frameshift_variant",
        "inframe_insertion",
        "inframe_deletion",
        "protein_altering_variant",
        "coding_sequence_variant",
    }
    lof = {
        "transcript_ablation",
        "splice_acceptor_variant",
        "splice_donor_variant",
        "stop_gained",
        "frameshift_variant",
        "start_lost",
        "stop_lost",
    }
    splice = {
        "splice_acceptor_variant",
        "splice_donor_variant",
        "splice_region_variant",
        "splice_donor_5th_base_variant",
        "splice_polypyrimidine_tract_variant",
    }
    regulatory = {
        "regulatory_region_variant",
        "TF_binding_site_variant",
        "upstream_gene_variant",
        "downstream_gene_variant",
        "splice_region_variant",
        "intergenic_variant",
    }
    return {
        "is_coding": int(bool(terms & coding)),
        "is_lof": int(bool(terms & lof)),
        "is_missense": int("missense_variant" in terms),
        "is_splice": int(bool(terms & splice)),
        "is_regulatory": int(bool(terms & regulatory)),
    }


def min_nonnull(series: pd.Series):
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if len(vals) == 0:
        return np.nan
    return float(vals.min())


def safe_mean(series: pd.Series) -> float:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if len(vals) == 0:
        return 0.0
    return float(vals.mean())


def safe_sum(series: pd.Series) -> float:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if len(vals) == 0:
        return 0.0
    return float(vals.sum())


def optional_import_pgenlib():
    try:
        import pgenlib  # type: ignore
    except Exception as exc:  # pragma: no cover - environment specific
        raise ImportError(
            "pgenlib is required to read .pgen files. "
            "Install pgenlib in the execution environment or adapt the workflow "
            "to pre-export genotype dosages."
        ) from exc
    return pgenlib


class PgenReaderWrapper:
    def __init__(self, pfile_prefix: str):
        self.pfile_prefix = pfile_prefix
        self.pvar = read_pvar(pfile_prefix + ".pvar")
        self.psam = read_psam(pfile_prefix + ".psam")
        pgenlib = optional_import_pgenlib()
        self.reader = pgenlib.PgenReader(str(pfile_prefix + ".pgen").encode("utf-8"), raw_sample_ct=len(self.psam))
        self.sample_ct = len(self.psam)
        self.variant_ct = len(self.pvar)

    def read_variant_dosages(self, var_idx: int) -> np.ndarray:
        dosages = np.empty(self.sample_ct, dtype=np.float32)
        self.reader.read_dosages(int(var_idx), dosages)
        return dosages

    def close(self):
        if hasattr(self.reader, "close"):
            self.reader.close()


def add_rank_index(df: pd.DataFrame, id_col: str, new_col: str) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    out[new_col] = np.arange(len(out), dtype=np.int64)
    if id_col in out.columns:
        out = out.sort_values(id_col).reset_index(drop=True)
        out[new_col] = np.arange(len(out), dtype=np.int64)
    return out


def metric_row(stage: str, metric: str, value) -> Dict[str, object]:
    return {"stage": stage, "metric": metric, "value": value}


def summarize_boolean(df: pd.DataFrame, column: str) -> Dict[str, int]:
    vals = pd.to_numeric(df[column], errors="coerce").fillna(0).astype(int)
    return {"n_true": int((vals == 1).sum()), "n_false": int((vals == 0).sum())}
