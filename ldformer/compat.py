"""Compatibility helpers for torch, PLINK tables and CPU inference."""

from __future__ import annotations

import pandas as pd
import torch


def torch_load(path):
    """
    torch.load across versions. `weights_only` does not
    exist before torch 2.0 (the base python3.8 env), and
    defaults to True from 2.6 (which refuses numpy
    objects in meta.pt). Try it, fall back if unknown.
    """
    try:
        return torch.load(path, map_location="cpu",
                          weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def read_plink_table(path) -> pd.DataFrame:
    r"""Whitespace-delimited PLINK table, skipping ``##`` lines.

    Column names, dtypes and row order match
    ``pd.read_csv(path, sep=r"\s+", dtype=str)`` on a file
    with no metadata block.
    """
    skip = 0
    with open(path) as handle:
        for line in handle:
            if line.startswith("##"):
                skip += 1
            else:
                break
    return pd.read_csv(path, sep=r"\s+", dtype=str, skiprows=skip)


def as_model_dtype(tensor: "torch.Tensor") -> "torch.Tensor":
    """Cast a float16 shard tensor up to the weights' dtype."""
    if tensor.dtype == torch.float16:
        return tensor.float()
    return tensor
