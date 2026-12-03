"""LDFormer: a transformer over linkage disequilibrium blocks."""

from .config import Config, ConfigError, Task
from .model import LDFormer

__version__ = "1.0.0"
__all__ = [
    "Config",
    "ConfigError",
    "Task",
    "LDFormer",
]
