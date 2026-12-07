"""Utilitários de dataset (LFW, splits e benchmarks .bin)."""

from src.data.lfw import LFW_ROOT, prepare_lfw
from src.data.verification import (
    DEFAULT_VERIFICATION_DIR,
    VERIFICATION_BENCHMARKS,
    load_aligned_bin,
    prepare_verification_bins,
)

__all__ = [
    "DEFAULT_VERIFICATION_DIR",
    "LFW_ROOT",
    "VERIFICATION_BENCHMARKS",
    "load_aligned_bin",
    "prepare_lfw",
    "prepare_verification_bins",
]
