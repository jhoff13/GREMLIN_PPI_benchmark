"""GREMLIN_PPI_benchmark — inter-chain contact prediction on the GREMLIN set.

Benchmark set: Ovchinnikov S, Kamisetty H, Baker D. "Robust and accurate prediction of
residue-residue interactions across protein interfaces using evolutionary information."
eLife 2014;3:e02030. doi:10.7554/eLife.02030
"""
__version__ = "0.1.0"

from .dataset import Complex, benchmark, load_complexes, load_truth, load_masks
from .metrics import (score_interface, score_chain, precision_at_k,
                      MINSEPS, DEFAULT_MINSEP)
from .apc import apc_correct, frobenius_reduce

__all__ = ["Complex", "benchmark", "load_complexes", "load_truth", "load_masks",
           "score_interface", "score_chain", "precision_at_k", "MINSEPS",
           "DEFAULT_MINSEP",
           "apc_correct", "frobenius_reduce", "__version__"]
