"""Deterministic partition of the extended polytope into linear regions of Ñ.

See `partition.py` for the algorithm (note paper/polpart/polpart.tex, Algorithm 1)
and docs/partition.md for the design.
"""
from .lp import LPError, PolytopeLP
from .partition import (DFSPartition, NetState, PartitionConfig, leaf_of_points,
                        linear_region_polytope)
from .relu_net import ReLUNet
from .store import PartitionStore

__all__ = ["ReLUNet", "PolytopeLP", "LPError", "DFSPartition", "PartitionConfig",
           "PartitionStore", "NetState", "linear_region_polytope", "leaf_of_points"]
