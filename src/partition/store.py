"""Storage of a (partial) partition of the extended polytope.

A run of the partition algorithm produces a binary tree. Every node is identified by
its *path*, a string over {'0', '1'} read from the root ('' is the root):

* internal node `p`  : branches on hidden neuron k with excitation
                       xi_k(y) = row[0] + row[1:] . y  (affine, valid on the node);
                       child p+'1' adds  xi_k >= 0  (k active),
                       child p+'0' adds  xi_k <= 0  (k inactive);
* leaf `p`           : Ñ is linear on the node; we keep its activation pattern, its
                       affine output map and one point of the cell;
* empty node `p`     : the solver found the node infeasible (numerically thin child);
* frontier node `p`  : not explored yet (partial run). Leaves + frontier nodes always
                       partition the extended polytope, so a partial partition is a
                       complete cover in which the frontier regions are unresolved.

Every node also records the neurons whose state it fixed (`fixes`), so that the network
state at any node can be rebuilt from the root without solving any LP (used to resume a
run, and to recover activation patterns).

Files (written atomically, see `save`):  <dir>/partition.npz  and  <dir>/meta.json.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PartitionStore:
    n: int                                   # input dimension
    H: int                                   # hidden neurons of Ñ
    m: int                                   # outputs of Ñ
    internal: dict = field(default_factory=dict)  # path -> dict(k, row, fix_j, fix_s)
    leaves: list = field(default_factory=list)    # dicts: path, pattern, out, point, fix_j, fix_s
    empty: list = field(default_factory=list)     # paths
    frontier: list = field(default_factory=list)  # dicts: path, point (or None)
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------- queries
    @property
    def n_leaves(self) -> int:
        return len(self.leaves)

    @property
    def complete(self) -> bool:
        return not self.frontier

    def path_constraints(self, path: str):
        """Constraints added along `path`, in the repository convention A y + b <= 0.

        Returns (A, b) with one row per branching on the path. The node is
        {extended polytope} ∩ {A y + b <= 0}.
        """
        A = np.zeros((len(path), self.n))
        b = np.zeros(len(path))
        for d, bit in enumerate(path):
            row = self.internal[path[:d]]["row"]
            s = -1.0 if bit == "1" else 1.0      # '1': -xi <= 0 ;  '0': xi <= 0
            A[d] = s * row[1:]
            b[d] = s * row[0]
        return A, b

    def leaf_polytope(self, i: int):
        """(A, b) of leaf i's extra constraints (A y + b <= 0), see `path_constraints`."""
        return self.path_constraints(self.leaves[i]["path"])

    def leaf_class_constraints(self, i: int, k: int):
        """Constraints (13) "Ñ predicts class k" on leaf i, as A y + b <= 0 (m-1 rows)."""
        out = self.leaves[i]["out"]
        if out is None:
            raise ValueError("output maps were not stored (store_outputs=False)")
        D = out - out[k]                      # rows: out_j - out_k <= 0
        D = np.delete(D, k, axis=0)
        return D[:, 1:], D[:, 0]

    def leaf_patterns(self) -> np.ndarray:
        """Boolean array (n_leaves, H): activation pattern of Ñ on every leaf."""
        return np.array([np.unpackbits(l["pattern"], count=self.H).astype(bool)
                         for l in self.leaves]).reshape(-1, self.H)

    # ------------------------------------------------------------- save/load
    def save(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        ints = sorted(self.internal)
        I = [self.internal[p] for p in ints]
        L = self.leaves
        arr = {
            "n": self.n, "H": self.H, "m": self.m,
            "int_path": np.array(ints, dtype=str),
            "int_k": np.array([d["k"] for d in I], dtype=np.int64),
            "int_row": np.array([d["row"] for d in I]).reshape(-1, self.n + 1),
            **_pack_fixes("int", I),
            "leaf_path": np.array([l["path"] for l in L], dtype=str),
            "leaf_pattern": np.array([l["pattern"] for l in L], dtype=np.uint8).reshape(
                len(L), (self.H + 7) // 8),
            "leaf_point": np.array([l["point"] for l in L]).reshape(-1, self.n),
            **_pack_fixes("leaf", L),
            "empty_path": np.array(self.empty, dtype=str),
            "front_path": np.array([f["path"] for f in self.frontier], dtype=str),
            "front_point": np.array([np.full(self.n, np.nan) if f["point"] is None
                                     else f["point"] for f in self.frontier]).reshape(-1, self.n),
        }
        if L and L[0]["out"] is not None:
            arr["leaf_out"] = np.array([l["out"] for l in L])
        tmp = os.path.join(directory, "partition.tmp.npz")
        np.savez_compressed(tmp, **arr)
        os.replace(tmp, os.path.join(directory, "partition.npz"))
        meta = dict(self.meta, n_leaves=len(L), n_internal=len(ints), n_empty=len(self.empty),
                    n_frontier=len(self.frontier), complete=self.complete)
        tmp = os.path.join(directory, "meta.tmp.json")
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=2, default=_json_default)
        os.replace(tmp, os.path.join(directory, "meta.json"))

    @classmethod
    def load(cls, directory: str) -> "PartitionStore":
        z = np.load(os.path.join(directory, "partition.npz"), allow_pickle=False)
        with open(os.path.join(directory, "meta.json")) as f:
            meta = json.load(f)
        n, H, m = int(z["n"]), int(z["H"]), int(z["m"])
        st = cls(n, H, m, meta=meta)
        fj, fs = _unpack_fixes(z, "int")
        for p, k, row, j, s in zip(z["int_path"], z["int_k"], z["int_row"], fj, fs):
            st.internal[str(p)] = dict(k=int(k), row=row, fix_j=j, fix_s=s)
        lj, ls = _unpack_fixes(z, "leaf")
        outs = z["leaf_out"] if "leaf_out" in z.files else [None] * len(z["leaf_path"])
        for p, pat, pt, out, j, s in zip(z["leaf_path"], z["leaf_pattern"], z["leaf_point"],
                                         outs, lj, ls):
            st.leaves.append(dict(path=str(p), pattern=pat, out=out, point=pt, fix_j=j, fix_s=s))
        st.empty = [str(p) for p in z["empty_path"]]
        for p, pt in zip(z["front_path"], z["front_point"]):
            st.frontier.append(dict(path=str(p), point=None if np.isnan(pt).all() else pt))
        return st


def _pack_fixes(prefix, records):
    js = [np.asarray(r["fix_j"], dtype=np.int64) for r in records]
    ss = [np.asarray(r["fix_s"], dtype=np.int8) for r in records]
    ptr = np.concatenate([[0], np.cumsum([len(j) for j in js])]).astype(np.int64)
    return {f"{prefix}_fix_ptr": ptr,
            f"{prefix}_fix_j": np.concatenate(js) if js else np.zeros(0, np.int64),
            f"{prefix}_fix_s": np.concatenate(ss) if ss else np.zeros(0, np.int8)}


def _unpack_fixes(z, prefix):
    ptr, J, S = z[f"{prefix}_fix_ptr"], z[f"{prefix}_fix_j"], z[f"{prefix}_fix_s"]
    return ([J[ptr[i]:ptr[i + 1]] for i in range(len(ptr) - 1)],
            [S[ptr[i]:ptr[i + 1]] for i in range(len(ptr) - 1)])


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
