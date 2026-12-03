"""Deterministic partition of the extended polytope into linear regions of Ñ.

Implements Algorithm 1 of the note "Deterministic Extended Polytope Partition"
(paper/polpart/polpart.tex), as a depth-first search so that leaves (= correct
subpolytopes Ξ_y) are produced one by one and the run can be stopped after a given
number of leaves, LPs or seconds, and resumed later.

Correspondence with the note
----------------------------
* Removing a first-layer neuron j and redirecting its connections (procedure Remove)
  is implemented by *fixing its state*: the excitation of every hidden neuron is kept
  as an affine function `aff[j] = [b, w]` of the input, which is defined as soon as all
  hidden predecessors of j are fixed (j is then a first-layer neuron of Ñ_v). This is
  exactly the shortcut-weight recursion (8) of the paper restricted to fixed neurons,
  and equals the weights obtained by repeated redirection with  w_li <- w_li + w_lj w_ji.
* The range [xi_j^-, xi_j^+] of a first-layer neuron over Ξ_v is decided with LPs.
  To save LPs, a pool of points known to lie in Ξ_v (the data point and earlier LP
  solutions) is kept: if two pool points already give xi_j > tol and xi_j < -tol, then
  j provably changes sign on Ξ_v and no LP is needed; LPs are only solved to *prove*
  that a neuron is fixed (or to find a point on its other side). The branching rule
  then uses the pool estimates of xi_j^+ and xi_j^- (`branching="balanced"`), or the
  exact LP values (`branching="balanced_exact"`, two LPs per candidate per node).
* All decisions use the distance to the hyperplane, xi_j / ||w_j||, so `tol` is in
  input units and invariant under rescaling of the weights of j. A neuron whose
  hyperplane cuts Ξ_v only within distance `tol` of its boundary is treated as fixed:
  cells thinner than `tol` are not resolved.

Usage
-----
    lp = PolytopeLP(A_base, b_base, lb=-1, ub=1)           # extended polytope (9),(10),(12)
    algo = DFSPartition(net_q, lp, x0=x, config=PartitionConfig(max_leaves=100))
    store = algo.run()                                     # PartitionStore
    # later, to continue the same run:
    algo = DFSPartition(net_q, lp, store=PartitionStore.load(dir), config=...)
    store = algo.run()
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .lp import PolytopeLP
from .relu_net import ReLUNet
from .store import PartitionStore

UNDET, INACT, ACT = -1, 0, 1


@dataclass
class PartitionConfig:
    tol: float = 1e-6              # distance (input units) below which a sign is "zero"
    branching: str = "balanced"    # "balanced" | "balanced_exact" | "first"
    max_leaves: int | None = None  # stop after this many leaves (partial partition)
    max_lps: int | None = None     # stop after this many LPs
    time_limit: float | None = None  # stop after this many seconds
    pool_size: int = 256           # max number of feasible points kept per node
    member_tol: float = 1e-9       # slack when sending pool points to a child
    store_outputs: bool = True     # keep the affine output map of each leaf
    checkpoint_dir: str | None = None
    checkpoint_every: float = 600.0  # seconds between checkpoints (if checkpoint_dir)
    verbose: int = 0


# =========================================================================== state
class NetState:
    """State of Ñ along the current root-to-node path: which neurons are fixed, and
    the affine excitation of every neuron whose hidden predecessors are all fixed."""

    def __init__(self, net: ReLUNet):
        self.net = net
        H, n = net.H, net.n
        self.status = np.full(H, UNDET, dtype=np.int8)
        self.pending = net.n_hidden_preds().copy()     # number of non-fixed hidden preds
        self.aff = np.zeros((H, n + 1))
        self.norm = np.zeros(H)
        self.cand = set()                              # first-layer, not fixed
        self.n_undet = H
        first = np.flatnonzero(self.pending == 0)
        self._compute(first)
        self.cand.update(first.tolist())

    def _compute(self, J):
        if len(J) == 0:
            return
        net = self.net
        rows = np.zeros((len(J), net.n + 1))
        rows[:, 0] = net.bh[J]
        rows[:, 1:] = net.Win[J].toarray()
        act = np.flatnonzero(self.status == ACT)
        if act.size:
            sub = net.Wh[J][:, act]
            if sub.nnz:
                rows += sub @ self.aff[act]
        self.aff[J] = rows
        self.norm[J] = np.linalg.norm(rows[:, 1:], axis=1)

    def _consumers(self, J):
        C = self.net._cons[:, J]
        return C.indices

    def fix_many(self, J, S):
        """Fix first-layer neurons J (all in `cand`) to states S."""
        J = np.asarray(J, dtype=np.int64)
        if J.size == 0:
            return
        self.status[J] = np.asarray(S, dtype=np.int8)
        self.cand.difference_update(J.tolist())
        self.n_undet -= J.size
        C = self._consumers(J)
        if C.size:
            np.subtract.at(self.pending, C, 1)
            new = np.unique(C[self.pending[C] == 0])
            self._compute(new)
            self.cand.update(new.tolist())

    def unfix_many(self, J):
        J = np.asarray(J, dtype=np.int64)
        if J.size == 0:
            return
        C = self._consumers(J)
        if C.size:
            was_ready = np.unique(C[self.pending[C] == 0])
            self.cand.difference_update(was_ready.tolist())
            np.add.at(self.pending, C, 1)
        self.status[J] = UNDET
        self.n_undet += J.size
        self.cand.update(J.tolist())

    def replay(self, J, S):
        """Fix J (in a valid topological order, e.g. as recorded) without LPs.
        Returns the list of batches applied, for undo."""
        J = np.asarray(J, dtype=np.int64)
        S = np.asarray(S, dtype=np.int8)
        todo = np.ones(J.size, dtype=bool)
        batches = []
        while todo.any():
            ready = todo & (self.pending[J] == 0) & (self.status[J] == UNDET)
            if not ready.any():
                raise RuntimeError("replay: fixes are not in a valid order")
            self.fix_many(J[ready], S[ready])
            batches.append(J[ready])
            todo &= ~ready
        return batches

    def outputs(self):
        net = self.net
        out = np.zeros((net.m, net.n + 1))
        out[:, 0] = net.bout
        out[:, 1:] = net.Wout_in.toarray()
        act = np.flatnonzero(self.status == ACT)
        if act.size:
            out += net.Wout_h[:, act] @ self.aff[act]
        return out


# =========================================================================== DFS
@dataclass
class _Frame:
    path: str
    branch: tuple | None            # (k, state, row) of the branching that created it
    pool: np.ndarray                # feasible points of the node, (p, n)
    log: list = field(default_factory=list)   # batches (J, S) fixed at this node
    children: list | None = None    # unexplored child frames (after processing)
    pushed: bool = False


class DFSPartition:
    def __init__(self, net: ReLUNet, lp: PolytopeLP, x0=None, config: PartitionConfig | None = None,
                 store: PartitionStore | None = None):
        """net: approximated network Ñ; lp: the extended polytope (nothing pushed);
        x0: a point of the extended polytope (the data point), used to seed the pool;
        store: an existing (partial) store to resume."""
        if lp.n != net.n:
            raise ValueError("input dimension mismatch between network and polytope")
        if lp.depth:
            raise ValueError("the LP must not contain pushed constraints")
        self.net, self.lp = net, lp
        self.cfg = config or PartitionConfig()
        self.st = NetState(net)
        self.x0 = None if x0 is None else np.asarray(x0, dtype=np.float64).ravel()
        self.store = store or PartitionStore(net.n, net.H, net.m)
        self.stats = dict(lp_count=0, nodes=0, pool_certified=0)
        self._stack: list[_Frame] = []
        self.stopped = False

    # ------------------------------------------------------------- public
    def run(self) -> PartitionStore:
        cfg = self.cfg
        self._t0 = time.perf_counter()
        self._last_ckpt = self._t0
        self._lp0, self._lpt0 = self.lp.n_solves, self.lp.solve_time
        resumed = bool(self.store.frontier) or bool(self.store.internal) or bool(self.store.leaves)
        if not resumed:
            pool = self.x0[None, :] if self.x0 is not None else np.zeros((0, self.net.n))
            todo = [dict(path="", point=None, _pool=pool)]
        else:
            todo = list(self.store.frontier)
        self.store.frontier = []
        self._todo_rest = []
        for i, item in enumerate(todo):
            if self.stopped:
                self.store.frontier.extend(dict(path=t["path"], point=t.get("point"))
                                           for t in todo[i:])
                break
            self._todo_rest = [dict(path=t["path"], point=t.get("point")) for t in todo[i + 1:]]
            self._explore(item)
        self._todo_rest = []
        self._finish()
        return self.store

    # ------------------------------------------------------------- internals
    def _explore(self, item):
        """DFS of the subtree rooted at a frontier node (or the root)."""
        path = item["path"]
        undo_batches, pushed = [], 0
        # rebuild the state of the parent of `path` (no LP), then the frame of `path`
        for d in range(len(path)):
            rec = self.store.internal[path[:d]]
            undo_batches += self.st.replay(rec["fix_j"], rec["fix_s"])
            if d < len(path) - 1:
                self._push_branch(rec["row"], path[d])
                pushed += 1
        if path:
            rec = self.store.internal[path[:-1]]
            state = ACT if path[-1] == "1" else INACT
            branch = (rec["k"], state, rec["row"])
        else:
            branch = None
        if "_pool" in item:
            pool = item["_pool"]
        elif item.get("point") is not None:
            pool = np.asarray(item["point"], dtype=np.float64)[None, :]
        else:
            pool = np.zeros((0, self.net.n))
        self._dfs(_Frame(path, branch, pool))
        for _ in range(pushed):
            self.lp.pop()
        for J in reversed(undo_batches):
            self.st.unfix_many(J)

    def _push_branch(self, row, bit):
        if bit == "1":            # xi_k >= 0   <=>   -w.y <= b0
            self.lp.push(-row[1:], row[0])
        else:                     # xi_k <= 0   <=>    w.y <= -b0
            self.lp.push(row[1:], -row[0])

    def _dfs(self, root: _Frame):
        stack = [root]
        self._stack = stack
        while stack:
            f = stack[-1]
            if f.children is None:                       # enter and process the node
                self._enter(f)
                kind = self._resolve(f)
                self.stats["nodes"] += 1
                if kind == "leaf":
                    self._record_leaf(f)
                    f.children = []
                elif kind == "empty":
                    self.store.empty.append(f.path)
                    f.children = []
                else:
                    f.children = self._branch(f)
                self._maybe_stop_or_checkpoint()
                if self.stopped:
                    self._collect_frontier()
                    self._unwind()
                    return
            if f.children:
                stack.append(f.children.pop(0))
            else:
                self._exit(f)
                stack.pop()

    def _enter(self, f: _Frame):
        if f.branch is not None:
            k, state, row = f.branch
            self._push_branch(row, "1" if state == ACT else "0")
            f.pushed = True
            self.st.fix_many([k], [state])
            f.log.append((np.array([k]), np.array([state], dtype=np.int8)))

    def _exit(self, f: _Frame):
        for J, _ in reversed(f.log):
            self.st.unfix_many(J)
        f.log = []
        if f.pushed:
            self.lp.pop()
            f.pushed = False

    def _unwind(self):
        while self._stack:
            self._exit(self._stack.pop())

    # -------------------------------------------------------------- one node
    def _lp_max(self, c):
        val, y = self.lp.maximize(c)
        self.stats["lp_count"] += 1
        return val, y

    def _add_point(self, f: _Frame, y):
        P = np.vstack([f.pool, y[None, :]])
        if P.shape[0] > self.cfg.pool_size:
            P = P[-self.cfg.pool_size:]
        f.pool = P

    def _resolve(self, f: _Frame) -> str:
        """Fix every neuron that is provably fixed on the node. Returns 'leaf', 'empty'
        or 'branch' (then f.ranges holds the candidates and their ranges)."""
        st, tol = self.st, self.cfg.tol
        exact_cache = {}
        while True:
            if not st.cand:
                return "leaf"
            C = np.array(sorted(st.cand), dtype=np.int64)
            R = st.aff[C]
            nr = st.norm[C]
            fixJ, fixS = [], []
            zero = nr <= 1e-12 * (1.0 + np.abs(R[:, 0]))
            for j, b0 in zip(C[zero], R[zero, 0]):      # constant excitation
                fixJ.append(j)
                fixS.append(ACT if b0 > 0 else INACT)
            C, R, nr = C[~zero], R[~zero], nr[~zero]
            R = R / nr[:, None]                          # signed distance functions
            if f.pool.shape[0]:
                D = R[:, 0][None, :] + f.pool @ R[:, 1:].T
                hi, lo = D.max(axis=0), D.min(axis=0)
            else:
                hi, lo = np.full(C.size, -np.inf), np.full(C.size, np.inf)
            decided = np.zeros(C.size, dtype=bool)
            for t in np.flatnonzero((hi <= tol) | (lo >= -tol)):
                if hi[t] > tol and lo[t] < -tol:
                    self.stats["pool_certified"] += 1
                    continue                               # certified by a new point
                if hi[t] <= tol:
                    val, y = self._lp_max(R[t, 1:])
                    if val is None:
                        return "empty"
                    val += R[t, 0]
                    if val <= tol:
                        fixJ.append(C[t]); fixS.append(INACT); decided[t] = True
                else:
                    val, y = self._lp_max(-R[t, 1:])
                    if val is None:
                        return "empty"
                    val = R[t, 0] - val
                    if val >= -tol:
                        fixJ.append(C[t]); fixS.append(ACT); decided[t] = True
                self._add_point(f, y)
                d = R[:, 0] + R[:, 1:] @ y
                hi, lo = np.maximum(hi, d), np.minimum(lo, d)
            if fixJ:
                J = np.array(fixJ, dtype=np.int64)
                S = np.array(fixS, dtype=np.int8)
                st.fix_many(J, S)
                f.log.append((J, S))
                continue
            # every candidate changes sign on the node
            if self.cfg.branching == "balanced_exact":
                for t, j in enumerate(C):
                    if j not in exact_cache:
                        vmax, y1 = self._lp_max(R[t, 1:])
                        vmin, y2 = self._lp_max(-R[t, 1:])
                        if vmax is None or vmin is None:
                            return "empty"
                        exact_cache[j] = (R[t, 0] + vmax, R[t, 0] - vmin)
                        self._add_point(f, y1)
                        self._add_point(f, y2)
                    hi[t], lo[t] = exact_cache[j]
            f.ranges = (C, hi, lo)
            return "branch"

    def _branch(self, f: _Frame):
        C, hi, lo = f.ranges
        if self.cfg.branching == "first":
            t = 0
        else:
            t = int(np.argmin(np.abs(hi + lo) / (hi - lo)))
        k = int(C[t])
        row = self.st.aff[k].copy()
        fix_j = np.concatenate([J for J, _ in f.log]) if f.log else np.zeros(0, np.int64)
        fix_s = np.concatenate([S for _, S in f.log]) if f.log else np.zeros(0, np.int8)
        self.store.internal[f.path] = dict(k=k, row=row, fix_j=fix_j, fix_s=fix_s)
        d = (row[0] + f.pool @ row[1:]) / self.st.norm[k]
        mt = self.cfg.member_tol
        c1 = _Frame(f.path + "1", (k, ACT, row), f.pool[d >= -mt])
        c0 = _Frame(f.path + "0", (k, INACT, row), f.pool[d <= mt])
        return [c1, c0] if c1.pool.shape[0] >= c0.pool.shape[0] else [c0, c1]

    def _record_leaf(self, f: _Frame):
        st = self.st
        if f.pool.shape[0] == 0:                       # no point known: ask the LP for one
            val, y = self._lp_max(np.zeros(self.net.n))
            f.pool = y[None, :] if y is not None else f.pool
        fix_j = np.concatenate([J for J, _ in f.log]) if f.log else np.zeros(0, np.int64)
        fix_s = np.concatenate([S for _, S in f.log]) if f.log else np.zeros(0, np.int8)
        self.store.leaves.append(dict(
            path=f.path,
            pattern=np.packbits(st.status == ACT),
            out=st.outputs() if self.cfg.store_outputs else None,
            point=f.pool.mean(axis=0) if f.pool.shape[0] else np.full(self.net.n, np.nan),
            fix_j=fix_j, fix_s=fix_s))
        if self.cfg.verbose:
            print(f"leaf {len(self.store.leaves):6d}  depth {len(f.path):4d}  "
                  f"LPs {self.stats['lp_count']:8d}  t={time.perf_counter() - self._t0:8.1f}s")

    # -------------------------------------------------------------- stop / save
    def _maybe_stop_or_checkpoint(self):
        cfg, now = self.cfg, time.perf_counter()
        if ((cfg.max_leaves is not None and len(self.store.leaves) >= cfg.max_leaves)
                or (cfg.max_lps is not None and self.stats["lp_count"] >= cfg.max_lps)
                or (cfg.time_limit is not None and now - self._t0 >= cfg.time_limit)):
            self.stopped = True
            return
        if cfg.checkpoint_dir and now - self._last_ckpt >= cfg.checkpoint_every:
            saved = self.store.frontier
            self.store.frontier = saved + self._frontier_snapshot() + self._todo_rest
            self._update_meta(status="running")
            self.store.save(cfg.checkpoint_dir)
            self.store.frontier = saved
            self._last_ckpt = now

    def _frontier_snapshot(self):
        out = []
        for fr in self._stack:
            for c in (fr.children or []):
                pt = c.pool.mean(axis=0) if c.pool.shape[0] else None
                out.append(dict(path=c.path, point=pt))
        return out

    def _collect_frontier(self):
        self.store.frontier.extend(self._frontier_snapshot())

    def _update_meta(self, status):
        m = self.store.meta
        m["config"] = {k: v for k, v in vars(self.cfg).items()}
        m["status"] = status
        m["lp_backend"] = self.lp.backend
        el = time.perf_counter() - self._t0
        m.setdefault("history", [])
        m["last_run"] = dict(seconds=el, lps=self.lp.n_solves - self._lp0,
                             lp_seconds=self.lp.solve_time - self._lpt0, **self.stats)

    def _finish(self):
        self._update_meta(status="complete" if self.store.complete else "partial")
        self.store.meta["history"].append(dict(self.store.meta["last_run"]))
        if self.cfg.checkpoint_dir:
            self.store.save(self.cfg.checkpoint_dir)


# =========================================================================== helpers
def linear_region_polytope(net: ReLUNet, x, c: int | None = None):
    """Polytope where `net` has the activation pattern of x (constraints (10)) and,
    if c is given, predicts class c (constraints (9)). Convention A y + b <= 0.

    Useful to build an extended polytope Ξ̄_x from a small original network N in tests;
    for the real networks use `src.optim.build_polytopes` (same constraints)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    pat = net.pattern(x)[0]
    st = NetState(net)
    order = np.arange(net.H)
    st.replay(order, np.where(pat, ACT, INACT))
    s = np.where(pat, -1.0, 1.0)                 # active: -xi <= 0 ; inactive: xi <= 0
    A = s[:, None] * st.aff[:, 1:]
    b = s * st.aff[:, 0]
    if c is not None:
        out = st.outputs()
        D = np.delete(out - out[c], c, axis=0)   # out_j - out_c <= 0
        A = np.vstack([A, D[:, 1:]])
        b = np.concatenate([b, D[:, 0]])
    return A, b


def leaf_of_points(store: PartitionStore, Y, tol: float = 0.0):
    """For each row y of Y, the indices of the leaves whose path constraints hold at y
    (the points are assumed to lie in the extended polytope). Mostly for tests."""
    Y = np.atleast_2d(Y)
    res = [[] for _ in range(Y.shape[0])]
    for i in range(store.n_leaves):
        A, b = store.leaf_polytope(i)
        ok = np.all(Y @ A.T + b <= tol, axis=1) if A.size else np.ones(Y.shape[0], bool)
        for p in np.flatnonzero(ok):
            res[p].append(i)
    return res
