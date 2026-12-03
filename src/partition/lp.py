"""Persistent LP over a polytope with a stack of extra constraints.

The partition algorithm solves many LPs over the same polytope: at a node v of the
tree, only the objective changes (one LP per neuron), and going from a node to a child
adds a single constraint. A *persistent* solver keeps its model, so constraints are
pushed and popped without rebuilding it (scipy.optimize.linprog rebuilds everything at
every call).

Warm start (`warm_start=True`: re-solve from the previous basis) is OFF by default for
HiGHS. Measured on the FashionMNIST MLP extended polytope (1929 x 784, objectives =
neuron weights of the 4-bit network): warm 2.3 s/LP on average (max 10.6 s), cold
1.4 s/LP (max 4.8 s). After an objective change the old basis is not dual feasible and
HiGHS's dual simplex pays for it. Gurobi handles objective changes with the primal
simplex and may behave differently -- to be measured.

    lp = PolytopeLP(A, b, lb, ub)          # polytope {y : A y + b <= 0, lb <= y <= ub}
    lp.push(a, r)                          # add  a . y <= r   (depth-first descent)
    val, y = lp.maximize(c)                # max c . y  (val is None if infeasible)
    lp.pop()                               # remove the last pushed constraint

The convention A y + b <= 0 is the one used throughout this repository
(`src/optim/build_polytopes.py`). Rows are scaled to unit Euclidean norm before being
passed to the solver; this does not change the polytope but improves conditioning.

Backends
--------
"highs"  : HiGHS through `highspy` if installed, otherwise through the copy of the same
           bindings that ships with SciPy >= 1.15 (`scipy.optimize._highspy._core`).
"gurobi" : Gurobi through `gurobipy` (needs a licence; the pip package has a size-limited
           licence, enough for small tests).
"scipy"  : `scipy.optimize.linprog` on the full model at every call. No warm start; only
           meant as an independent reference in tests.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp


class LPError(RuntimeError):
    """The solver stopped without proving optimality or infeasibility."""


def _normalize_rows(A, r):
    A = sp.csr_matrix(A, dtype=np.float64)
    norms = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    keep = norms > 0
    if not np.all(keep):
        # a zero row  0 <= r  is either void or makes the polytope empty
        if np.any(r[~keep] < 0):
            raise ValueError("polytope has a zero row with negative right-hand side (empty)")
        A, r, norms = A[keep], r[keep], norms[keep]
    D = sp.diags(1.0 / norms)
    return (D @ A).tocsr(), r / norms


class PolytopeLP:
    def __init__(self, A, b, lb, ub, backend: str = "highs", time_limit: float | None = None,
                 threads: int | None = None, options: dict | None = None,
                 warm_start: bool | None = None):
        """Polytope {y : A y + b <= 0, lb <= y <= ub}. A may be dense or sparse.

        warm_start: re-solve from the previous basis (default: False for HiGHS, True for
        Gurobi, see the module docstring). options: solver parameters by name."""
        A = sp.csr_matrix(A, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64).ravel()
        self.n = A.shape[1]
        self.lb = np.broadcast_to(np.asarray(lb, dtype=np.float64), (self.n,)).copy()
        self.ub = np.broadcast_to(np.asarray(ub, dtype=np.float64), (self.n,)).copy()
        self.A, self.r = _normalize_rows(A, -b)          # A y <= r
        self.m0 = self.A.shape[0]
        self.backend = backend
        self.n_solves = 0
        self.solve_time = 0.0
        self._stack = []                                  # pushed rows (a, r), normalized
        if backend == "highs":
            self._impl = _HighsImpl(self, time_limit, threads, options or {},
                                    bool(warm_start) if warm_start is not None else False)
        elif backend == "gurobi":
            self._impl = _GurobiImpl(self, time_limit, threads, options or {},
                                     bool(warm_start) if warm_start is not None else True)
        elif backend == "scipy":
            self._impl = _ScipyImpl(self, time_limit)
        else:
            raise ValueError(f"unknown backend {backend!r}")

    # ---------------------------------------------------------------- stack
    @property
    def depth(self) -> int:
        return len(self._stack)

    def push(self, a, r: float):
        """Add the constraint a . y <= r."""
        a = np.asarray(a, dtype=np.float64).ravel()
        nrm = np.linalg.norm(a)
        if nrm == 0:
            raise ValueError("zero constraint row")
        a, r = a / nrm, float(r) / nrm
        self._stack.append((a, r))
        self._impl.push(a, r)

    def pop(self):
        self._stack.pop()
        self._impl.pop()

    # ---------------------------------------------------------------- solve
    def maximize(self, c):
        """Return (max c.y, argmax y) over the current polytope, or (None, None) if empty."""
        c = np.asarray(c, dtype=np.float64).ravel()
        t0 = time.perf_counter()
        res = self._impl.maximize(c)
        self.solve_time += time.perf_counter() - t0
        self.n_solves += 1
        return res

    def minimize(self, c):
        val, y = self.maximize(-np.asarray(c, dtype=np.float64))
        return (None, None) if val is None else (-val, y)

    def is_feasible(self, y, tol: float = 1e-7) -> bool:
        """Check y against the base polytope and the pushed rows (unit-norm rows)."""
        y = np.asarray(y, dtype=np.float64)
        if np.any(y < self.lb - tol) or np.any(y > self.ub + tol):
            return False
        if self.m0 and np.max(self.A @ y - self.r) > tol:
            return False
        return all(a @ y <= r + tol for a, r in self._stack)


# --------------------------------------------------------------------------- HiGHS
def _highs_module():
    try:
        import highspy as hs          # official bindings
        return hs, hs.Highs
    except ImportError:
        from scipy.optimize._highspy import _core as hs   # same bindings, bundled in SciPy
        return hs, hs._Highs


class _HighsImpl:
    def __init__(self, P: PolytopeLP, time_limit, threads, options, warm_start):
        hs, Highs = _highs_module()
        self.hs = hs
        self.warm = warm_start
        self.inf = hs.kHighsInf
        h = Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("solver", "simplex")
        if time_limit is not None:
            h.setOptionValue("time_limit", float(time_limit))
        if threads is not None:
            h.setOptionValue("threads", int(threads))
        for k, v in options.items():
            h.setOptionValue(k, v)
        lp = hs.HighsLp()
        lp.num_col_ = P.n
        lp.num_row_ = P.m0
        lp.col_cost_ = np.zeros(P.n)
        lp.col_lower_ = P.lb
        lp.col_upper_ = P.ub
        lp.row_lower_ = np.full(P.m0, -self.inf)
        lp.row_upper_ = P.r
        lp.a_matrix_.format_ = hs.MatrixFormat.kRowwise
        lp.a_matrix_.num_col_ = P.n
        lp.a_matrix_.num_row_ = P.m0
        lp.a_matrix_.start_ = P.A.indptr.astype(np.int32)
        lp.a_matrix_.index_ = P.A.indices.astype(np.int32)
        lp.a_matrix_.value_ = P.A.data
        st = h.passModel(lp)
        if st == hs.HighsStatus.kError:
            raise LPError("HiGHS rejected the model")
        h.changeObjectiveSense(hs.ObjSense.kMaximize)
        self.h = h
        self.P = P
        self.cols = np.arange(P.n, dtype=np.int32)

    def push(self, a, r):
        nz = np.flatnonzero(a).astype(np.int32)
        self.h.addRow(-self.inf, r, len(nz), nz, a[nz])

    def pop(self):
        last = self.h.getNumRow() - 1
        self.h.deleteRows(1, np.array([last], dtype=np.int32))

    def maximize(self, c):
        hs, h = self.hs, self.h
        h.changeColsCost(self.P.n, self.cols, c)
        if not self.warm:
            h.clearSolver()
        h.run()
        st = h.getModelStatus()
        if st == hs.HighsModelStatus.kOptimal:
            y = np.array(h.getSolution().col_value)
            return float(c @ y), y
        if st == hs.HighsModelStatus.kInfeasible:
            return None, None
        # one retry from scratch (a corrupted basis is the usual cause)
        h.clearSolver()
        h.run()
        st = h.getModelStatus()
        if st == hs.HighsModelStatus.kOptimal:
            y = np.array(h.getSolution().col_value)
            return float(c @ y), y
        if st == hs.HighsModelStatus.kInfeasible:
            return None, None
        raise LPError(f"HiGHS: {h.modelStatusToString(st)}")


# -------------------------------------------------------------------------- Gurobi
class _GurobiImpl:
    def __init__(self, P: PolytopeLP, time_limit, threads, options, warm_start):
        import gurobipy as gp
        self.warm = warm_start
        from gurobipy import GRB
        self.gp, self.GRB = gp, GRB
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        mdl = gp.Model(env=env)
        y = mdl.addMVar(P.n, lb=P.lb, ub=P.ub)
        if P.m0:
            mdl.addMConstr(P.A, y, "<", P.r)
        if time_limit is not None:
            mdl.Params.TimeLimit = float(time_limit)
        if threads is not None:
            mdl.Params.Threads = int(threads)
        for k, v in options.items():
            mdl.setParam(k, v)
        mdl.ModelSense = GRB.MAXIMIZE
        self.env, self.mdl, self.y = env, mdl, y
        self.pushed = []

    def push(self, a, r):
        self.pushed.append(self.mdl.addConstr(a @ self.y <= r))

    def pop(self):
        self.mdl.remove(self.pushed.pop())

    def maximize(self, c):
        GRB = self.GRB
        self.y.Obj = c
        if not self.warm:
            self.mdl.reset()
        self.mdl.optimize()
        st = self.mdl.Status
        if st == GRB.OPTIMAL:
            yv = np.array(self.y.X)
            return float(c @ yv), yv
        if st in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            return None, None
        raise LPError(f"Gurobi status {st}")


# --------------------------------------------------------------------------- scipy
class _ScipyImpl:
    def __init__(self, P: PolytopeLP, time_limit):
        self.P = P
        self.opts = {} if time_limit is None else {"time_limit": float(time_limit)}

    def push(self, a, r):
        pass

    def pop(self):
        pass

    def maximize(self, c):
        from scipy.optimize import linprog
        P = self.P
        rows = [P.A] + [sp.csr_matrix(a[None, :]) for a, _ in P._stack]
        A = sp.vstack(rows).tocsr() if rows else None
        r = np.concatenate([P.r] + [[r] for _, r in P._stack])
        res = linprog(-c, A_ub=A, b_ub=r, bounds=np.c_[P.lb, P.ub], method="highs",
                      options=self.opts)
        if res.status == 0:
            return float(c @ res.x), res.x
        if res.status == 2:
            return None, None
        raise LPError(f"linprog: {res.message}")
