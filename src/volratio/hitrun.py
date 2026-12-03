"""Hit-and-Run on a polytope, with the exact class fraction of every chord.

Target: for a data point x of class c, the volume ratio (17) on the extended polytope

    gamma_x = vol{y in Xi_bar_x : N~(y) predicts c} / vol(Xi_bar_x).

Hit-and-Run (Smith 1984) moves from y_t along a uniformly random direction u_t to a
uniform point of the chord {y_t + t u_t} ∩ Xi_bar_x; its stationary law is uniform on
Xi_bar_x. Instead of only recording the class of the next point (a 0/1 count), we
record the exact fraction r_t of the chord on which N~ predicts c (ExactLine,
`src.volratio.line`). Given y_t and u_t the next point is uniform on that chord, so
r_t = P(N~(y_{t+1}) = c | y_t, u_t), and at stationarity E[r_t] = gamma_x: the mean of
the r_t estimates gamma_x, with lower variance than the count (Rao-Blackwellisation).

The polytope is {y : A y + b <= 0} ∩ [lo, hi]^n (repository convention); the box is
handled analytically, never by clipping. The chain must start strictly inside, e.g.
at the Chebyshev centre (`src.optim.chebyshev.chebyshev_radius`); the data point
itself usually lies on hundreds of faces of the box.

One chain can serve several networks at once (e.g. several bit-widths): the chain
only depends on the polytope, so the estimates are paired.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from src.volratio.line import LineRestrictor


class Polytope:
    """{y : A y + b <= 0} ∩ [lo, hi]^n, with chord computations."""

    def __init__(self, A, b, lo=-1.0, hi=1.0, zero_tol=1e-12):
        A = np.ascontiguousarray(np.asarray(A, dtype=np.float64))
        b = np.asarray(b, dtype=np.float64).ravel()
        nrm = np.linalg.norm(A, axis=1)
        zero = nrm <= zero_tol
        if np.any(b[zero] > zero_tol):
            raise ValueError("a zero row with positive constant: the polytope is empty")
        self.A, self.b = A[~zero], b[~zero]      # vacuous rows removed
        self.AF = np.asfortranarray(self.A)       # column access for coordinate moves
        self._nrm = np.linalg.norm(self.A, axis=1)
        self.lo, self.hi = float(lo), float(hi)
        self.n = A.shape[1]

    def slack(self, y):
        """-(A y + b), >= 0 inside."""
        return -(self.A @ y + self.b)

    def margin(self, y):
        """Smallest distance-like slack (rows and box); > 0 strictly inside."""
        return min(float(np.min(self.slack(y) / self._nrm)) if len(self.b) else np.inf,
                   float(np.min(y - self.lo)), float(np.min(self.hi - y)))

    def rounded(self, mu, L) -> "Polytope":
        """The same polytope in rounded coordinates w, y = mu + L w (L invertible).

        Rows: A L w + (A mu + b) <= 0, then the box as general rows L w <= hi - mu and
        -L w <= mu - lo (in this order, so that the first rows correspond to the rows of A).
        The returned polytope has no box of its own (lo = -inf, hi = +inf)."""
        n = self.n
        A2 = np.vstack([self.A @ L, L, -L])
        b2 = np.concatenate([self.A @ mu + self.b, mu - self.hi, self.lo - mu])
        P = Polytope(A2, b2, lo=-np.inf, hi=np.inf)
        if P.A.shape[0] != self.A.shape[0] + 2 * n:
            raise ValueError("rounding produced zero rows: L is not invertible")
        return P

    def chord(self, y, u, slack, Au):
        """Interval [t_lo, t_hi] of t with y + t u in the polytope (slack = -(Ay+b), Au = A u)."""
        s = np.maximum(slack, 0.0)
        t_hi, t_lo = np.inf, -np.inf
        pos, neg = Au > 0, Au < 0
        if pos.any():
            t_hi = float(np.min(s[pos] / Au[pos]))
        if neg.any():
            t_lo = float(np.max(s[neg] / Au[neg]))
        up, dn = u > 0, u < 0
        if up.any():
            t_hi = min(t_hi, float(np.min((self.hi - y[up]) / u[up])))
            t_lo = max(t_lo, float(np.max((self.lo - y[up]) / u[up])))
        if dn.any():
            t_hi = min(t_hi, float(np.min((self.lo - y[dn]) / u[dn])))
            t_lo = max(t_lo, float(np.max((self.hi - y[dn]) / u[dn])))
        return min(t_lo, 0.0), max(t_hi, 0.0)


@dataclass
class ChainResult:
    names: list                  # network names, in the order of the arrays below
    c: int                       # target class
    frac: np.ndarray             # (T, k, m) class fractions of each recorded chord
    count: np.ndarray            # (T, k) class of N~ at the next state (0/1 estimator)
    pieces: np.ndarray           # (T, k) number of linear pieces of N~ along the chord
    chord_len: np.ndarray        # (T,) Euclidean length of each recorded chord (total length)
    correct_len: np.ndarray      # (T, k) length of the part of the chord where N~_k predicts c
    start: np.ndarray
    end: np.ndarray
    burn_in: int
    seconds: float
    min_margin: float            # smallest margin of the visited states (must be >= 0)
    meta: dict = field(default_factory=dict)
    states: np.ndarray | None = None   # (T, n) anchors y_t of the recorded chords (keep_states)

    def ratios(self, name=None) -> np.ndarray:
        """r_t = fraction of chord t on which the network predicts c, (T,) or (T, k)."""
        r = self.frac[:, :, self.c]
        return r if name is None else r[:, self.names.index(name)]

    def lengths(self, name):
        """(total, correct): chord lengths and lengths of their parts classified c, each (T,).

        gamma_x is estimated by the mean of correct / total (one ratio per chord); the ratio
        of the sums, sum(correct) / sum(total), weights chords by their length and estimates
        another quantity."""
        return self.chord_len, self.correct_len[:, self.names.index(name)]

    def hits(self, name=None) -> np.ndarray:
        h = (self.count == self.c).astype(np.float64)
        return h if name is None else h[:, self.names.index(name)]


def _coord_move(poly, y, slack, j, rng):
    """One coordinate Hit-and-Run move along axis j (O(m)); updates y and slack in place."""
    col = poly.AF[:, j]
    s = np.maximum(slack, 0.0)
    t_hi, t_lo = poly.hi - y[j], poly.lo - y[j]
    pos, neg = col > 0, col < 0
    if pos.any():
        t_hi = min(t_hi, float(np.min(s[pos] / col[pos])))
    if neg.any():
        t_lo = max(t_lo, float(np.max(s[neg] / col[neg])))
    t_lo, t_hi = min(t_lo, 0.0), max(t_hi, 0.0)
    t = rng.uniform(t_lo, t_hi)
    y[j] = min(max(y[j] + t, poly.lo), poly.hi)
    slack -= t * col


def _rounded_move(rpoly, w, slack_w, coord, rng):
    """One unrecorded move in rounded coordinates (updates w and slack_w in place)."""
    n = w.size
    if coord:
        _coord_move(rpoly, w, slack_w, int(rng.integers(n)), rng)
        return
    v = rng.standard_normal(n)
    v /= np.linalg.norm(v)
    Av = rpoly.A @ v
    t_lo, t_hi = rpoly.chord(w, v, slack_w, Av)
    if not (np.isfinite(t_lo) and np.isfinite(t_hi)):
        raise RuntimeError("unbounded chord: the polytope is not bounded")
    t = rng.uniform(t_lo, t_hi)
    w += t * v
    slack_w -= t * Av


def run_chain(poly: Polytope, nets: dict, c: int, start, n_steps: int, burn_in: int = 0,
              thin: int = 1, rng=None, directions: str = "mixed", refresh: int = 1000,
              verbose: int = 0, keep_states: bool = False, rounding=None) -> ChainResult:
    """Hit-and-Run chain on `poly`, recording the exact class fractions of chords.

    nets       : {name: ReLUNet or LineRestrictor}, evaluated on the same chords
    c          : target class
    start      : strictly interior starting point
    n_steps    : number of recorded chords
    burn_in    : moves before the first recorded block
    thin       : moves per recorded chord (the last move of each block is recorded;
                 the others only move the chain). Total moves: burn_in + n_steps * thin.
    directions : the scheme.
                 "mixed"  (default) — MIXED scheme: unrecorded moves along coordinate
                            axes (O(m) each, much cheaper), recorded moves along uniform
                            random directions. Not covered by the variance guarantee.
                            With thin=1 every move is recorded, so it equals "sphere"
                            except for the burn-in moves (coordinate moves).
                 "sphere" — PURE scheme: every move, recorded or not, along a
                            uniform random direction (classical Hit-and-Run). The variance
                            guarantee of paper/volratio/rb_variance.tex applies.
                 "coord"  — pure scheme along random coordinate axes (also covered).
                 Each kind of move leaves the uniform law invariant, hence so does any
                 composition of them: all three chains target the uniform law.
    keep_states: also return the anchor y_t of every recorded chord (T x n floats)
    rounding   : None (standard) or a `Rounding` (mu, L) from `src.volratio.rounding`.
                 With a rounding, the UNRECORDED moves (burn-in and thinning) are made in the
                 rounded coordinates w (y = mu + L w), where the polytope is near-isotropic:
                 along rounded axes ("mixed", "coord") or uniform directions in w ("sphere").
                 RECORDED moves are unchanged (uniform direction, or a coordinate axis for
                 "coord", in the original space), so the recorded chords, their lengths and
                 fractions keep their meaning. Every move leaves the uniform law invariant
                 (an affine map preserves it). With thin = 1 and no burn-in it has no effect.
    refresh    : recompute the slack -(A y + b) from scratch every `refresh` moves
                 (it is otherwise updated incrementally)
    """
    if directions not in ("sphere", "coord", "mixed"):
        raise ValueError(directions)
    rng = np.random.default_rng(rng)
    names = list(nets)
    restr = [v if isinstance(v, LineRestrictor) else LineRestrictor(v) for v in nets.values()]
    m = restr[0].net.m if restr else 0
    y = np.asarray(start, dtype=np.float64).ravel().copy()
    n = y.size
    start_y = y.copy()
    marg0 = poly.margin(y)
    if not marg0 > 0:
        raise ValueError(f"the start is not strictly inside the polytope (margin {marg0:.3e})")
    slack = poly.slack(y)
    min_margin = marg0
    if rounding is not None:
        rpoly = poly.rounded(rounding.mu, rounding.L)
        mA = poly.A.shape[0]
        w = rounding.to_w(y)
        slack_w = rpoly.slack(w)
        if not np.min(slack_w) > 0:
            raise ValueError("the start is not strictly inside in rounded coordinates")

    T = n_steps
    frac = np.zeros((T, len(names), m))
    count = np.zeros((T, len(names)), dtype=np.int64)
    pieces = np.zeros((T, len(names)), dtype=np.int64)
    clen = np.zeros(T)
    states = np.zeros((T, n)) if keep_states else None
    corr = np.zeros((T, len(names)))
    t0 = time.perf_counter()
    total = burn_in + n_steps * thin
    for step in range(total):
        k_rel = step - burn_in
        recorded = k_rel >= 0 and (k_rel % thin == thin - 1)
        coord = directions == "coord" or (directions == "mixed" and not recorded)
        if rounding is not None and not recorded:
            _rounded_move(rpoly, w, slack_w, coord, rng)
        elif coord and not recorded:
            _coord_move(poly, y, slack, int(rng.integers(n)), rng)
        else:
            if rounding is not None:                 # back to the original space
                y = rounding.to_y(w)
                slack = slack_w[:mA]                 # view: updated in place below
                min_margin = min(min_margin, poly.margin(y))   # before any clipping
            if coord:
                u = np.zeros(n)
                u[int(rng.integers(n))] = 1.0
                Au = poly.AF[:, int(np.flatnonzero(u)[0])].copy()
            else:
                u = rng.standard_normal(n)
                u /= np.linalg.norm(u)
                Au = poly.A @ u
            t_lo, t_hi = poly.chord(y, u, slack, Au)
            if not (np.isfinite(t_lo) and np.isfinite(t_hi)):
                raise RuntimeError("unbounded chord: the polytope is not bounded")
            t_new = rng.uniform(t_lo, t_hi)
            if recorded and keep_states:
                states[k_rel // thin] = y
            if recorded:
                rec = k_rel // thin
                if t_hi > t_lo:
                    p0, p1 = y + t_lo * u, y + t_hi * u
                    tau = (t_new - t_lo) / (t_hi - t_lo)
                    clen[rec] = t_hi - t_lo
                    for k, R in enumerate(restr):
                        res = R.restrict(p0, p1)
                        frac[rec, k] = res.class_fractions()
                        corr[rec, k] = frac[rec, k, c] * clen[rec]
                        count[rec, k] = int(res.class_at(tau)[0])
                        pieces[rec, k] = res.n_pieces
                else:        # zero-length chord (does not happen strictly inside)
                    for k, R in enumerate(restr):
                        cls = int(np.argmax(R.net.forward(y)[0][0]))
                        frac[rec, k, cls] = 1.0
                        count[rec, k] = cls
                        pieces[rec, k] = 1
            y += t_new * u
            np.clip(y, poly.lo, poly.hi, out=y)      # rounding level only
            slack -= t_new * Au
            if rounding is not None:                 # same move in rounded coordinates
                w += t_new * rounding.to_w_dir(u)
                slack_w[mA:mA + n] -= t_new * u
                slack_w[mA + n:] += t_new * u
            if recorded:
                min_margin = min(min_margin, poly.margin(y))
        if refresh and (step + 1) % refresh == 0:
            if rounding is not None:
                slack_w = rpoly.slack(w)
            else:
                slack = poly.slack(y)
        if verbose and (step + 1) % verbose == 0:
            print(f"  move {step + 1}/{total}  {time.perf_counter() - t0:.1f}s", flush=True)
    if rounding is not None:
        y = rounding.to_y(w)
    min_margin = min(min_margin, poly.margin(y))
    return ChainResult(names=names, c=c, frac=frac, count=count, pieces=pieces,
                       chord_len=clen, correct_len=corr, start=start_y, end=y, burn_in=burn_in,
                       seconds=time.perf_counter() - t0, min_margin=min_margin,
                       meta=dict(directions=directions, n=n, thin=thin, moves=total,
                                 rounded=rounding is not None),
                       states=states)
