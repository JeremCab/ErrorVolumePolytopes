"""Rounding: an affine map that makes the polytope near-isotropic, to speed up mixing.

Hit-and-Run mixes in about n^2 (R/r)^2 moves, where R/r measures how elongated the body is.
If y = mu + L w, with mu and L L^T the mean and covariance of the uniform law on the polytope,
the polytope in w-coordinates is in near-isotropic position (R/r of order n at worst, instead
of the ratio of its longest to its shortest extent). The uniform law in y corresponds to the
uniform law in w (constant Jacobian), and the ratio of lengths along a line is preserved, so
the estimated quantities do not change; only the moves do. mu and L are estimated from samples
of pilot chains, in a few rounds (each round runs in the rounding of the previous one), as in
coordinate Hit-and-Run with rounding (CHRR, Haraldsdottir et al., Bioinformatics 2017), where
the rounding is an inscribed ellipsoid instead of a sample covariance.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from src.volratio.hitrun import run_chain


@dataclass
class Rounding:
    mu: np.ndarray      # (n,) centre
    L: np.ndarray       # (n, n) lower triangular, invertible: y = mu + L w

    def to_w(self, y):
        return solve_triangular(self.L, np.asarray(y, dtype=np.float64) - self.mu, lower=True)

    def to_y(self, w):
        return self.mu + self.L @ w

    def to_w_dir(self, u):
        """The w-direction of the y-direction u (not normalised): L^{-1} u."""
        return solve_triangular(self.L, u, lower=True)

    def axis_sd(self) -> np.ndarray:
        """Standard deviations of the fitted covariance along its principal axes (descending)."""
        return np.linalg.svd(self.L, compute_uv=False)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mu=self.mu, L=self.L)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["mu"], z["L"])


def fit_rounding(states, reg: float = 1e-6) -> Rounding:
    """Rounding from samples (rows of `states`): mean and Cholesky factor of the covariance.

    `reg` * (mean variance) is added to the diagonal so that L is invertible even with few
    samples or flat directions."""
    S = np.asarray(states, dtype=np.float64)
    if S.shape[0] < 2:
        raise ValueError("need at least two samples")
    mu = S.mean(axis=0)
    C = np.cov(S, rowvar=False)
    C += reg * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    return Rounding(mu, cholesky(C, lower=True))


def fit_rounding_iteratively(poly, starts, rounds: int = 3, records: int = 1000, thin: int = 0,
                             burn_frac: float = 0.2, directions: str = "mixed", rng=0,
                             initial=None, verbose: bool = True):
    """Fit a rounding with pilot chains (no networks), `rounds` times.

    Round r runs one chain per start, in the rounding of round r-1 (none, or `initial`, at
    the first round), records `records` anchors every `thin` moves (default n), drops the
    first `burn_frac` of them and fits the rounding on the rest of all chains.
    Returns the final Rounding and, per round, the axis standard deviations of the fit."""
    thin = thin or poly.n
    R, history = initial, []
    ss = np.random.SeedSequence(rng)
    for r in range(rounds):
        seeds = ss.spawn(len(starts))
        states = []
        for s0, sd in zip(starts, seeds):
            ch = run_chain(poly, {}, 0, s0, records, thin=thin, rng=np.random.default_rng(sd),
                           directions=directions, keep_states=True, rounding=R)
            states.append(ch.states[int(burn_frac * records):])
        R = fit_rounding(np.concatenate(states))
        sd = R.axis_sd()
        history.append(sd)
        if verbose:
            print(f"  rounding round {r + 1}/{rounds}: axis sd max {sd[0]:.3g}, median "
                  f"{np.median(sd):.3g}, min {sd[-1]:.3g}", flush=True)
    return R, history
