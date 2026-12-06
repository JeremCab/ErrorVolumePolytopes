"""MCMC diagnostics: effective sample size, split R-hat, and the summary of chains."""
from __future__ import annotations

import numpy as np


RATIO_TOL = 1e-9


def snap_ratios(r, tol: float = RATIO_TOL) -> np.ndarray:
    """Chord ratios with values within `tol` of 0 or 1 set to exactly 0 or 1.

    correct / total of a chord lying entirely in (or out of) the class region is 1 (or 0)
    only up to rounding (e.g. 1 - 2.2e-16); without snapping, a bit-width whose chords never
    cross the class boundary would not be recognised as constant, and its R-hat and ESS would
    be computed on rounding noise. Changes gamma by less than `tol`."""
    r = np.array(r, dtype=np.float64)
    r[np.abs(r) <= tol] = 0.0
    r[np.abs(r - 1.0) <= tol] = 1.0
    return r


def autocorr(x) -> np.ndarray:
    """Autocorrelation function of a 1-D series (FFT, biased estimator)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    x = x - x.mean()
    f = np.fft.rfft(x, n=2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    return ac / ac[0] if ac[0] > 0 else np.r_[1.0, np.zeros(n - 1)]


def ess(x) -> float:
    """Effective sample size (Geyer's initial monotone positive sequence).

    A constant series carries no variance information; its ESS is reported as n."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 4 or np.var(x) == 0:
        return float(n)
    rho = autocorr(x)
    # pair sums Gamma_k = rho_{2k} + rho_{2k+1}, kept while positive and made monotone
    m = (n - 1) // 2
    G = rho[0:2 * m:2] + rho[1:2 * m:2]
    pos = np.flatnonzero(G <= 0)
    G = G[: pos[0]] if pos.size else G
    G = np.minimum.accumulate(G)
    tau = -1.0 + 2.0 * G.sum()
    return float(n / max(tau, 1.0 / n))


def split_rhat(chains) -> float:
    """Split R-hat (Gelman et al.) of a list of equal-length 1-D chains."""
    halves = []
    for c in chains:
        c = np.asarray(c, dtype=np.float64)
        h = len(c) // 2
        halves += [c[:h], c[h:2 * h]]
    X = np.array(halves)
    m, n = X.shape
    W = X.var(axis=1, ddof=1).mean()
    B = n * X.mean(axis=1).var(ddof=1)
    if W == 0:
        return 1.0 if B == 0 else np.inf
    var = (n - 1) / n * W + B / n
    return float(np.sqrt(var / W))


def summarize(results, name, discard: int = 0) -> dict:
    """Combine several chains (ChainResult) for one network.

    Returns the Rao-Blackwellised estimate (mean of the chord fractions r_t) and the
    plain count estimate (fraction of states classified c), each with its effective
    sample size, standard error and split R-hat across chains. `discard` drops that
    many further recorded steps at the start of every chain."""
    out = {}
    for key, get in (("rb", lambda r: snap_ratios(r.ratios(name))), ("count", lambda r: r.hits(name))):
        chains = [np.asarray(get(r))[discard:] for r in results]
        allv = np.concatenate(chains)
        ess_tot = float(sum(ess(c) for c in chains))
        var = float(np.var(allv, ddof=1)) if len(allv) > 1 else 0.0
        se = np.sqrt(var / ess_tot) if ess_tot > 0 else np.nan
        # constant=True: every recorded value is identical (e.g. all chords entirely
        # classified c); then se = 0 and ESS = n only say that no variation was seen,
        # not that the chain has converged.
        out[key] = dict(estimate=float(allv.mean()), se=float(se), ess=ess_tot,
                        rhat=split_rhat(chains) if len(chains) > 1 else np.nan,
                        n=int(len(allv)), constant=bool(np.ptp(allv) == 0))
    pieces = np.concatenate([r.pieces[discard:, r.names.index(name)] for r in results])
    out["pieces_median"] = float(np.median(pieces))
    out["pieces_max"] = int(pieces.max())
    return out
