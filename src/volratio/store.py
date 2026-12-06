"""Raw chord lengths of the chains of one data point: save, load, and estimates from them.

One .npz file per data point holds, for every chain i, recorded chord t and network k:

    total[i, t]        Euclidean length of the chord (anchor y_t, direction u_t)
    correct[i, t, k]   length of its part where N~_k predicts the class c
    count[i, t, k]     class predicted by N~_k at the point the chain moves to
    pieces[i, t, k]    number of linear pieces of N~_k along the chord

plus the start points, timings and metadata. Everything else (gamma_x, weights, error
bars, dataset averages) is computed afterwards from these arrays.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from src.volratio.diagnostics import ess, snap_ratios, split_rhat


def save_chains(path, results, **info) -> Path:
    """Save the chains (list of ChainResult, same networks and length) of one data point.

    `info`: JSON-serialisable metadata (model, sample index, bits, Chebyshev radius, ...)."""
    if not results:
        raise ValueError("no chains")
    r0 = results[0]
    if any(r.names != r0.names or r.c != r0.c or len(r.chord_len) != len(r0.chord_len)
           for r in results):
        raise ValueError("chains differ in networks, class or length")
    return save_arrays(path, total=np.stack([r.chord_len for r in results]),
                       correct=np.stack([r.correct_len for r in results]),
                       count=np.stack([r.count for r in results]),
                       pieces=np.stack([r.pieces for r in results]),
                       starts=np.stack([r.start for r in results]),
                       seconds=np.array([r.seconds for r in results]),
                       min_margin=np.array([r.min_margin for r in results]),
                       names=list(r0.names), c=r0.c, burn_in=r0.burn_in,
                       chains_meta=[dict(r.meta) for r in results], info=info)


def save_arrays(path, *, total, correct, count, pieces, starts, seconds, min_margin, names, c,
                burn_in, chains_meta, info) -> Path:
    """Write the arrays of several chains (chains x records [x networks]) atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(names=list(names), c=int(c), burn_in=int(burn_in), chains=chains_meta, info=info)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp, total=np.asarray(total, dtype=np.float64), correct=np.asarray(correct, dtype=np.float64),
        count=np.asarray(count).astype(np.int16), pieces=np.asarray(pieces).astype(np.int32),
        starts=np.asarray(starts, dtype=np.float64), seconds=np.asarray(seconds, dtype=np.float64),
        min_margin=np.asarray(min_margin, dtype=np.float64), meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)
    return path


def load_chains(path) -> dict:
    """Arrays of `save_chains` plus `names`, `c`, `burn_in`, `chains` (per-chain meta), `info`."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files if k != "meta"}
        d.update(json.loads(str(z["meta"])))
    return d


def estimates(d: dict, name, discard: int = 0) -> dict:
    """Estimates for network `name` from the saved lengths of one data point.

    gamma    : mean over all chords of correct / total (the volume ratio gamma_x)
    se, ess, rhat : standard error (ESS-based), effective sample size, split R-hat
    mean_len : mean chord length (a linear size of the polytope)
    constant : all ratios equal (se = 0 then says nothing about convergence)"""
    k = d["names"].index(name)
    tot = d["total"][:, discard:]
    cor = d["correct"][:, discard:, k]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = snap_ratios(np.where(tot > 0, cor / tot, np.nan))
    if np.isnan(r).any():
        raise ValueError("zero-length chord in the record")
    allr = r.ravel()
    ess_tot = float(sum(ess(c) for c in r))
    var = float(np.var(allr, ddof=1)) if allr.size > 1 else 0.0
    return dict(gamma=float(allr.mean()), se=float(np.sqrt(var / ess_tot)), ess=ess_tot,
                rhat=split_rhat(list(r)) if r.shape[0] > 1 else np.nan, n=int(allr.size),
                mean_len=float(tot.mean()), constant=bool(np.ptp(allr) == 0))
