"""Resumable, adaptive estimation of gamma_x for one data point (one Slurm task).

M chains (one process each) run in blocks of records. After every block all data are saved
(atomically) in the point's directory, then the diagnostics are computed; the point stops when,
for every network (bit-width), split R-hat < `rhat` and ESS >= `min_ess` (after `min_records`),
or when `max_records` is reached. A network whose ratios are all equal so far (every chord
entirely classified c, or none: "constant") carries no variance information, so R-hat and ESS
say nothing; it only counts as converged after `min_records_constant` records per chain. If the time budget of the job runs out first, the point is
left "paused" and the next job resumes it exactly where it stopped (the chain states and the
random generator states are saved with the data).

Directory of one point, e.g. results/volratio/jz/<run>/mlp_s9764/:
    chains.npz   chord lengths of all chains (format of src.volratio.store; load_chains reads it)
    state.npz    current point and random-generator state of every chain
    status.json  configuration, diagnostics per network, done flag and reason
    rounding.npz optional fitted rounding (rounding="fit")
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from src.volratio.diagnostics import ess, snap_ratios, split_rhat
from src.volratio.hitrun import Polytope, run_chain
from src.volratio.line import LineRestrictor
from src.volratio.store import load_chains, save_arrays

_MODEL_CODE = {"mlp": 1, "cnn": 2, "toy": 9}


@dataclass
class Config:
    chains: int = 4               # M chains, one process each
    scheme: str = "mixed"         # run_chain directions
    thin: int = 0                 # moves per recorded chord (0: n)
    burn_moves: int = 0           # burn-in moves before the first record (0: 10 * thin)
    block: int = 100              # records per chain and block (saved after each block)
    min_records: int = 500        # per chain, before convergence can be declared
    min_records_constant: int = 2000   # per chain, for a network whose ratios are all equal
    max_records: int = 20000      # per chain
    rhat: float = 1.01            # split R-hat threshold (every network)
    min_ess: float = 400.0        # total ESS threshold (every network)
    burn_frac: float = 0.2        # fraction of the records dropped for the diagnostics
    time_budget_h: float = 19.0   # stop launching blocks after this (job walltime minus margin)
    seed: int = 0
    rounding: str = "none"        # "none" or "fit"
    rounding_rounds: int = 2
    rounding_records: int = 500
    workers: int = -1             # processes (-1: chains; 0: run in this process, for tests)


@dataclass
class Problem:
    poly: Polytope
    nets: dict                    # {name: LineRestrictor}
    c: int
    starts: list                  # one strictly interior start per chain
    centre: np.ndarray            # strictly interior point (to nudge a start off the boundary)
    info: dict = field(default_factory=dict)


# ------------------------------------------------------------------ problems
def real_problem(model_type: str, idx: int, bits, chains: int) -> Problem:
    """Xi_bar_x of a Fashion-MNIST data point and its b-bit networks, for b in `bits`."""
    from src.volratio.realdata import (approx_nets, extended_polytope, interior_start,
                                       load_model, load_point)
    model = load_model(model_type)
    x, c = load_point(model_type, idx)
    A, b = extended_polytope(model, model_type, x, c)
    z, rho, sec = interior_start(A, b, model_type, idx)
    xv = x.reshape(-1).double().numpy()
    P = Polytope(A, b)
    nets = {int(k): LineRestrictor(v) for k, v in approx_nets(model, list(bits)).items()}
    lams = [k / chains for k in range(1, chains)]            # z, then x + l (z - x)
    starts = [z] + [xv + lam * (z - xv) for lam in lams]
    pred = {int(k): int(np.argmax(v.net.forward(xv)[0][0])) for k, v in nets.items()}
    info = dict(model=model_type, idx=int(idx), c=int(c), rows=int(A.shape[0]),
                chebyshev_radius=float(rho), start_lambdas=[0.0] + lams, pred_at_x=pred)
    return Problem(P, nets, int(c), starts, z, info)


def toy_problem(seed: int = 0, chains: int = 4) -> Problem:
    """A 3-D polytope and two small random networks (tests and demonstrations)."""
    from src.partition import ReLUNet
    rng = np.random.default_rng(seed)
    n = 3
    A = rng.normal(size=(6, n))
    b = -np.abs(rng.normal(size=6)) * 0.8 - 0.3

    def mlp(r):
        layers, d = [], n
        for s in (10, 8, 3):
            layers.append((r.normal(size=(s, d)) * 1.5, r.normal(size=s) * 0.5))
            d = s
        return ReLUNet.from_affine_layers(layers)
    Y = rng.uniform(-1, 1, size=(20000, n))
    Y = Y[np.all(Y @ A.T + b <= 0, axis=1)]
    for _ in range(200):          # two networks whose ratio for the class c is not trivial
        n4, n8 = mlp(rng), mlp(rng)
        c4 = np.argmax(n4.forward(Y)[0], 1)
        c = int(np.bincount(c4, minlength=3).argmax())
        g = [float((c4 == c).mean()), float((np.argmax(n8.forward(Y)[0], 1) == c).mean())]
        if all(0.2 < v < 0.9 for v in g):
            break
    else:
        raise RuntimeError("no non-trivial toy networks found")
    nets = {4: LineRestrictor(n4), 8: LineRestrictor(n8)}
    z = np.zeros(n)
    starts = [z + 0.05 * k for k in range(chains)]
    return Problem(Polytope(A, b, -1, 1), nets, c, starts, z, dict(model="toy", idx=seed))


# ------------------------------------------------------------------ workers
_W = {}


def _init_worker(factory, args):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(v, "1")
    _W["problem"] = factory(*args)


def _run_block(job):
    """Run one block of one chain; job = (chain, y, rng_state, records, burn, cfg, rounding)."""
    i, y, rng_state, records, burn, cfg, rounding = job
    pb = _W["problem"]
    rng = np.random.Generator(np.random.PCG64())
    rng.bit_generator.state = rng_state
    thin = cfg["thin"] or pb.poly.n
    r = run_chain(pb.poly, pb.nets, pb.c, y, records, burn_in=burn, thin=thin, rng=rng,
                  directions=cfg["scheme"], rounding=rounding)
    return dict(chain=i, total=r.chord_len, correct=r.correct_len, count=r.count,
                pieces=r.pieces, end=r.end, rng_state=rng.bit_generator.state,
                seconds=r.seconds, min_margin=r.min_margin, moves=r.meta["moves"])


# ------------------------------------------------------------------ helpers
def _atomic_json(path: Path, obj):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def _interior(problem, y, eps=1e-9):
    """y if strictly inside, else y moved by a fraction eps (then more) toward the centre."""
    P = problem.poly
    while not P.margin(y) > 0:
        if eps > 1e-3:
            raise RuntimeError("cannot find a strictly interior point near the saved state")
        y = y + eps * (problem.centre - y)
        eps *= 10
    return y


def _reopen(st: dict, f_chains: Path, cfg: Config) -> bool:
    """Whether a finished point must be continued under the configuration `cfg`."""
    T = int(st.get("records", 0))
    if T >= cfg.max_records or not f_chains.exists() or not (f_chains.parent / "state.npz").exists():
        return False
    d = load_chains(f_chains)
    diag = diagnostics(d["total"][:, :T], d["correct"][:, :T], d["names"], cfg)
    return not all(diag[str(n)]["converged"] for n in d["names"])


def diagnostics(total, correct, names, cfg: Config, count=None, c=None) -> dict:
    """Per network: gamma (mean of correct/total), se, ESS, split R-hat, constant, converged.

    `constant`: all ratios equal (all chords entirely classified c, or none). Then R-hat = 1
    and se = 0 trivially, so such a network only converges after cfg.min_records_constant.
    With `count` (class at the next state) and `c`: also the point-based (0/1) estimate,
    keys gamma_pt, se_pt, ess_pt, rhat_pt (not used for stopping)."""
    M, T = total.shape
    d0 = int(cfg.burn_frac * T)
    out = {}
    for k, name in enumerate(names):
        r = snap_ratios(correct[:, d0:, k] / total[:, d0:])
        allr = r.ravel()
        ess_tot = float(sum(ess(x) for x in r)) if T - d0 > 3 else 0.0
        var = float(np.var(allr, ddof=1)) if allr.size > 1 else 0.0
        rh = float(split_rhat(list(r))) if T - d0 >= 4 else float("inf")
        se = float(np.sqrt(var / ess_tot)) if ess_tot > 0 else float("inf")
        out[str(name)] = dict(gamma=float(allr.mean()) if allr.size else float("nan"), se=se,
                              ess=ess_tot, rhat=rh, constant=bool(allr.size and np.ptp(allr) == 0),
                              chain_means=[float(x.mean()) for x in r] if allr.size else [])
        const = out[str(name)]["constant"]
        out[str(name)]["converged"] = bool(
            T >= cfg.min_records and (T >= cfg.min_records_constant if const
                                      else rh < cfg.rhat and ess_tot >= cfg.min_ess))
        if count is not None:
            out[str(name)].update(point_estimate(count[:, :, k], c, cfg.burn_frac))
    out["_mean_chord_length"] = float(total[:, d0:].mean()) if T > d0 else float("nan")
    return out


def point_estimate(count, c, burn_frac: float) -> dict:
    """Point-based estimate from the classes at the chain states (M, T): the fraction of
    states classified c, with its se, total ESS and split R-hat (same burn-in as the chords)."""
    M, T = count.shape
    d0 = int(burn_frac * T)
    h = (np.asarray(count)[:, d0:] == c).astype(np.float64)
    if h.size == 0:
        return dict(gamma_pt=float("nan"), se_pt=float("inf"), ess_pt=0.0, rhat_pt=float("inf"))
    e = float(sum(ess(x) for x in h)) if T - d0 > 3 else 0.0
    var = float(np.var(h.ravel(), ddof=1)) if h.size > 1 else 0.0
    return dict(gamma_pt=float(h.mean()), se_pt=float(np.sqrt(var / e)) if e > 0 else float("inf"),
                ess_pt=e, rhat_pt=float(split_rhat(list(h))) if T - d0 >= 4 else float("inf"))


# ------------------------------------------------------------------ main loop
def run_point(factory, args, cfg: Config, outdir, log=print, max_blocks=None) -> dict:
    """Estimate gamma_x for the problem factory(*args); resumable in `outdir`.

    `max_blocks` limits the blocks run by this call (tests). Returns the status dict.
    A finished point is skipped, unless the current configuration would not have stopped it
    (e.g. a constant network below min_records_constant, a stricter threshold or a larger
    max_records): it is then continued from its saved state."""
    t_start = time.perf_counter()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    f_chains, f_state, f_status = outdir / "chains.npz", outdir / "state.npz", outdir / "status.json"
    if f_status.exists():
        st = json.loads(f_status.read_text())
        if st.get("done"):
            if not _reopen(st, f_chains, cfg):
                log(f"[done] {outdir.name}: {st['reason']}")
                return st
            log(f"[reopen] {outdir.name}: finished ({st['reason']}) under the previous "
                f"configuration, not under the current one")
    problem = factory(*args)                     # also computes/caches the Chebyshev centre
    names = list(problem.nets)
    M = cfg.chains
    if len(problem.starts) != M:
        raise ValueError("the problem must provide one start per chain")
    thin = cfg.thin or problem.poly.n
    burn = cfg.burn_moves or 10 * thin
    cfgd = asdict(cfg)

    rounding = None
    if cfg.rounding == "fit":
        from src.volratio.rounding import Rounding, fit_rounding_iteratively
        f_round = outdir / "rounding.npz"
        if f_round.exists():
            rounding = Rounding.load(f_round)
        else:
            log(f"fitting a rounding ({cfg.rounding_rounds} rounds)")
            rounding, _ = fit_rounding_iteratively(
                problem.poly, problem.starts, rounds=cfg.rounding_rounds,
                records=cfg.rounding_records, thin=thin, rng=cfg.seed + 7919,
                directions=cfg.scheme, verbose=False)
            rounding.save(f_round)
    elif cfg.rounding != "none":
        raise ValueError(cfg.rounding)

    # ---- state: fresh or resumed
    if f_state.exists():
        s = np.load(f_state, allow_pickle=False)
        Y = s["y"].copy()
        meta = json.loads(str(s["meta"]))
        rng_states, T, moves, seconds = meta["rng"], meta["records"], meta["moves"], meta["seconds"]
        if T:
            d = load_chains(f_chains)
            arr = {k: d[k][:, :T] for k in ("total", "correct", "count", "pieces")}
        else:
            arr = None
        min_margin = meta["min_margin"]
        log(f"resuming {outdir.name} at {T} records per chain")
    else:
        Y = np.stack([np.asarray(s0, dtype=np.float64) for s0 in problem.starts])
        code = _MODEL_CODE.get(problem.info.get("model"), 0)
        ss = np.random.SeedSequence(cfg.seed, spawn_key=(code, int(problem.info.get("idx", 0))))
        rng_states = [np.random.Generator(np.random.PCG64(c)).bit_generator.state
                      for c in ss.spawn(M)]
        T, moves, seconds, arr, min_margin = 0, [0] * M, [0.0] * M, None, float("inf")

    workers = M if cfg.workers < 0 else cfg.workers
    pool = None
    if workers > 0:
        root = str(Path(__file__).resolve().parents[2])    # spawned workers must find `src`
        if root not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
            os.environ["PYTHONPATH"] = os.pathsep.join(
                [root] + [p for p in [os.environ.get("PYTHONPATH")] if p])
        ctx = mp.get_context("fork" if hasattr(os, "fork") and os.uname().sysname == "Linux"
                             else "spawn")
        pool = ctx.Pool(workers, initializer=_init_worker, initargs=(factory, args))
    else:
        _W["problem"] = problem
    block_time, blocks, reason = None, 0, None
    try:
        while True:
            diag = diagnostics(arr["total"], arr["correct"], names, cfg) if arr is not None else None
            if diag and all(diag[str(n)]["converged"] for n in names):
                reason = "converged"
                break
            if T >= cfg.max_records:
                reason = "max_records"
                break
            elapsed = time.perf_counter() - t_start
            if block_time and elapsed + 1.3 * block_time > cfg.time_budget_h * 3600:
                reason = "paused"
                break
            if max_blocks is not None and blocks >= max_blocks:
                reason = "paused"
                break
            nrec = min(cfg.block, cfg.max_records - T)
            jobs = [(i, _interior(problem, Y[i]), rng_states[i], nrec, burn if T == 0 else 0,
                     dict(thin=thin, scheme=cfg.scheme), rounding) for i in range(M)]
            tb = time.perf_counter()
            res = pool.map(_run_block, jobs) if pool else [_run_block(j) for j in jobs]
            block_time = time.perf_counter() - tb
            res.sort(key=lambda r: r["chain"])
            new = {k: np.stack([r[k] for r in res]) for k in ("total", "correct", "count", "pieces")}
            arr = new if arr is None else {k: np.concatenate([arr[k], new[k]], axis=1) for k in new}
            for r in res:
                Y[r["chain"]] = r["end"]
                rng_states[r["chain"]] = r["rng_state"]
                moves[r["chain"]] += r["moves"]
                seconds[r["chain"]] += r["seconds"]
                min_margin = min(min_margin, r["min_margin"])
            T += nrec
            blocks += 1
            # data first, then state (a crash in between only repeats the last block)
            save_arrays(f_chains, total=arr["total"], correct=arr["correct"], count=arr["count"],
                        pieces=arr["pieces"], starts=np.stack(problem.starts),
                        seconds=np.array(seconds), min_margin=np.full(M, min_margin),
                        names=names, c=problem.c, burn_in=burn,
                        chains_meta=[dict(directions=cfg.scheme, thin=thin, moves=mv,
                                          rounded=rounding is not None) for mv in moves],
                        info=dict(problem.info, config=cfgd))
            tmp = outdir / "state.tmp.npz"
            np.savez(tmp, y=Y, meta=np.array(json.dumps(dict(
                rng=rng_states, records=T, moves=moves, seconds=seconds, min_margin=min_margin))))
            os.replace(tmp, f_state)
            d = diagnostics(arr["total"], arr["correct"], names, cfg)
            log(f"{outdir.name}: {T} records/chain, block {block_time:.0f}s | " + "  ".join(
                f"b{n}: {d[str(n)]['gamma']:.3f} R̂ {d[str(n)]['rhat']:.3f} ESS {d[str(n)]['ess']:.0f}"
                for n in names))
    finally:
        if pool:
            pool.close()
            pool.join()
    diag = (diagnostics(arr["total"], arr["correct"], names, cfg, arr["count"], problem.c)
            if arr is not None else {})
    status = dict(done=reason in ("converged", "max_records"), reason=reason, records=T,
                  chains=M, moves=moves, seconds=seconds, min_margin=min_margin,
                  diagnostics=diag, info=problem.info, config=cfgd,
                  wall_seconds_this_job=time.perf_counter() - t_start)
    _atomic_json(f_status, status)
    log(f"{outdir.name}: {reason} after {T} records per chain")
    return status
