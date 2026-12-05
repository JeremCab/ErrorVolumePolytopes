#!/usr/bin/env python3
"""Estimate gamma_x for one data point and several bit-widths (one Slurm task); resumable.

    python scripts/volratio_point.py --model mlp --idx 9764 --run pilot \
        --bits 4 8 10 12 16 --chains 4 --time-budget-h 19

Writes results/volratio/jz/<run>/<model>_s<idx>/{chains.npz,state.npz,status.json}.
Re-running the same command continues a paused point and skips a finished one (unless the
current settings would not have stopped it, e.g. a larger --min-records-constant: it is then
continued).
See src/volratio/pipeline.py and docs/volratio.md.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.volratio.pipeline import Config, real_problem, run_point  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["mlp", "cnn"], required=True)
    ap.add_argument("--idx", type=int, required=True)
    ap.add_argument("--run", required=True, help="name of the experiment (output sub-directory)")
    ap.add_argument("--bits", type=int, nargs="+", default=[4, 8, 10, 12, 16])
    ap.add_argument("--out-root", default=str(ROOT / "results" / "volratio" / "jz"))
    d = Config()
    ap.add_argument("--chains", type=int, default=d.chains)
    ap.add_argument("--scheme", choices=["mixed", "sphere", "coord"], default=d.scheme)
    ap.add_argument("--rounding", choices=["none", "fit"], default=d.rounding)
    ap.add_argument("--thin", type=int, default=d.thin, help="moves per record (0: n)")
    ap.add_argument("--block", type=int, default=d.block)
    ap.add_argument("--min-records", type=int, default=d.min_records)
    ap.add_argument("--min-records-constant", type=int, default=d.min_records_constant,
                    help="records per chain before a constant bit-width (all chords entirely "
                         "classified c, or none) counts as converged")
    ap.add_argument("--max-records", type=int, default=d.max_records)
    ap.add_argument("--rhat", type=float, default=d.rhat)
    ap.add_argument("--min-ess", type=float, default=d.min_ess)
    ap.add_argument("--time-budget-h", type=float, default=d.time_budget_h)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--workers", type=int, default=d.workers)
    a = ap.parse_args()
    cfg = Config(chains=a.chains, scheme=a.scheme, rounding=a.rounding, thin=a.thin,
                 block=a.block, min_records=a.min_records,
                 min_records_constant=a.min_records_constant, max_records=a.max_records,
                 rhat=a.rhat, min_ess=a.min_ess, time_budget_h=a.time_budget_h, seed=a.seed,
                 workers=a.workers)
    out = Path(a.out_root) / a.run / f"{a.model}_s{a.idx}"
    st = run_point(real_problem, (a.model, a.idx, tuple(a.bits), a.chains), cfg, out,
                   log=lambda m: print(m, flush=True))
    sys.exit(0 if st["reason"] in ("converged", "max_records", "paused") else 1)


if __name__ == "__main__":
    main()
