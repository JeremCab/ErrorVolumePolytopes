#!/usr/bin/env python3
"""Task table for slurms/volratio_jz.slurm: one line "<model> <idx>" per data point.

    python scripts/make_volratio_tasks.py --name pilot --models mlp cnn --set pilot
    python scripts/make_volratio_tasks.py --name full --models mlp cnn --set first --n 1000
    python scripts/make_volratio_tasks.py --name mine --models mlp --set indices --indices 0 9764

Sets:
  pilot    the 10 points the 4-bit network misclassifies and the 10 it classifies correctly
           (data/qmodel_samples_<model>_b4.json), plus indices 0..9: 30 points per model
  first    indices 0 .. n-1 of data/fashionMNIST_correct_<model>.pt (the earlier campaigns
           used sample_idx 0..999)
  indices  explicit indices (--indices)
Writes data/volratio/tasks_<name>.txt and prints the sbatch command (array bounds included).
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--models", nargs="+", choices=["mlp", "cnn"], default=["mlp", "cnn"])
    ap.add_argument("--set", choices=["pilot", "first", "indices"], required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--indices", type=int, nargs="*", default=[])
    ap.add_argument("--max-parallel", type=int, default=0,
                    help="throttle: at most this many tasks at once (sbatch %%N)")
    a = ap.parse_args()

    lines = []
    for m in a.models:
        if a.set == "pilot":
            q = json.loads((ROOT / f"data/qmodel_samples_{m}_b4.json").read_text())
            idx = list(q["qincorrect_indices"]) + list(q["qcorrect_indices"]) + list(range(10))
        elif a.set == "first":
            idx = list(range(a.n))
        else:
            idx = a.indices
        seen = set()
        idx = [i for i in idx if not (i in seen or seen.add(i))]       # unique, order kept
        lines += [f"{m} {i}" for i in idx]
    out = ROOT / "data" / "volratio" / f"tasks_{a.name}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} tasks written to {out.relative_to(ROOT)}")
    thr = f"%{a.max_parallel}" if a.max_parallel else ""
    print("\nsubmit with (from $WORK/ErrorVolumePolytopes):\n"
          f"    sbatch --array=0-{len(lines) - 1}{thr} "
          f"--export=ALL,RUN={a.name},TASKS=data/volratio/tasks_{a.name}.txt slurms/volratio_jz.slurm")


if __name__ == "__main__":
    main()
