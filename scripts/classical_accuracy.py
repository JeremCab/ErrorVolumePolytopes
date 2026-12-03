#!/usr/bin/env python3
"""Classical accuracy of the original and the b-bit quantised networks on a set of points.

    python scripts/classical_accuracy.py --tasks data/volratio/tasks_pilot.txt
    python scripts/classical_accuracy.py --tasks data/volratio/tasks_pilot.txt --run pilot

For every point x of the task table ("<model> <idx>" per line) and every network (the original
one and its b-bit quantisations, computed with torch as in an ordinary evaluation), the
prediction at x is compared with the class c of x. Prints the accuracy per model and network,
to compare with the generalized accuracy of scripts/aggregate_volratio.py on the same points.
The original network classifies every point of data/fashionMNIST_correct_<model>.pt correctly
by construction, so its accuracy is a sanity check (it must be 1).

With --run, also writes results/volratio/jz/<run>/classical_accuracy.csv and checks that the
predictions agree with those the Hit-and-Run runs recorded (pred_at_x in status.json).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.quantization.quantize import quantize_model  # noqa: E402
from src.volratio.realdata import load_model, load_point  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True, help="task table (lines '<model> <idx>')")
    ap.add_argument("--bits", type=int, nargs="+", default=[4, 8, 10, 12, 16])
    ap.add_argument("--run", default="", help="experiment name: write the CSV there, cross-check")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "volratio" / "jz"))
    a = ap.parse_args()

    tasks = [ln.split() for ln in (ROOT / a.tasks if not Path(a.tasks).is_absolute()
                                   else Path(a.tasks)).read_text().split("\n") if ln.strip()]
    rows = []
    for model_type in sorted({m for m, _ in tasks}):
        idx = [int(i) for m, i in tasks if m == model_type]
        model = load_model(model_type)
        nets = {"orig": model, **{str(b): quantize_model(model, b).eval() for b in a.bits}}
        X, C = [], []
        for i in idx:
            x, c = load_point(model_type, i)
            X.append(x.reshape(1, 28, 28) if model_type == "cnn" else x.reshape(-1))
            C.append(c)
        X, C = torch.stack(X).float(), np.array(C)
        pred = {}
        with torch.no_grad():
            for name, net in nets.items():
                pred[name] = net(X).argmax(1).numpy()
        for k, i in enumerate(idx):
            rows.append(dict(model=model_type, idx=i, c=int(C[k]),
                             **{f"pred_{n}": int(pred[n][k]) for n in nets}))
        print(f"=== {model_type}: {len(idx)} points")
        print(f"  {'network':>8} {'accuracy':>9} {'errors':>7}")
        for name in nets:
            ok = pred[name] == C
            print(f"  {name:>8} {ok.mean():>9.4f} {int((~ok).sum()):>7}")
        print()

    if a.run:
        D = Path(a.out_root) / a.run
        D.mkdir(parents=True, exist_ok=True)
        with open(D / "classical_accuracy.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"written {D / 'classical_accuracy.csv'}")
        checked = mismatch = 0
        for r in rows:
            f = D / f"{r['model']}_s{r['idx']}" / "status.json"
            if not f.exists():
                continue
            rec = json.loads(f.read_text()).get("info", {}).get("pred_at_x", {})
            for b in a.bits:
                if str(b) in rec:
                    checked += 1
                    if rec[str(b)] != r[f"pred_{b}"]:
                        mismatch += 1
                        print(f"  [!] {r['model']} {r['idx']} b={b}: torch predicts {r[f'pred_{b}']}, "
                              f"the run recorded {rec[str(b)]}")
        print(f"cross-check with the runs: {checked} predictions compared, {mismatch} mismatches")


if __name__ == "__main__":
    main()
