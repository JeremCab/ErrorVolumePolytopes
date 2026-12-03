# Deterministic partition of the extended polytope (`src/partition`)

Implementation of Algorithm 1 of the note *Deterministic Extended Polytope Partition*
(`paper/polpart/polpart.tex`): the extended polytope Ξ̄_x, defined by (9), (10), (12) for the
original network N, is split into the subpolytopes Ξ_y on which the approximated network Ñ
is linear. It replaces the Hit-and-Run augmentation (`src/optim/mcmc_augment.py`) by an exact,
deterministic enumeration that can be stopped and resumed.

| file | content |
|---|---|
| `src/partition/relu_net.py` | `ReLUNet`: Ñ as a sparse DAG of ReLU neurons (MLP, strided CNN, skip edges) |
| `src/partition/lp.py` | `PolytopeLP`: LP over Ξ̄_x with a stack of extra constraints (HiGHS, Gurobi, scipy) |
| `src/partition/partition.py` | `DFSPartition`: the algorithm; `linear_region_polytope` |
| `src/partition/store.py` | `PartitionStore`: the (partial) tree, saved as `partition.npz` + `meta.json` |
| `tests/test_partition.py` | brute-force tests on random small networks (`pytest tests/test_partition.py`) |
| `notebooks/test_partition_dfs.ipynb` | 2-D pictures, partial runs, storage, real MLP smoke test |

## Usage

```python
from src.partition import ReLUNet, PolytopeLP, DFSPartition, PartitionConfig, PartitionStore
from src.optim.build_polytopes import build_all_polytopes

A_base, b_base, _ = build_all_polytopes(model, {b: qmodel}, x, c)      # Ξ̄_x: A y + b <= 0
net_q = ReLUNet.from_torch(qmodel.layers, (1, 28, 28))                 # Ñ
lp = PolytopeLP(A_base.double().numpy(), b_base.double().numpy(), lb=-1, ub=1)
cfg = PartitionConfig(max_leaves=1000, time_limit=19 * 3600, checkpoint_dir="results/partition/s0_b4")
store = DFSPartition(net_q, lp, x0=x.reshape(-1).double().numpy(), config=cfg).run()

# continue the same run later (e.g. the next Slurm job):
store = DFSPartition(net_q, PolytopeLP(...), config=cfg,
                     store=PartitionStore.load("results/partition/s0_b4")).run()
```

`store.leaf_polytope(i)` gives the extra rows of leaf i (repository convention `A y + b <= 0`),
to be stacked under `A_base`; `store.leaf_class_constraints(i, k)` gives the constraints (13)
"Ñ predicts k" on that leaf. These are what the mean-width computation needs.

## Design

**Network state instead of network surgery.** Removing a first-layer neuron and redirecting its
connections (procedure *Remove* of the note) is the same as fixing its state and computing the
excitation of every neuron as an affine function of the input as soon as all its hidden
predecessors are fixed: that is the shortcut-weight recursion (8) restricted to fixed neurons.
`NetState` keeps these affine maps and an undo log, so moving down and up the tree costs no copy
of the network.

**Depth-first, resumable.** The tree is explored depth first: leaves come one at a time, memory
is proportional to the depth. The run stops on `max_leaves`, `max_lps` or `time_limit`, and
writes a checkpoint every `checkpoint_every` seconds. The unexplored subtrees are stored as
*frontier* nodes. Leaves + frontier nodes always partition Ξ̄_x, so a partial result is a
complete cover of Ξ̄_x in which the frontier regions are not resolved yet. Every node records
the neurons it fixed, so a frontier node is rebuilt without any LP when resuming.

**Fewer LPs: a pool of feasible points.** A node keeps points known to lie in it: the data point,
then every LP solution. If two of them give opposite signs (beyond `tol`) to the excitation of a
neuron, that neuron provably changes sign on the node and needs no LP. LPs are solved only to
prove that a neuron is fixed, or to find a point on its other side. With `branching="balanced"`
the normalised criterion |ξ⁺ + ξ⁻| / (ξ⁺ − ξ⁻) uses the range estimated from the pool;
`"balanced_exact"` computes it with two LPs per candidate, as in the note. All rules give the
same cells (tested); only the number of LPs differs.

**Tolerance `tol` is a resolution, in input units.** Decisions use the signed distance to the
neuron's hyperplane, ξ_j / ‖w_j‖. A neuron is treated as fixed if its hyperplane cuts the node
only within distance `tol` of its boundary. Cells thinner than `tol` are therefore not resolved,
and on such a sliver the leaf's linear map differs from Ñ. Default 1e-6, i.e. at solver precision.
Larger values deliberately coarsen the partition (see the measurements below).

**Solver.** `PolytopeLP` keeps one model: a branch pushes one row, a backtrack pops it. It works
with the HiGHS copy bundled in SciPy, so nothing has to be installed locally; on Jean Zay,
`pip install --user highspy` gives the official bindings with the same code. A Gurobi backend
with the same interface exists but is untested here (`gurobipy` is not installed), and its test
is skipped. Rows are scaled to unit norm. Measured on the MLP polytope (1929 × 784): about 1 s per
LP with HiGHS. Warm-starting HiGHS after an objective change is slower than a cold solve
(2.3 s vs 1.4 s on average), so it is off by default.

## First measurements (MLP, sample 0, root of the tree)

At the root, for each first-layer neuron of Ñ_b: does its hyperplane cut Ξ̄_x, and how deep?
"Depth" = min(ξ⁺, −ξ⁻) in input units, estimated from the pool points (a lower bound).

| b | first-layer neurons cutting Ξ̄_x | depth: median | 90 % | max |
|---|---|---|---|---|
| 16 | 1024 / 1024 | 2e-4 | 3e-3 | 5e-3 |
| 8  | 1024 / 1024 | 0.05 | 0.68 | 1.26 |
| 4  | 1024 / 1024 | 0.56 | 2.5 | 9.8 |

(105–342 LPs per root, about 1–1.8 s each; the pool certified all the other neurons without LP.
Script: one call of `DFSPartition._resolve` on the root, sample 0 of `fashionMNIST_correct_mlp.pt`.)

Even at b = 16 every first-layer hyperplane of Ñ cuts Ξ̄_x, in a thin sliver along the
corresponding face of Ξ̄_x (where N's own hyperplane is). At b = 4 the cuts are deep. The number of cells is therefore at
least ~1000 per data point and, where slivers overlap near lower-dimensional faces, possibly far
more. Consequences to discuss:

* the full partition is out of reach on the real networks: the partial partition is the normal
  output, and the frontier must be handled when computing γ;
* these slivers have tiny volume but a mean width comparable to that of Ξ̄_x, so with the mean
  width as a surrogate they would dominate the denominator of (21) (same non-additivity as in
  `code/notes_cnn_gacc_breakdown.md`);
* a resolution `tol` of the order of one grey level (2/255 ≈ 0.008) would remove all slivers at
  b = 16 and part of them at b = 8.

## Next steps

* CNN: `ReLUNet.from_torch` already handles strided convolutions (`FashionCNN_NoPool`). For
  `FashionCNN_Small`, the max-pools must first be linearised into ReLU neurons
  (max(a, b) = R(a − b) + b); `ReLUNet` supports the skip edges this creates (tested).
* Jean Zay: one Slurm task per (data point, b), resumable through `checkpoint_dir`; the subtrees
  of the frontier are independent, so one run can also be split over several tasks.
* γ from a partial partition: mean widths of the leaves (and of the frontier regions, or bounds).
* Redundant rows of Ξ̄_x (`src/optim/prune_constraints.py`) could be removed once per data point,
  for all b, to make every LP smaller.
